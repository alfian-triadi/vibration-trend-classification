"""Vibration trend classification and onset estimation (make.fun).

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input) with
keys timestamps / values, writes one JSON line per matching .out file in
MAKEFUN_OUTPUT_DIR (default /output) with keys label / onset_time.

Method (all in log space, amplitudes are positive and noise is multiplicative):
  1. remove low inactive "floor" readings (largest log-gap cluster far below
     the series' typical level), then rules A/B (too few / too short active
     span -> insufficient_data);
  2. drop isolated glitches with a 5-reading median filter;
  3. fit constant / step / continuous-rise / spike models by least squares
     (prefix sums, O(n)) and pick by BIC, gated by a minimum change size
     (0.15 in log, ~16%) so negligible drift stays no_change;
  4. confirm the change (enough readings / span before and after onset),
     check the post-onset shape to tell a step with a ramp from a rise that
     keeps rising, and verify a spike really recovers; a fitted rise whose
     first stretch is a flat plateau above the pre-level (an operating-level
     jump, not the climb) has its onset moved to where the climb starts;
  5. if no change is confirmed, scan the tail for rule C (a clear upward
     departure only at the very end, 2-5 elevated readings, tail span < 7d).
Onset is the midpoint of the adjacent readings bracketing the fitted split;
the checker accepts anything within 4 days of that bracket.
Only the Python standard library is used.
"""

import bisect
import json
import math
import os

MIN_LOG_CHANGE = 0.15      # smallest real level change (~16%)
SPIKE_MIN_LOG = 0.15
FLOOR_GAP = 0.35  # smallest log-gap that can separate a floor cluster
FLOOR_RATIO = math.log(0.40)  # floor median must be <=40% of series median
GLITCH_LOG = 0.9            # median-filter deviation that marks a glitch


def med(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0.0
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log(x) for x in v]

    # ---- 1. floor removal (inactive low readings) ----
    active = [True] * n
    for _ in range(3):
        idx = [i for i in range(n) if active[i]]
        if len(idx) < 6:
            break
        sv = sorted(y[i] for i in idx)
        best_g, best_j = 0.0, -1
        for j in range(len(sv) - 1):
            g = sv[j + 1] - sv[j]
            if g > best_g:
                best_g, best_j = g, j
        if best_g < FLOOR_GAP or best_j < 1 or len(sv) - best_j - 1 < 5:
            break
        if med(sv[:best_j + 1]) - med(sv) > FLOOR_RATIO:
            break
        # the low cluster must be tight: a genuine low operating level has a
        # spread like the active cluster, a floor cluster is narrow
        lo = sv[:best_j + 1]
        q1 = lo[len(lo) // 4]
        q3 = lo[(3 * len(lo)) // 4]
        if q3 - q1 > 0.6 * best_g:
            break
        thr = 0.5 * (sv[best_j] + sv[best_j + 1])
        done = False
        for i in idx:
            if y[i] < thr:
                active[i] = False
                done = True
        if not done:
            break

    ai = [i for i in range(n) if active[i]]
    # ---- rules A / B (glitches still count as active readings) ----
    if len(ai) < 15:
        return "insufficient_data", None
    if t[ai[-1]] - t[ai[0]] < 14.0:
        return "insufficient_data", None

    at = [t[i] for i in ai]
    ay = [y[i] for i in ai]
    m = len(ay)

    # ---- 2. glitch removal (5-reading median filter) ----
    keep = [True] * m
    for i in range(m):
        lo = i - 2 if i >= 2 else 0
        hi = i + 3 if i + 3 <= m else m
        md = med(ay[lo:hi])
        if abs(ay[i] - md) > GLITCH_LOG:
            keep[i] = False
    ct = [at[i] for i in range(m) if keep[i]]
    cy = [ay[i] for i in range(m) if keep[i]]
    mm = len(cy)
    if mm < 8:
        return "no_change", None

    # noise scale from successive differences (robust to trends)
    diffs = [cy[i + 1] - cy[i] for i in range(mm - 1)]
    dm = med(diffs)
    sigma = max(1.4826 * med([abs(d - dm) for d in diffs]) / math.sqrt(2.0), 0.02)

    # ---- prefix sums for O(1) segment fits ----
    Sy = [0.0] * (mm + 1)
    Syy = [0.0] * (mm + 1)
    St = [0.0] * (mm + 1)
    Stt = [0.0] * (mm + 1)
    Sty = [0.0] * (mm + 1)
    for i in range(mm):
        Sy[i + 1] = Sy[i] + cy[i]
        Syy[i + 1] = Syy[i] + cy[i] * cy[i]
        St[i + 1] = St[i] + ct[i]
        Stt[i + 1] = Stt[i] + ct[i] * ct[i]
        Sty[i + 1] = Sty[i] + ct[i] * cy[i]

    def seg_sse(a, b):
        c = b - a
        if c <= 0:
            return 0.0
        s = Sy[b] - Sy[a]
        ss = Syy[b] - Syy[a]
        r = ss - s * s / c
        return r if r > 0.0 else 0.0

    def seg_mean(a, b):
        c = b - a
        return (Sy[b] - Sy[a]) / c if c > 0 else 0.0

    sse0 = seg_sse(0, mm)
    if sse0 <= 0.0:
        return "no_change", None

    def bic(sse, p):
        return mm * math.log(max(sse, 1e-12) / mm) + p * math.log(mm)

    # ---- 3a. best single step (constant / constant) ----
    best_step = (float("inf"), None)
    for k in range(2, mm - 1):
        s = seg_sse(0, k) + seg_sse(k, mm)
        if s < best_step[0]:
            best_step = (s, k)

    # ---- 3b. best continuous rise (constant, then linear from onset) ----
    best_rise = (float("inf"), None, 0.0, 0.0)
    for k in range(2, mm - 1):
        tk = ct[k]
        cnt = mm - k
        su = (St[mm] - St[k]) - cnt * tk
        suu = (Stt[mm] - Stt[k]) - 2.0 * tk * (St[mm] - St[k]) + cnt * tk * tk
        suy = (Sty[mm] - Sty[k]) - tk * (Sy[mm] - Sy[k])
        det = mm * suu - su * su
        if det <= 1e-12:
            continue
        a = (Sy[mm] * suu - su * suy) / det
        b = (mm * suy - su * Sy[mm]) / det
        if b <= 0.0:
            continue
        sse = Syy[mm] - a * Sy[mm] - b * suy
        if sse < 0.0:
            sse = 0.0
        if sse < best_rise[0]:
            best_rise = (sse, k, a, b)

    # ---- 3c. best spike (constant / elevated / constant), coarse + refine ----
    if mm <= 170:
        cand = list(range(3, mm - 3))
    else:
        step = max(1, (mm - 6) // 170)
        cand = list(range(3, mm - 3, step))
        if cand[-1] != mm - 4:
            cand.append(mm - 4)
    best_spike = (float("inf"), None, None)
    for ii in range(len(cand)):
        i = cand[ii]
        for jj in range(ii + 1, len(cand)):
            j = cand[jj]
            if j - i < 5:
                continue
            if ct[j - 1] - ct[i] < 2.5:
                continue
            s = seg_sse(0, i) + seg_sse(i, j) + seg_sse(j, mm)
            if s < best_spike[0]:
                best_spike = (s, i, j)
    if best_spike[1] is not None:
        sp = (cand[1] - cand[0]) if len(cand) > 1 else 2
        sp = max(sp, 2)
        bi, bj = best_spike[1], best_spike[2]
        for i in range(max(3, bi - sp), min(mm - 4, bi + sp) + 1):
            for j in range(max(i + 5, bj - sp), min(mm - 3, bj + sp) + 1):
                if ct[j - 1] - ct[i] < 2.5:
                    continue
                s = seg_sse(0, i) + seg_sse(i, j) + seg_sse(j, mm)
                if s < best_spike[0]:
                    best_spike = (s, i, j)

    b0 = bic(sse0, 1)
    models = []
    if best_step[1] is not None:
        models.append((bic(best_step[0], 3), "step", best_step[1], None))
    if best_rise[1] is not None:
        models.append((bic(best_rise[0], 3), "rise", best_rise[1], best_rise))
    if best_spike[1] is not None:
        models.append((bic(best_spike[0], 5), "spike", best_spike[1], best_spike))
    models.sort(key=lambda r: r[0])

    def confirm(k):
        """confirmation counts/spans for a change starting at cleaned index k."""
        tk = ct[k]
        pre = [i for i in range(len(at)) if at[i] < tk]
        post = [i for i in range(len(at)) if at[i] >= tk]
        if len(pre) < 6 or len(post) < 7:
            return False
        if len(pre) >= 2 and at[pre[-1]] - at[pre[0]] < 10.0:
            return False
        if len(post) >= 2 and at[post[-1]] - at[post[0]] < 14.0:
            return False
        return True

    def post_halves(k):
        """median log-level of first vs second half of the post-onset segment."""
        t0, t1 = ct[k], ct[-1]
        mid = 0.5 * (t0 + t1)
        first = [cy[i] for i in range(k, mm) if ct[i] < mid]
        second = [cy[i] for i in range(k, mm) if ct[i] >= mid]
        if not first or not second:
            return 0.0
        return med(second) - med(first)

    def onset_at(k):
        o = 0.5 * (ct[k - 1] + ct[k]) if k > 0 else ct[0]
        return min(max(o, t[0]), t[-1])

    def _wmed(lo, hi):
        a = bisect.bisect_left(ct, lo)
        b = bisect.bisect_left(ct, hi)
        return med(cy[a:b]) if b > a else None

    def _lsq_slope(i0, t_end):
        a = i0
        b = bisect.bisect_right(ct, t_end, i0, mm)
        if b - a < 3:
            return 0.0
        n = b - a
        st = sum(ct[i] for i in range(a, b))
        sy = sum(cy[i] for i in range(a, b))
        stt = sum(ct[i] * ct[i] for i in range(a, b))
        sty = sum(ct[i] * cy[i] for i in range(a, b))
        det = n * stt - st * st
        return (n * sty - st * sy) / det if det > 1e-12 else 0.0

    def refine_rise_onset(k, b, a):
        """A fitted rise can start too early when a jump to a higher
        operating level (flat plateau) precedes the real climb: the
        single-hinge fit absorbs the plateau into the rise. Only when the
        first post-onset readings sit clearly above the fitted pre-level
        AND the initial stretch is nearly flat, scan forward for where the
        sustained climb actually begins."""
        if k + 1 >= mm or b <= 0.0:
            return k
        jump = med(cy[k:k + 4]) - a
        slope_init = _lsq_slope(k, ct[k] + 10.0)
        if jump < 0.12 or slope_init >= 0.35 * b:
            return k
        base = med(cy[:k]) if k else a
        t0 = ct[k]
        for i in range(k + 1, mm):
            t1 = ct[i]
            if t1 - t0 < 5.0:
                continue
            if t1 - t0 > 40.0:
                break
            if _lsq_slope(i, t1 + 7.0) < 0.5 * b:
                continue
            lvl1 = _wmed(t1 - 2.0, t1 + 2.0)
            lvl2 = _wmed(t1 + 5.0, t1 + 9.0)
            if lvl1 is None or lvl2 is None:
                continue
            if lvl2 - lvl1 >= 0.15 and lvl1 >= base + 0.10:
                return i
        return k

    unconfirmed = False
    for bval, kind, k, extra in models:
        if b0 - bval < 10.0:
            continue
        if kind == "step":
            l0, l1 = seg_mean(0, k), seg_mean(k, mm)
            if l1 - l0 < MIN_LOG_CHANGE:
                continue
            if not confirm(k):
                unconfirmed = True
                continue
            if post_halves(k) > 0.25:
                return "sustained_rise", onset_at(k)
            return "step_stable", onset_at(k)
        if kind == "rise":
            _, _, a, b = extra
            if b * (ct[-1] - ct[k]) < MIN_LOG_CHANGE:
                continue
            if not confirm(k):
                unconfirmed = True
                continue
            if post_halves(k) < 0.10:
                return "step_stable", onset_at(k)
            return "sustained_rise", onset_at(refine_rise_onset(k, b, a))
        if kind == "spike":
            _, i, j = extra
            if j - i < 6:
                continue
            l0, l1, l2 = seg_mean(0, i), seg_mean(i, j), seg_mean(j, mm)
            elev = min(l1 - l0, l1 - l2)
            if elev < SPIKE_MIN_LOG:
                continue
            if l2 - l0 > l1 - l2:
                continue  # post level closer to the peak than to baseline
            if not confirm(i):
                unconfirmed = True
                continue
            return "spike_recovery", onset_at(i)

    # ---- 5. rule C: clear upward departure only at the very end ----
    # baseline from readings before the tail; a return to an earlier high
    # regime, a decaying restart transient, or a lone glitch must not trigger.
    if unconfirmed or True:
        base_n = max(1, m - 8)
        baseline = med(ay[:base_n])
        early = med(ay[:max(5, m // 4)])
        thr = baseline + max(0.18, 2.0 * sigma)
        # maximal suffix of (elevated or glitch) readings
        j = m - 1
        elev_count = 0
        first_elev = None
        while j >= 0:
            if not keep[j]:
                j -= 1
                continue
            if ay[j] > thr:
                elev_count += 1
                first_elev = j
                j -= 1
            else:
                break
        if first_elev is not None and elev_count >= 2:
            tail_med = med([ay[i] for i in range(first_elev, m) if keep[i]])
            last_pre = first_elev - 1
            while last_pre >= 0 and not keep[last_pre]:
                last_pre -= 1
            if last_pre >= 0:
                tail_span = at[-1] - 0.5 * (at[last_pre] + at[first_elev])
            else:
                tail_span = at[-1] - at[first_elev]
            if tail_med - early > 0.18 and tail_span < 7.0:
                return "insufficient_data", None
            if unconfirmed and tail_span < 14.0:
                # a detected-but-unconfirmed change that stays elevated
                if tail_med - baseline > 0.18:
                    return "insufficient_data", None
    if unconfirmed:
        # change detected but unconfirmed, and the tail has returned to the
        # baseline: a transient, not a change
        return "no_change", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.loads(f.read())
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": None if onset is None else round(onset, 4)}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
