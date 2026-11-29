# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

`main.py` (Python 3.13, standard library only) reads one JSON line per `.in`
file in `MAKEFUN_INPUT_DIR` (default `/input`) with keys `timestamps` /
`values` — an irregularly sampled vibration series — and writes one JSON line
per matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`) with keys
`label` / `onset_time`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data` (rules A/B/C from the bounty).

Method (all in log space, amplitudes are positive and noise is
multiplicative):

1. Remove low inactive "floor" readings (a tight low cluster separated by a
   log-gap), then rules A/B (too few / too short active span).
2. Drop isolated glitches with a 5-reading median filter.
3. Fit constant / step / continuous-rise / spike models by least squares
   (prefix sums, O(n)) and pick by BIC, gated by a minimum change size
   (~16% in log) so negligible drift stays `no_change`.
4. Confirm the change (enough readings / span before and after onset), tell a
   step with a ramp from a rise that keeps rising, and verify a spike really
   recovers (post level closer to the pre-spike baseline than to the peak).
   A fitted rise whose first stretch is a flat plateau above the pre-level —
   an operating-level jump, not the climb — has its onset moved to where the
   sustained climb starts.
5. If no change is confirmed, scan the tail for rule C (a clear upward
   departure only at the very end, 2–5 elevated readings, tail span < 7 days).

Onset is the midpoint of the adjacent readings bracketing the fitted split;
the checker accepts anything within 4 days of that bracket.

Dev examples (house scorer): 8/8 passed, score 100.
