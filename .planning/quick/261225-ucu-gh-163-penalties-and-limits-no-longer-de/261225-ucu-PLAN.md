---
quick_id: 261225-ucu
issues: [163]
title: Selected penalties, stopping rules and limits do not depend on the units; smooth_monotone uses its penalty
---

# Plan: GH #163

1. **Baseline** on 67a1d078: every function of the issue with curves, response and grid in units of 1e-9 to 1e6, compared after scaling back; bit dump at ordinary scales.
2. **`lpeer`, `peer`**: confirm the cause (a fixed penalty is equivariant); maximise REML directly; select the penalty for the criterion of the fit. Reference: mgcv; simulated error of beta(t).
3. **`smooth_monotone`**: penalty in the gradient. References: fda and an independent minimiser.
4. **R² of constant responses**: one rule (`r_squared_or_zero`).
5. **Absolute limits**: fix those that are measurably wrong, name the harmless ones.
6. Tests that fail on the baseline, bit comparison, CHANGELOGs, gates, SUMMARY, STATE. Decisions of #164 are not touched.
