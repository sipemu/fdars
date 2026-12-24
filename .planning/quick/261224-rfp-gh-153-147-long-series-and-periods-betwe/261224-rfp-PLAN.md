---
quick_id: 261224-rfp
issues: [153, 147]
title: Lomb-Scargle searches long series completely, sinusoids are removed at their own period
---

# Plan: GH #153 and #147

**Goal:** no period is missed or misplaced because of a hidden limit or an FFT bin. Results that were right keep their bits.

1. **Baseline.** Bit dump of the public functions of `seasonal/` on 36ae53dd; tests that fail there.
2. **#153.** Grid without the cut at 10000. Above 10000 frequencies: nonuniform FFT (Gaussian gridding) for the sums of
   Press & Rybicki, exact formula where the sine part vanishes. Limit 2^24 frequencies as an error. Reference: scipy.
3. **#147.** Refine the FFT frequency from the coefficients at k-1, k, k+1, jointly for all sinusoids; keep the
   FFT frequency unless the data show another one. Known periods, noise, trends, uneven months.
4. **Siblings.** Measure the other detectors for silent caps and quantised periods.
5. Dump again, CHANGELOGs, all gates, SUMMARY.
