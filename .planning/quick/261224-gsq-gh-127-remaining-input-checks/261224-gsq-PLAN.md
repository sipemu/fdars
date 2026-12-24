---
quick_id: 261224-gsq
issue: 127
title: Remaining input checks found during GH #118
---

# Plan: GH #127

**Goal:** the functions listed in the issue, and their direct siblings, do not answer or panic on bad input.
Results on valid input keep their bits.

1. **Audit.** Temporary probe (not committed) on the unchanged code: every function of the issue and its
   family with NaN/inf, wrong length, empty input, and a decreasing, repeated or constant grid. An item that an earlier
   issue fixed is recorded with evidence.
2. **Baseline.** Temporary dump of the bits of representative results on the unchanged code.
3. **Tests first:** `tests/bad_input_checks_part4.rs`, run on the unchanged code.
4. **Fixes**, with the shared checks of `grid.rs`, `utility.rs`, `linalg.rs` and `new_data.rs`:
   functions with `Result` return an error; others return NaN of the usual shape and get a `try_*` version.
   Infinite values are accepted where only ranks count, as in the depth functions.
5. Compare the dump, CHANGELOGs, all gates, SUMMARY.
