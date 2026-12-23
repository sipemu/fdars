# Summary: GH #119, minimum Rust versions

Checked with real toolchains: default features build on 1.81. `linalg` fails on 1.84 and 1.86
(`argmin` 0.11 uses `is_multiple_of`, stable since 1.87) and builds on 1.87, if Cargo resolves
dependencies for older compilers. Docs corrected, CI job "MSRV" added, stale versions removed.
Still open in #119: doc examples for the main entry points.
