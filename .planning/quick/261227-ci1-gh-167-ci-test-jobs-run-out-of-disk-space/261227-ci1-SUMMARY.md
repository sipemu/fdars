# GH #167: CI test jobs run out of disk space

- The test job ran two feature sets one after the other in one target directory, on top of a restored cache. On 3ab87902 the runner of the beta job had no space left.
- Each feature set is now a job of its own (3 toolchains x 2 feature sets). The commands and the tests are the same as before.
- Test binaries have line tables instead of full debug information.
- The caches hold the dependencies only, and their keys use the manifests, because Cargo.lock is not in the repository.
- Each test job prints its disk use.
