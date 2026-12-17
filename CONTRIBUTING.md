# Contributing

## Test gate — tests must pass 100% on every code change

Every code or patch change **must pass the full host test suite with zero failures** before it is pushed or merged.
A change with a failing test is not ready; fix the code or the test in the same change — never merge with known
failures or skip a failing test.

- **Engine changes** (`zig/patches/*.patch`, `zig/patches-inputs/*.patch`, `zig/Dockerfile`, engine/kit/input pins):
  apply the complete patch series to a fresh `TF_REF` (and `INPUTS_REF` for the inputs patches) and run the host
  tests with Zig 0.17.0:

  ```bash
  # scratch engine checkout at TF_REF, zig/patches/*.patch applied in filename order, then:
  /opt/zig/zig build test          # from the TensorFold native image, or Zig 0.17.0 in PATH
  ```

  Require **100% pass** (every test passes; 0 failures). Record the command and the final pass count in the PR/report
  (for example `zig build test: 651/651 passed`).
- **Recipe changes** (`start.sh`, `stop.sh`, `scripts/*`, `tools/*`, `zig/patches*`):
  - `bash -n start.sh stop.sh scripts/*.sh`
  - `python3 -I -m py_compile tools/*.py scripts/zig_flags.py`
  - run the repository's Python tests (`scripts/test_*.py`, `tools/test_*.py` if present)
  - for a patch change, the engine `zig build test` above must be 100% green as well.
- **Pull requests:** complete the Testing section and the checklist in
  [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md); an agent or human report without a
  100% test pass is incomplete.
