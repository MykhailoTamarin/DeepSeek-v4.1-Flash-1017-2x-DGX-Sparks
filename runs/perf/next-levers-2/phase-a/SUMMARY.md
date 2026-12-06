# Phase A summary — FP8 E4M3 dense MLA projections (`TF_DS_LINEAR_FP8`) — ADOPTED on the branch

Plan: `docs/perf/next-levers-2.md` §Phase A. Branch `perf/next-levers-2`, patch `0079-linear-fp8.patch`
(default off), image `19456b52ec91`. Live serve restored to `35c3eeadf58b` after the phase; `.env`
`7afb273d…` / `scripts/local.sh` `2da6768c…` unchanged.

Same-image A/B, salt per boot, `cached=0`:

| prefill tok/s | OFF | ON | delta |
|---|---:|---:|---:|
| 8K | 2,687.7 | 2,881.9 | **+7.2 %** |
| 32K | 2,917.7 | 3,078.0 | **+5.5 %** |
| 64K | 2,943.3 | 3,050.1 | **+3.6 %** |
| 128K | 2,688.2 | 2,754.3 | **+2.5 %** |

decode C1/m1/m2/m4 58.8/60.2/87.0/117.5 vs 59.3/59.9/85.1/118.9; TTFT 64/100/128 197/237/231 vs 207/240/257 ms.
Self-check both ranks `cos=0.999846 rms=1.755e-2`; toolcheck OK, validate 8/8, needle 194,871 CORRECT (71.8 s);
KV 1901/0, pool 2236416, arena 3073 MiB, no errors.

Kernel: `dense_fp8.cu` — 128x128-tile E4M3 `m16n8k32`, 3-stage k64 cp.async, 2 CTAs/SM, B decoded from the EXL3
`mul1` trellis in place (bits 1-6), A quantized per row with the `perm_a_16` fragment order, epilogue
`had_ff_post` * `sa`. Four builds fixed: compare dtype flag, A fragment order, mma k16 pairing; a standalone
harness (`phase-a/harness/`) against the kit's own `unpack` + a plain reference isolated each.

Evidence: `REPORT.md`, `boot-off/`, `boot-on/`, `off*/on-*` JSON+logs, `gates-on.log`, `toolcheck-off.log`.
