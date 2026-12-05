# perf/engram-dedup-prefetch — SUMMARY

**Verdict: REJECT (not adopted).** `TF_DS_ENGRAM_FAST` (dedup + prefetch), and each half, are within boot noise.

| arm | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|
| off (cold store, first boot) | 2696.4 | 2925.6 | 2883.5 | 2624.0 |
| dedup | 2711.7 | 2919.8 | 2954.7 | 2672.5 |
| prefetch | 2694.8 | 2930.9 | 2956.3 | 2696.9 |
| fast (both) | 2690.3 | 2915.3 | 2958.4 | 2677.8 |
| **off2 (control, warm)** | **2693.5** | **2920.7** | **2944.1** | **2690.1** |

Cold prefill, median tok/s, `cached=0`, 3 reps/size, image `b441afc52818`, 2,190/2,184 MHz. All arms ±0.7 % of the
warm control; OFF↔OFF spans 2.5 %. Decode 59–62 / 60–61 / 85–87 / 118–123 tok/s and TTFT 189–196 / 230–243 /
254–256 ms are flat. `validate` 8/8, `toolcheck` OK, `needle` 131K CORRECT, KV 1901/0, pool 2236416, arena 3053,
MemAvailable 9.3–9.7 GiB, 0 errors.

**Why:** dedup removes 8.6–9.4 % of the Engram rows (24,576 ids → ~22,300 unique, byte-exact self-check), but the
reads are already off the critical path — the engine reads the next chunk ahead and the GPU works through its queue
while the host waits (a `TF_FILL_CHUNKS=0` diagnostic with the same ~205 ms joins is not slower). The 21.5 % `engram`
phase is GPU **mm 8.90 + exchange 17.25 + gate 6.64 ms/call** (rows 0.00), so read-set and read-ahead changes cannot
move it. Next Engram lever: the projection/exchange/gate, not the rows.

Restored: `35c3eeadf58b`, KV 1901/0, pool 2236416, arena 3053, ranks agreed, FP8 self-check, toolcheck OK, smoke OK,
`.env`/`local.sh` unchanged. Details and evidence: `REPORT.md`, `off/ dedup/ prefetch/ fast/ off2/ diag-off-nofill/`.
