# SUMMARY — prefill phase attribution (RANK1_PROFILE=2), 2026-12-05

**Kit:** develop `d310269`, image `tensorfold-dsv41:exl3-tp2-35c3eeadf58b`, FP8 MoE prefill on,
pool 2236416, KV 1901 MiB display / 0 host, spill 64 GiB agreed, clocks 2190/2184 MHz.
**Method:** one boot per size with `RANK1_PROFILE=2`, one cold prefill (cached=0), rank 0 stopped
first to let rank 1 print `prefill_phases_ms`. **`--profile 2` syncs every chunk — tok/s is inflated;
shares are the deliverable.**

## Shares (the result)

| phase | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|
| embed | 0.1% | 0.1% | 0.1% | 0.1% |
| engram | 21.1% | 22.6% | 23.2% | 21.5% |
| mix_attn | 5.0% | 5.3% | 5.3% | 5.1% |
| attn | 24.6% | 26.9% | 28.3% | **31.7%** |
| gather_a | 5.5% | 5.6% | 5.3% | 5.3% |
| mix_ffn | 5.2% | 5.5% | 5.3% | 5.3% |
| moe | **32.6%** | **28.8%** | 27.3% | 26.0% |
| gather_m | 5.8% | 5.3% | 5.2% | 5.0% |
| head | 0.1% | 0.0% | 0.0% | 0.0% |
| total ms (profiled) | 3504 | 12811 | 25556 | 52338 |
| tok/s (profiled) | 2273 | 2442 | 2443 | 2381 |

- **Dominant:** `moe` at 8K (32.6%) and 32K (28.8%); `attn` at 64K (28.3%) and 128K (31.7%).
- **8K → 128K:** `attn` **+7.2 pp**, `moe` **−6.7 pp**; everything else flat (≤0.7 pp).
- **Non-MoE at 128K = 74.0%:** attention 31.7% > Engram 21.5% > gathers 10.3% >
  mix_ffn 5.3% ≈ mix_attn 5.1%; head ~0%.

## Health / restore

- All four boots: KV 1901/0, pool 2236416, arena 3053, regions 1913, spill agreed,
  `moe prefill fp8 self-check ok` (cos 0.9994), MemAvail head 9.5–9.6 GiB / worker 10 GiB.
- No memguard kill, stall, pair-broken, OOM or swap. (Rank 1's `CUDA_ERROR_INVALID_VALUE` is a
  shutdown-only artifact of stopping rank 0 first, after `PeerDown`.)
- Restored: same image on both ranks, no `--profile` on rank 1, `.env`/`scripts/local.sh` sha unchanged,
  `toolcheck.py` OK, temp-0 smoke `DEPLOYMENT OK`, restore 8K cold 2677 tok/s.
- Evidence: `runs/perf/prefill-profile-2026-12-05/` (`REPORT.md`, per-size logs/JSON/salt/clocks/free).
