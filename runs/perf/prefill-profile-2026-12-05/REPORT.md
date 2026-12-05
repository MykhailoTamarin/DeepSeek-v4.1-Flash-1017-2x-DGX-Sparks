# Prefill phase attribution — RANK1_PROFILE=2, one size per boot (2026-12-05)

**Purpose:** attribution only. `--profile 2` synchronises the stream at every prompt chunk, so the
absolute times are inflated. The deliverable is the **phase shares**, not tok/s.

**Kit:** head `spark-6b20` (`administrator@192.168.88.56`, `10.100.96.1`), worker `ASUS-Ascent-GX10`
(`10.100.96.2`), one rank per Spark, `--tp 2`.

## 1. Preflight (read-only; nothing edited)

| Item | Value |
|---|---|
| Branch / HEAD | `develop` @ `d310269a298f55deafee586665734db62dd2df83` (`d310269 perf: FP8 E4M3 MoE prefill is 0075 and on by default`) |
| Image (both ranks) | `tensorfold-dsv41:exl3-tp2-35c3eeadf58b` |
| `.env` sha256 | `7afb273db02c3008a627ecb15cd0321b033b359405ce55f142bac4de20292bad` (expected `7afb273d…`) |
| `scripts/local.sh` sha256 | `2da6768c9e19174fdd6ad0898812abef5598d31c69443313ae7ad500170c1f32` (expected `2da6768c…`) |
| `CONTEXT` / `POOL` / `PARALLEL` / `MAX_TOKENS` / `SPILL_GIB` | `1048576` / `2236416` / `4` / `65536` / `64` |
| `API_KEY` / FP8 / window / fill | `0` / `TF_DS_MOE_PREFILL_FP8=1` / `TF_DS_PROMPT_WINDOW_ROWS=128` / `TF_FILL_*` 1/1/8192 |
| Boot state before | KV `1901 MiB` display / `0` host, pool `2236416`, arena `3053 MiB`, shared regions `1913 MiB`, `the ranks agreed` |
| Free / disk (head) | `MemAvailable 8.4 GiB`; `/` 933G/3.7T (27%) |
| Free / disk (worker) | `MemAvailable 9.3 GiB`; `/` 620G/916G (72%) |
| Spill namespaces (head) | `native-spill-1eae47eaf4e2879c` 1.9G + `native-spill-c645c99e217b8947` 2.4G (`keep_builds=1`) |
| Spill namespaces (worker) | `native-spill-be39a9b900df3b65` 1.9G + `native-spill-566e0408068d2ffc` 2.7G |
| Clocks | head `2190 MHz`, worker `2184 MHz` (all four boots) |

Config was not changed; the profile was set per boot only (`env RANK1_PROFILE=2 ./start.sh restart`).

## 2. Method

Per size: boot with `RANK1_PROFILE=2`, wait for `LIVE` + `/health` `warming:false`, one cold prefill
with a unique salt, then `docker stop -t 90` **rank 0 first**, read rank 1's `prefill_phases_ms` line,
then `./stop.sh`. The engine prints per-chunk means (`tm.ms[i] / tm.rounds`) and `"chunks": tm.rounds`;
totals below are `mean × chunks`. That reconstruction matches bench TTFT to ≤1.3% at every size,
which validates the interpretation.

```
setsid nohup env RANK1_PROFILE=2 ./start.sh restart > runs/perf/prefill-profile-2026-12-05/<size>-start.log 2>&1 < /dev/null &
PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite prefill --prefill-sizes <size> \
  --reps 1 --salt "profile-<size>-<epoch>" --health --metrics \
  --out runs/perf/prefill-profile-2026-12-05/<size>.json
docker stop -t 90 dsv41-1017-exl3-tf          # rank 0; rank 1 then prints its profile
ssh ASUS-Ascent-GX10 "docker logs --tail 500 dsv41-1017-exl3-tf" > .../<size>-rank1.log
./stop.sh
```

Every boot logged `--profile 2` in rank 1's process args; every bench had `cached_tokens=0`; every
`/health` snapshot before and after the run had `pair.stalled=false`, `pair.broken=false`.

### Measurement note on prompt size

`tools/bench.py` builds prose to the requested target; actual `prompt_tokens` are ~96% of target
(7873 / 31408 / 62768 / 125575 for 8192 / 32768 / 65536 / 131072 — the same ratio as every prior run
in `runs/perf/`). `cached=0` held in every case, so no run was discarded.

## 3. Results

### 3.1 Per size (totals over the pass; shares are the deliverable)

**8192** — chunks 5, `prompt_tokens` 7873, cached 0, TTFT 3.46 s, 2273 tok/s (profiled)

| phase | total ms | share |
|---|---:|---:|
| embed | 1.9 | 0.1% |
| engram | 740.7 | **21.1%** |
| mix_attn | 175.2 | 5.0% |
| attn | 861.7 | **24.6%** |
| gather_a | 193.8 | 5.5% |
| mix_ffn | 182.3 | 5.2% |
| moe | 1143.6 | **32.6%** |
| gather_m | 202.2 | 5.8% |
| head | 2.3 | 0.1% |
| **sum** | **3503.7** | 100% |

**32768** — chunks 12, `prompt_tokens` 31408, cached 0, TTFT 12.86 s, 2442 tok/s (profiled)

| phase | total ms | share |
|---|---:|---:|
| embed | 7.1 | 0.1% |
| engram | 2892.0 | **22.6%** |
| mix_attn | 679.0 | 5.3% |
| attn | 3444.0 | **26.9%** |
| gather_a | 718.1 | 5.6% |
| mix_ffn | 701.1 | 5.5% |
| moe | 3691.1 | **28.8%** |
| gather_m | 676.3 | 5.3% |
| head | 2.5 | 0.0% |
| **sum** | **12811.2** | 100% |

**65536** — chunks 19, `prompt_tokens` 62768, cached 0, TTFT 25.70 s, 2443 tok/s (profiled)

| phase | total ms | share |
|---|---:|---:|
| embed | 14.0 | 0.1% |
| engram | 5929.7 | **23.2%** |
| mix_attn | 1353.6 | 5.3% |
| attn | 7222.6 | **28.3%** |
| gather_a | 1363.8 | 5.3% |
| mix_ffn | 1363.6 | 5.3% |
| moe | 6977.6 | **27.3%** |
| gather_m | 1329.0 | 5.2% |
| head | 2.3 | 0.0% |
| **sum** | **25556.3** | 100% |

**131072** — chunks 35, `prompt_tokens` 125575, cached 0, TTFT 52.74 s, 2381 tok/s (profiled)

| phase | total ms | share |
|---|---:|---:|
| embed | 28.2 | 0.1% |
| engram | 11249.9 | **21.5%** |
| mix_attn | 2685.6 | 5.1% |
| attn | 16616.8 | **31.7%** |
| gather_a | 2761.4 | 5.3% |
| mix_ffn | 2757.9 | 5.3% |
| moe | 13602.1 | **26.0%** |
| gather_m | 2633.6 | 5.0% |
| head | 2.5 | 0.0% |
| **sum** | **52337.8** | 100% |

### 3.2 Shares side by side

| phase | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|
| embed | 0.1% | 0.1% | 0.1% | 0.1% |
| engram | 21.1% | 22.6% | 23.2% | 21.5% |
| mix_attn | 5.0% | 5.3% | 5.3% | 5.1% |
| attn | 24.6% | 26.9% | 28.3% | 31.7% |
| gather_a | 5.5% | 5.6% | 5.3% | 5.3% |
| mix_ffn | 5.2% | 5.5% | 5.3% | 5.3% |
| moe | 32.6% | 28.8% | 27.3% | 26.0% |
| gather_m | 5.8% | 5.3% | 5.2% | 5.0% |
| head | 0.1% | 0.0% | 0.0% | 0.0% |
| total ms | 3504 | 12811 | 25556 | 52338 |

### 3.3 Dominant phase and the 8K → 128K change

- **8K: `moe` 32.6%**, `attn` second at 24.6%, `engram` 21.1%.
- **32K: `moe` 28.8%** (still first), `attn` 26.9%, `engram` 22.6%.
- **64K: `attn` 28.3%** overtakes `moe` 27.3%; `engram` 23.2%.
- **128K: `attn` 31.7%**, `moe` 26.0%, `engram` 21.5%.

The whole 8K → 128K move is **attention vs MoE sharing**: `attn` **+7.2 pp** (862 → 16,617 ms) and
`moe` **−6.7 pp** (1,144 → 13,602 ms). Everything else is flat: `engram` +0.4 pp, `mix_attn` +0.1,
`mix_ffn` +0.1, `gather_a` −0.3, `gather_m` −0.7, `embed`/`head` ≤0.1 pp.

**Answer to the question the task posed:** of the non-MoE time at 128K (`74.0%`), the largest single
component is **attention (`attn` 31.7%)**, then **Engram (`engram` 21.5%)**, then the two gathers
(`gather_a` 5.3% + `gather_m` 5.0% = 10.3%), `mix_ffn` 5.3%, `mix_attn` 5.1%. `head` is negligible
(0.0%). Engram and attention together are ~53% of the pass at 128K.

### 3.4 Profile inflation (sanity check only — not A/B numbers)

Baseline (same image, no profile, medians of 3, `LOCAL.md` §6.1): 2694 / 2929 / 2954 / 2698 tok/s.
Profiled: 2273 / 2442 / 2443 / 2381 tok/s ⇒ **−15.7% / −16.6% / −17.3% / −11.7%**. That is the
`--profile 2` per-chunk sync cost. The server's own `/metrics` view of the same runs was
2278.9 / 2448.2 / 2450.2 / 2387.6 tok/s.

## 4. Boot / memory / correctness

| Boot | KV | pool | arena | shared regions | spill | boot MemAvail (head / worker) |
|---|---|---|---|---|---|---|
| 8K | 1901 MiB display / 0 host | 2236416 | 3053 MiB | 1913 MiB | `the ranks agreed` | 9.7 / 10.6 GiB |
| 32K | same | same | 3053 | 1913 | agreed | 9.7 / 10.6 GiB |
| 64K | same | same | 3053 | 1913 | agreed | 9.6 / 10.5 GiB |
| 128K | same | same | 3053 | 1913 | agreed | 9.6 / 10.6 GiB |

- `MemAvailable` after each bench: head **9.5 / 9.5 / 9.6 / 9.6 GiB**, worker **10 / 10 / 10 / 10 GiB**
  (never near the 2.5 GiB memguard floor).
- `moe prefill fp8 self-check ok` on every boot (e.g. `max_rel=1.747e-3 rms_rel=3.456e-2 cos=0.999404`,
  `rows=2048, K=3/3`), engaged and not disarmed.
- No memguard kill, no stall, no pair-broken, no OOM, no swap spike. `memguard.log` has one kill line
  total, dated **2026-11-05**; today's five "watching" lines only.
- Rank 1 logged `cuEventSynchronize: CUDA_ERROR_INVALID_VALUE` + `{"follow_refused": "CudaFailed"}`
  **at shutdown**, after rank 0 was stopped and the peer went down (`follow: PeerDown`). It is a
  shutdown-path artifact of the manual stop order, not seen while serving: every bench's before/after
  `/health` reported `stalled=false, broken=false`.

## 5. Restore

`env -u RANK1_PROFILE PREPARE=0 ./start.sh restart` → `LIVE`, `/health` `{"status":"ok","warming":false}`.

- Image `tensorfold-dsv41:exl3-tp2-35c3eeadf58b` on **both** ranks, both `Up`.
- KV `1901 MiB` display / `0` host, pool `2236416`, arena `3053 MiB`, `the ranks agreed`.
- Rank 1 process args contain **no** `--profile`.
- `.env` sha256 `7afb273d…` and `scripts/local.sh` sha256 `2da6768c…` **unchanged**.
- `PORT=8888 MODEL=deepseek-v4.1-flash python3 tools/toolcheck.py` → **OK** (`tags is a JSON array`).
- Temp-0 smoke → **`DEPLOYMENT OK`**.
- Restore-time cold 8K check: 2677.5 tok/s (baseline band 2694), FP8 self-check re-ran OK
  (`rows=350, cos=0.9995`) — the restore is serving with FP8 on.

## 6. Caveats and deviations

1. **`--profile 2` inflates absolute times** (sync at every chunk). Only the shares are meaningful;
   the tok/s column exists to document the overhead, not to compare configurations.
2. `prompt_tokens` ≠ nominal size (harness prose); `cached=0` was the gate and held everywhere.
3. `./stop.sh` stops rank 1 first, which would lose the profile; the documented order was used instead:
   `docker stop` rank 0, read rank 1, then `./stop.sh` (the script's banner specifies exactly this).
4. Phase numbers are **per-chunk means**; totals = mean × `chunks` (see §2).
5. The requested `spark-testing` skill is not installed in this session (skill load failed); the
   `AGENTS.md` + `LOCAL.md` run rules were followed instead.
6. `LOCAL.md` was **not** edited, per the task's instruction. Proposed record for a later edit:
   §6.1 entry with this table, and a note in §2's "deliberately not enabled" row that `RANK1_PROFILE=2`
   was used once for attribution (it stays off for serving).

## 7. Evidence

All under `runs/perf/prefill-profile-2026-12-05/`:

| file | content |
|---|---|
| `<size>-start.log` | launcher output: boot lines, KV/pool/arena/spill, smoke, `LIVE` |
| `<size>.json` | bench JSON (run, health/metrics snapshots, salt, prompt_tokens, cached) |
| `<size>-rank1.log` / `-rank1-full.log` | rank 1 log after rank 0 stopped; `prefill_phases_ms` line |
| `<size>-salt.txt`, `<size>-clock-*.txt`, `<size>-free-*.txt` | salt, clocks, MemAvailable per boot |
| `restore.log`, `restore-toolcheck.txt`, `restore-smoke.txt`, `restore-selfcheck.txt`, `restore-verify-8192.json` | restore verification |
