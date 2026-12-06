# perf/moe-fp8-tuning — FP8 MoE gu pipeline-depth tuning: **REJECTED (flat)**

Branch `perf/moe-fp8-tuning` @ `db6ed90` (+ the evidence commit). Image `tensorfold-dsv41:exl3-tp2-e217f999447f`
(= `perf/moe-fp8-tuning` tree: `develop d310269` + `0076` + the new `0077`). Plan: `docs/perf/moe-fp8-tuning.md`.
Served config: `CONTEXT=1048576`, `POOL=2236416`, `PARALLEL=4`, `MAX_TOKENS=65536`, `SPILL_GIB=64`, `KV_SHARD=0`,
`DISPLAY_KV_MIB=1920`, `TF_DS_MOE_PREFILL_FP8=1`, NCCL bundle from `scripts/local.sh`, `.env`/`local.sh` untouched
(sha256 `7afb273d…` / `2da6768c…`). Clocks 2,190 MHz head / 2,177 MHz worker.

## What was implemented (`0077-moe-fp8-tuning.patch`)

The plan's two low-ratio cases are the shared expert (K=4/5) and the K=2/2 routed layers. The concrete defect found:
`gu_fp8_smem_bytes(5) = 55,312 B`, and the GB10's carveout is **102,400 B/SM** (queried: `smem_per_sm=102400`), so a
shared `5/5` expert's gate+up kernel runs at **1 CTA/SM**; K=2..4 fit 2. (The 0075 `static_assert` only checked K=4.)
`0077` makes the cp.async stage count a template parameter and adds two instantiations behind `TF_DS_MOE_FP8_TUNE`:

| arm | K=2 | K=5 | smem | CTAs/SM |
|---|---|---|---|---|
| unset (`off`) | 3 stages | 3 stages | 36,880 / **55,312** | 2 / **1** |
| `k2` | **4 stages** | 3 | 49,168 / 55,312 | 2 / 1 |
| `k5` | 3 | **2 stages** | 36,880 / 36,880 | 2 / **2** |
| `1` / `both` | 4 | 2 | 49,168 / 36,880 | 2 / 2 |

FP8 decode, scales, epilogue and the first-call self-check are unchanged; the switch is default off. Host compile
(`nvcc 13.3 -arch=sm_121a -Xptxas -v`): **0 spills, 126–128 registers**, all 7 `gu` + 4 `dn` entry points, exact
mangled names load at boot. The boot logged `dsv41: moe fp8 tune=3: K=2 stages=4 (smem 49168 B), K=5 stages=2
(smem 36880 B)`, and the self-check stayed armed (`cos 0.99955/0.99967`).

## A/B (same image, switch per boot, spill 64, 4 streams)

Cold prefill, tok/s medians of 3, unique salt per boot:

| boot | image | switch | 8K | 32K | 64K | 128K |
|---|---|---|---|---:|---:|---:|---:|
| off1 | e217f999447f | unset | 2,604 | 2,923 | 2,933 | 2,675 |
| on | e217f999447f | `1` (both) | 2,710 | 2,940 | 2,971 | 2,709 |
| **off2** | e217f999447f | unset | **2,707** | **2,934** | **2,964** | **2,700** |
| k5 | e217f999447f | `k5` | 2,702 | 2,926 | 2,962 | 2,698 |
| k2 | e217f999447f | `k2` | 2,703 | 2,924 | 2,953 | 2,693 |

**off1 is a cold first boot after the build** (rep 0 at 8K 2,580; the same boot 2,623–2,710 on the next boot), so the
valid control is **off2**. Against off2: on(both) **+0.15 / +0.22 / +0.25 / +0.32 %**, k5 **−0.17 / −0.25 / −0.06 /
−0.06 %**, k2 **−0.12 / −0.33 / −0.37 / −0.26 %** — every arm inside ±0.4 %, i.e. flat. The first A/B's apparent
+4.1 % at 8K was the cold boot, not the patch.

Per-rep spread (min..max) at 128K: off2 2,687..2,702, on 2,685..2,709, k5 2,696..2,703, k2 2,681..2,693.

## Decode / TTFT (unchanged path; samples for non-inferiority)

| arm | decode tok/s | multi 1/2/4 | TTFT 64/100/128 ms |
|---|---:|---|---|
| off1 | 58.97 | 60.84 / 88.57 / 121.64 | 190 / 240 / 260 |
| on | 60.13 | 61.90 / 87.93 / 116.50 | 200 / 240 / 260 |
| off2 | 61.07 | 60.57 / 87.25 / 123.46 | 200 / 240 / 250 |
| k5 | 59.33 | 60.79 / 85.01 / 120.29 | 190 / 240 / 260 |
| k2 | 60.03 | 61.25 / 86.18 / 118.78 | 190 / 230 / 250 |

C4 ranges 116.5–123.5 across boots (±3 % boot noise); the FP8 prefill path is not on the decode path. No systematic
regression.

## Gates (full arms off/on)

- `validate` 8/8 all passed; `toolcheck` OK; `needle` 131K **CORRECT** (off 125,512 tok / 46.76 s; on 125,622 / 46.85 s).
- `exact` 44 cases, **0 errors**; identity checks: off 1 failed (`longresume_1_again == longresume_1`), on 2
  (`… ` + `solo_4 == conc_4`) — FP8 is not bit-exact by design; identity is not the gate.
- Both ranks: KV **1901 MiB display / 0 host**, pool `2236416`, arena **3053**, `the ranks agreed`; self-check armed.
- 0 memguard / stall / pair-broken / OOM / swap in every arm's `errors.txt`; MemAvailable 9.7–10.2 GiB after each boot.

## Verdict — reject

Doubling the shared expert's gu occupancy (1→2 CTAs/SM) and deepening the K=2 pipeline (3→4 stages) are both **flat**
(≤0.4 %) on the served pair. That tests the plan's hypothesis directly: the `gu` kernel is **bandwidth-bound** (the
EXL3 trellis weights per expert/column dominate), not occupancy- or pipeline-bound, so more CTAs or more stages do not
move it. The `moe` phase's remaining gap to the 2× FP8 roofline needs fewer bytes (weight reuse across the two 64-row
items of a 96-row expert, or a 128-row tile — register/epilogue refactor), not this switch. Keep `0077` on the branch
only; it is not adopted and not merged to `develop`.

## Evidence

`runs/perf/moe-fp8-tuning/{off,on,off2,k5,k2}/` (`prefill.json|.log`, `decode.json`, `ttft.json`, `boot.txt`,
`after.txt`, `rank0.log`, `rank1.log`, `errors.txt`; off/on also `validate.log`, `toolcheck.log`, `needle.json|.log`,
`exact.json|.log`), `restore/`, `preflight.txt`, `run_arm.sh`, `run_quick.sh`, this `REPORT.md`/`SUMMARY.md`, and
`ptxas` output in the host-compile log (`runs/perf/moe-fp8-tuning/host_compile.log`).

## Commands

```bash
PREPARE=1 setsid nohup ./start.sh restart > /tmp/opencode/moe-tune-build.log 2>&1 < /dev/null &   # e217f999447f
TF_DS_MOE_FP8_TUNE=1 setsid nohup ./start.sh restart > /tmp/opencode/moe-tune-on-boot.log 2>&1 < /dev/null &
bash runs/perf/moe-fp8-tuning/run_arm.sh on moe-tune-on
# k5 / k2 / off2: run_quick.sh with TF_DS_MOE_FP8_TUNE=k5|k2|unset
```

## Deviations

- The plan's step 2 boots "off first, then on"; off1 was the **first boot after the build** and is cold. off2 (a warm
  unset boot, same image) is the control; both are recorded.
- Extra attribution arms `k5` and `k2` (the plan allows "a parameter chosen at boot"); quick harness only (no gates —
  the code is the same arithmetic, and the full `on` arm carries them).
- Restore used `develop d310269` (derived image `35c3eeadf58b`) because the branch tree derives `e217f999447f`; the
  plan's `PREPARE=0 restart` then boots the live image, not the branch image.

## Restore

`git switch develop` (`d310269`, image `35c3eeadf58b`), `env -u TF_DS_MOE_FP8_TUNE PREPARE=0 ./start.sh restart`:
live on both Sparks, loaded 29.6 s, no `TF_DS_MOE_FP8_TUNE` in either container, KV 1901/0, pool 2236416, arena 3053,
`the ranks agreed`, self-check `cos 0.99955/0.99967`, `toolcheck` OK, temp-0 smoke `DEPLOYMENT OK`, `.env`/`local.sh`
sha256 unchanged. Evidence `restore/boot.txt`, `restore/toolcheck.txt`, `restore/smoke.json`, `restore/selfcheck.txt`.
