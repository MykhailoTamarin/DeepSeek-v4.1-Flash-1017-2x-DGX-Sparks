# Host compile — perf/moe-prefill-fp8

`scripts/build-moe-prefill-fp8.sh` fails as shipped on this image:
`$EXL3_EXT` (`/usr/local/lib/python3.12/dist-packages/exllamav3/exllamav3_ext`) does not exist —
this image carries no ExLlamaV3 at all (`vllm_exl3`, `exllamav3_ext`, `exllamav3` all MISSING).
`moe_prefill_tc.cuh` therefore could not find `util.cuh`.

Re-ran the same nvcc line with the ExLlamaV3 headers taken from the vLLM kit's own
`docker/cooperative/upstream/exllamav3.tar.gz` mounted read-only:

  nvcc -std=c++20 -O3 -gencode=arch=compute_121a,code=sm_121a -Xptxas -v -diag-suppress 20012 \
    -Izig/reference/moe_prefill -I<exllamav3_ext> -I<exllamav3_ext>/quant \
    -c zig/reference/moe_prefill/host_compile.cu -o runs/perf/moe-prefill-fp8/host_compile.o

Result: exit 0, 13 kernels, **0 spill stores / 0 spill loads**, sm_121a.
Registers: 118 (2 kernels), 120 (2), 125 (2), 128 (6), worklist 46 (+384 B smem).
Deviation: six kernels sit at 128 registers, one above the doc's 118-127 band.
