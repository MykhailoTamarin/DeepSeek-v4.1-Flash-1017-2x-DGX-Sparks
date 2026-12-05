// Host-only compile of moe_prefill_tc.cuh (no torch): every kernel instance the binding launches, for ptxas
// resource checks (registers, spills, smem). kernel_study/moe_prefill/host_compile.sh.
// The FP8 E4M3 path is the one TF_DS_MOE_PREFILL_FP8 serves (and the engine integration vendors); K covers
// the pack's routed experts (2, 3) and its shared expert (4, 5).
#include "moe_prefill_tc.cuh"

using namespace dsv41_tc;

template __global__ void dsv41_tc::gu_kernel<2, true>(const void*, int, int, Tables, const int*, const int4*, int*, half*, float, half*);
template __global__ void dsv41_tc::gu_kernel<3, true>(const void*, int, int, Tables, const int*, const int4*, int*, half*, float, half*);
template __global__ void dsv41_tc::gu_kernel<4, true>(const void*, int, int, Tables, const int*, const int4*, int*, half*, float, half*);
template __global__ void dsv41_tc::gu_kernel<2, false>(const void*, int, int, Tables, const int*, const int4*, int*, half*, float, half*);
template __global__ void dsv41_tc::gu_kernel<3, false>(const void*, int, int, Tables, const int*, const int4*, int*, half*, float, half*);
template __global__ void dsv41_tc::gu_kernel<4, false>(const void*, int, int, Tables, const int*, const int4*, int*, half*, float, half*);
template __global__ void dsv41_tc::dn_kernel<2, false>(int, int, Tables, const int*, const half*, const int4*, int*, const half*, void*);
template __global__ void dsv41_tc::dn_kernel<3, false>(int, int, Tables, const int*, const half*, const int4*, int*, const half*, void*);
template __global__ void dsv41_tc::dn_kernel<4, false>(int, int, Tables, const int*, const half*, const int4*, int*, const half*, void*);
template __global__ void dsv41_tc::dn_kernel<2, true>(int, int, Tables, const int*, const half*, const int4*, int*, const half*, void*);
template __global__ void dsv41_tc::dn_kernel<3, true>(int, int, Tables, const int*, const half*, const int4*, int*, const half*, void*);
template __global__ void dsv41_tc::dn_kernel<4, true>(int, int, Tables, const int*, const half*, const int4*, int*, const half*, void*);

// FP8 E4M3 path (DSV41_MOE_PREFILL_FP8 / TF_DS_MOE_PREFILL_FP8), bf16 input and fp32 output as the engine runs it.
#define GU_FP8(K) template __global__ void dsv41_tc::gu_kernel_fp8<K, true, true>( \
    const void*, int, int, int, Tables, const int*, const int4*, int*, void*, float*, float, \
    uint8_t*, float*);
GU_FP8(2)
GU_FP8(3)
GU_FP8(4)
GU_FP8(5)
#define DN_FP8(K) template __global__ void dsv41_tc::dn_kernel_fp8<K, false>( \
    int, int, int, Tables, const int*, const half*, const int4*, int*, const uint8_t*, const float*, void*);
DN_FP8(2)
DN_FP8(3)
DN_FP8(4)
DN_FP8(5)
