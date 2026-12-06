// End-to-end numerical check of dense_fp8.cu against the engine's own unpack kernel and a plain reference.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "dense_fp8.cu"

#define CUK(x) do { CUresult r = (x); if (r) { printf("CUDA driver error %d at %s:%d\n", (int)r, __FILE__, __LINE__); exit(1);} } while (0)
static void chk(const char* w) { cudaError_t e = cudaGetLastError(); if (e) { printf("FAIL %s: %s\n", w, cudaGetErrorString(e)); exit(1);} }

__global__ void ref_gemm(const __half* x, const __half* w, float* raw, int m, int k, int n) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m || c >= n) return;
    float s = 0;
    for (int j = 0; j < k; ++j) s += __half2float(x[(size_t)r * k + j]) * __half2float(w[(size_t)j * n + c]);
    raw[(size_t)r * n + c] = s;
}

// one block of 128 threads per (row, 128-column block): natural-order WHT * 1/sqrt(128) * svh * sa
__global__ void ref_epi(const float* raw, const __half* svh, const float* sa, __nv_bfloat16* out, int m, int n) {
    __shared__ float t[128];
    const int rb = blockIdx.x;
    const int r = rb / (n / 128), cb = (rb % (n / 128)) * 128;
    const int j = threadIdx.x;
    t[j] = raw[(size_t)r * n + cb + j];
    __syncthreads();
    for (int s = 1; s < 128; s <<= 1) {
        float a = t[j];
        float b = t[j ^ s];
        __syncthreads();
        t[j] = (j & s) ? (b - a) : (a + b);
        __syncthreads();
    }
    const float v = t[j] * 0.08838834764831845f * __half2float(svh[cb + j]);
    out[(size_t)r * n + cb + j] = __float2bfloat16(v);
}

int main(int argc, char** argv) {
    const int bits = argc > 1 ? atoi(argv[1]) : 6;
    const int mode = argc > 4 ? atoi(argv[4]) : 0;
    const char* cubin = argc > 2 ? argv[2] : "/home/administrator/.cache/huggingface/tensorfold-dsv41/kit-abe07c7d/kit/cubins/linear.cubin";
    const char* sym = argc > 3 ? argv[3] : "_ZN41_GLOBAL__N__a84a9d84_9_linear_cu_8819841b13unpack_kernelILi12ELi2EEEvPKjP6__halfill";
    const int m = 449, k = 5120, n = 1280;
    int an = n; long as0 = 0, as1 = 0;
    const int k2 = 2 * bits;
    long s0 = 32L * k2, s1 = (long)(k / 16) * s0;
    as0 = s0; as1 = s1;
    const size_t words_bytes = (size_t)k * n * bits / 8;
    printf("bits=%d k2=%d s0=%ld s1=%ld words=%zu\n", bits, k2, s0, s1, words_bytes);

    cudaFree(0);
    CUmodule mod; CUfunction fn;
    CUK(cuModuleLoad(&mod, cubin));
    CUK(cuModuleGetFunction(&fn, mod, sym));

    uint32_t* words; __half *W, *xh, *svh; uint8_t* xq; float *sa, *raw; __nv_bfloat16 *out;
    cudaMalloc(&words, words_bytes); cudaMalloc(&W, (size_t)k * n * 2);
    cudaMalloc(&xh, (size_t)m * k * 2); cudaMalloc(&xq, (size_t)m * k); cudaMalloc(&sa, (size_t)m * 4);
    cudaMalloc(&svh, (size_t)n * 2); cudaMalloc(&raw, (size_t)m * n * 4); cudaMalloc(&out, (size_t)m * n * 2);
    std::mt19937 rng(7);
    std::vector<uint8_t> hw(words_bytes); for (auto& v : hw) v = mode == 1 ? 0 : (rng() & 0xff);
    std::vector<__half> hx((size_t)m * k); for (auto& v : hx) v = mode == 2 ? __float2half(1.0f) : __float2half(((int)(rng() % 2001) - 1000) / 700.0f);
    std::vector<__half> hs(n); for (auto& v : hs) v = __float2half(((int)(rng() % 3) - 1) * 1.0f);
    cudaMemcpy(words, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(xh, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(svh, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice); chk("upload");

    { void* a[] = {&words, &W, &an, &as0, &as1};
      CUresult r = cuLaunchKernel(fn, n / 16, k / 16, 1, 32, 1, 1, 0, 0, a, nullptr);
      if (r) { printf("launch error %d\n", (int)r); return 1; } }
    cudaDeviceSynchronize(); chk("unpack");

    dim3 bg(32, 8), bd(32, 8);
    ref_gemm<<<dim3((n + 31) / 32, (m + 7) / 8), bd>>>(xh, W, raw, m, k, n);
    chk("ref_gemm");
    tf_dense_fp8_quant<<<(m + 7) / 8, 256>>>(xh, k, m, xq, sa);
    chk("quant");
    if (mode == 3) { std::vector<float> ones(m, 1.0f); cudaMemcpy(sa, ones.data(), (size_t)m * 4, cudaMemcpyHostToDevice); }
    if (mode == 4) { std::vector<float> zeros(m, 0.0f); cudaMemcpy(sa, zeros.data(), (size_t)m * 4, cudaMemcpyHostToDevice); }
    ref_epi<<<m * (n / 128), 128>>>(raw, svh, sa, out, m, n);
    chk("ref_epi");
    cudaDeviceSynchronize();

    __nv_bfloat16* got; cudaMalloc(&got, (size_t)m * n * 2);
    const unsigned smem = std::max(3 * (128 * 64 + 1024 * bits), 64 * 136 * 4) + 16;
    dim3 g((m + 127) / 128, n / 128);
    if (bits == 6) tf_dense_fp8_gemm_6<<<g, 256, smem>>>(words, k, n, s0, s1, xq, sa, svh, got, 0, n, m);
    else if (bits == 5) tf_dense_fp8_gemm_5<<<g, 256, smem>>>(words, k, n, s0, s1, xq, sa, svh, got, 0, n, m);
    else if (bits == 2) tf_dense_fp8_gemm_2<<<g, 256, smem>>>(words, k, n, s0, s1, xq, sa, svh, got, 0, n, m);
    else { printf("no instantiation\n"); return 1; }
    cudaDeviceSynchronize(); chk("dense");

    std::vector<__nv_bfloat16> hg((size_t)m * n), hr((size_t)m * n);
    cudaMemcpy(hg.data(), got, hg.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hr.data(), out, hr.size() * 2, cudaMemcpyDeviceToHost);
    double sab = 0, saa = 0, sbb = 0, sd = 0;
    for (size_t i = 0; i < hg.size(); ++i) {
        double a = __bfloat162float(hg[i]), b = __bfloat162float(hr[i]);
        sab += a * b; saa += a * a; sbb += b * b; sd += (a - b) * (a - b);
    }
    printf("cos=%.6f rms_rel=%.4f\n", sab / sqrt(saa * sbb), sqrt(sd / sbb));
    { std::vector<float> hsa(m); cudaMemcpy(hsa.data(), sa, (size_t)m * 4, cudaMemcpyDeviceToHost);
      printf("sa[0..3]=%g %g %g ratio row0=%g\n", hsa[0], hsa[1], hsa[2], __bfloat162float(hg[0]) / __bfloat162float(hr[0])); }
    for (int r = 0; r < 8; ++r) {
        printf("r=%d ref=%.4f got=%.4f ratio=%.3f\n", r, __bfloat162float(hr[(size_t)r * n]), __bfloat162float(hg[(size_t)r * n]), __bfloat162float(hg[(size_t)r * n]) / __bfloat162float(hr[(size_t)r * n]));
    }
    for (int r = 0; r < 2; ++r) {
        printf("row %d ref: ", r); for (int c = 0; c < 6; ++c) printf("%.4f ", __bfloat162float(hr[(size_t)r * n + c]));
        printf("\nrow %d got: ", r); for (int c = 0; c < 6; ++c) printf("%.4f ", __bfloat162float(hg[(size_t)r * n + c]));
        printf("\n");
    }
    return 0;
}
