// Standalone address check for dense_fp8.cu: the same shapes the engine's first prompt GEMM uses.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "dense_fp8.cu"

static void chk(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { printf("FAIL %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
    printf("ok %s\n", what);
}

int main(int argc, char** argv) {
    const int bits = argc > 1 ? atoi(argv[1]) : 1;
    const int m = 449, k = 5120, n = 1280;
    const long s0 = 64L * bits, s1 = (long)(k / 16) * s0;
    const size_t words_bytes = (size_t)k * n * bits / 8;
    printf("bits=%d m=%d k=%d n=%d s0=%ld s1=%ld words=%zu\n", bits, m, k, n, s0, s1, words_bytes);

    __half *xh; uint8_t *xq; float *sa; __nv_bfloat16 *out; __half *svh; uint32_t *words; float *outf;
    cudaMalloc(&xh, (size_t)m * k * 2);
    cudaMalloc(&xq, (size_t)m * k);
    cudaMalloc(&sa, (size_t)m * 4);
    cudaMalloc(&out, (size_t)m * n * 2);
    cudaMalloc(&outf, (size_t)m * n * 4);
    cudaMalloc(&svh, (size_t)n * 2);
    cudaMalloc(&words, words_bytes);
    std::mt19937 rng(1);
    std::vector<__half> hxh((size_t)m * k);
    for (auto& v : hxh) v = __float2half(((int)(rng() % 2001) - 1000) / 700.0f);
    std::vector<uint8_t> hw(words_bytes);
    for (auto& v : hw) v = rng() & 0xff;
    std::vector<__half> hsv(n);
    for (auto& v : hsv) v = __float2half((rng() % 101 - 50) / 50.0f);
    chk("alloc"); cudaMemcpy(xh, hxh.data(), hxh.size() * 2, cudaMemcpyHostToDevice); chk("up-xh");
    cudaMemcpy(words, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(svh, hsv.data(), hsv.size() * 2, cudaMemcpyHostToDevice);
    chk("upload");

    tf_dense_fp8_quant<<< (m + 7) / 8, 256 >>>(xh, k, m, xq, sa);
    chk("quant");
    const unsigned smem = std::max(3 * (128 * 64 + 1024 * bits), 64 * 136 * 4) + 16;
    dim3 g((m + 127) / 128, n / 128);
    if (bits == 1) tf_dense_fp8_gemm_1<<<g, 256, smem>>>(words, k, n, s0, s1, xq, sa, svh, out, 0, n, m);
    if (bits == 2) tf_dense_fp8_gemm_2<<<g, 256, smem>>>(words, k, n, s0, s1, xq, sa, svh, out, 0, n, m);
    if (bits == 5) tf_dense_fp8_gemm_5<<<g, 256, smem>>>(words, k, n, s0, s1, xq, sa, svh, out, 0, n, m);
    chk("gemm bf16");
    cudaDeviceSynchronize();
    chk("sync bf16");
    if (bits == 1) tf_dense_fp8_gemm_1<<<g, 256, smem>>>(words, k, n, s0, s1, xq, sa, svh, outf, 1, n, m);
    if (bits == 2) tf_dense_fp8_gemm_2<<<g, 256, smem>>>(words, k, n, s0, s1, xq, sa, svh, outf, 1, n, m);
    if (bits == 5) tf_dense_fp8_gemm_5<<<g, 256, smem>>>(words, k, n, s0, s1, xq, sa, svh, outf, 1, n, m);
    cudaDeviceSynchronize();
    chk("sync fp32");
    std::vector<float> ssa(4); cudaMemcpy(ssa.data(), sa, 16, cudaMemcpyDeviceToHost);
    printf("sa[0..3] = %g %g %g %g\n", ssa[0], ssa[1], ssa[2], ssa[3]);
    std::vector<unsigned char> qx(8); cudaMemcpy(qx.data(), xq, 8, cudaMemcpyDeviceToHost);
    printf("xq[0..7] = %d %d %d %d %d %d %d %d\n", qx[0],qx[1],qx[2],qx[3],qx[4],qx[5],qx[6],qx[7]);
    std::vector<__nv_bfloat16> got(16);
    cudaMemcpy(got.data(), out, 32, cudaMemcpyDeviceToHost);
    printf("out[0..3] = %f %f %f %f\n", __bfloat162float(got[0]), __bfloat162float(got[1]), __bfloat162float(got[2]), __bfloat162float(got[3]));
    printf("PASS\n");
    return 0;
}
