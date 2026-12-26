#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>

__global__ void backtest_kernel(
    const float* __restrict__ loadings,
    const float* __restrict__ factors,
    float* __restrict__ out,
    int n_assets,
    int n_days,
    int n_factors
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_assets) {
        return;
    }
    float w[8];
    for (int k = 0; k < n_factors; ++k) {
        w[k] = loadings[static_cast<size_t>(k) * n_assets + i];
    }
    float value = 1.0f;
    float peak = 1.0f;
    float max_dd = 0.0f;
    float sum_r = 0.0f;
    float sum_r2 = 0.0f;
    for (int t = 0; t < n_days; ++t) {
        float r = 0.0f;
        for (int k = 0; k < n_factors; ++k) {
            r += w[k] * factors[static_cast<size_t>(t) * n_factors + k];
        }
        value *= (1.0f + r);
        peak = fmaxf(peak, value);
        const float dd = (peak - value) / peak;
        max_dd = fmaxf(max_dd, dd);
        sum_r += r;
        sum_r2 += r * r;
    }
    const float mean = sum_r / static_cast<float>(n_days);
    float var = sum_r2 / static_cast<float>(n_days) - mean * mean;
    var = fmaxf(var, 0.0f);
    out[i] = value;
    out[static_cast<size_t>(n_assets) + i] = max_dd;
    out[static_cast<size_t>(2) * n_assets + i] = sqrtf(var) * sqrtf(252.0f);
}

extern "C" int backtest_cuda(
    const float* loadings,
    const float* factors,
    float* out,
    int n_assets,
    int n_days,
    int n_factors
) {
    if (n_assets <= 0 || n_days <= 0 || n_factors <= 0 || n_factors > 8) {
        return -1;
    }
    const size_t loadings_bytes = static_cast<size_t>(n_factors) * n_assets * sizeof(float);
    const size_t factors_bytes = static_cast<size_t>(n_days) * n_factors * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(3) * n_assets * sizeof(float);

    float* h_loadings = nullptr;
    float* h_factors = nullptr;
    float* h_out = nullptr;
    float* d_loadings = nullptr;
    float* d_factors = nullptr;
    float* d_out = nullptr;
    cudaStream_t stream = nullptr;

    cudaError_t err = cudaMallocHost(reinterpret_cast<void**>(&h_loadings), loadings_bytes);
    if (err != cudaSuccess) return -2;
    err = cudaMallocHost(reinterpret_cast<void**>(&h_factors), factors_bytes);
    if (err != cudaSuccess) return -2;
    err = cudaMallocHost(reinterpret_cast<void**>(&h_out), out_bytes);
    if (err != cudaSuccess) return -2;
    err = cudaMalloc(reinterpret_cast<void**>(&d_loadings), loadings_bytes);
    if (err != cudaSuccess) return -3;
    err = cudaMalloc(reinterpret_cast<void**>(&d_factors), factors_bytes);
    if (err != cudaSuccess) return -3;
    err = cudaMalloc(reinterpret_cast<void**>(&d_out), out_bytes);
    if (err != cudaSuccess) return -3;
    err = cudaStreamCreate(&stream);
    if (err != cudaSuccess) return -4;

    std::memcpy(h_loadings, loadings, loadings_bytes);
    std::memcpy(h_factors, factors, factors_bytes);

    err = cudaMemcpyAsync(d_loadings, h_loadings, loadings_bytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return -5;
    err = cudaMemcpyAsync(d_factors, h_factors, factors_bytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return -5;

    const int threads = 256;
    const int blocks = (n_assets + threads - 1) / threads;
    backtest_kernel<<<blocks, threads, 0, stream>>>(
        d_loadings, d_factors, d_out, n_assets, n_days, n_factors
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return -6;
    err = cudaMemcpyAsync(h_out, d_out, out_bytes, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return -7;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return -8;

    std::memcpy(out, h_out, out_bytes);

    cudaStreamDestroy(stream);
    cudaFree(d_loadings);
    cudaFree(d_factors);
    cudaFree(d_out);
    cudaFreeHost(h_loadings);
    cudaFreeHost(h_factors);
    cudaFreeHost(h_out);
    return 0;
}

extern "C" int backtest_cuda_device_name(char* buf, int len) {
    if (buf == nullptr || len <= 0) return -1;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return -2;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return -3;
    std::snprintf(buf, static_cast<size_t>(len), "%s", prop.name);
    return 0;
}
