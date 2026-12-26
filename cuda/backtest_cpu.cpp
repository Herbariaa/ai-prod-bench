#include <cmath>
#include <cstddef>

extern "C" int backtest_cpu(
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
    for (int i = 0; i < n_assets; ++i) {
        float w[8];
        for (int k = 0; k < n_factors; ++k) {
            w[k] = loadings[static_cast<std::size_t>(k) * n_assets + i];
        }
        float value = 1.0f;
        float peak = 1.0f;
        float max_dd = 0.0f;
        float sum_r = 0.0f;
        float sum_r2 = 0.0f;
        for (int t = 0; t < n_days; ++t) {
            float r = 0.0f;
            for (int k = 0; k < n_factors; ++k) {
                r += w[k] * factors[static_cast<std::size_t>(t) * n_factors + k];
            }
            value *= (1.0f + r);
            if (value > peak) {
                peak = value;
            }
            const float dd = (peak - value) / peak;
            if (dd > max_dd) {
                max_dd = dd;
            }
            sum_r += r;
            sum_r2 += r * r;
        }
        const float mean = sum_r / static_cast<float>(n_days);
        float var = sum_r2 / static_cast<float>(n_days) - mean * mean;
        if (var < 0.0f) {
            var = 0.0f;
        }
        const float vol = std::sqrt(var) * std::sqrt(252.0f);
        out[i] = value;
        out[static_cast<std::size_t>(n_assets) + i] = max_dd;
        out[static_cast<std::size_t>(2) * n_assets + i] = vol;
    }
    return 0;
}
