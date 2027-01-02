#ifndef GUFO_MODELS_SHEETSAGE2_HIP_KERNELS_HPP_
#define GUFO_MODELS_SHEETSAGE2_HIP_KERNELS_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::sheetsage2::hip {

// Every kernel reads frame-major activations: a [rows][cols] buffer with the
// column contiguous, the mirror of the channel-major ggml tensors of the
// reference. Launchers throw std::runtime_error on a HIP failure.

/// `y = normalize(x) * w + b` per row, the LayerNorm over the contiguous
/// columns. `y` may be `x`.
void LaunchLayerNorm(const float* x, const float* w, const float* b, float* y,
                     std::size_t rows, std::size_t cols, float eps,
                     hipStream_t stream);

/// `y = x + bias` broadcast over rows; `y` may be `x`.
void LaunchAddBias(const float* x, const float* bias, float* y,
                   std::size_t rows, std::size_t cols, hipStream_t stream);

/// `x += delta`, element-wise.
void LaunchAddResidual(float* x, const float* delta, std::size_t count,
                       hipStream_t stream);

/// `x += scale * delta`, element-wise.
void LaunchScaleAdd(float* x, const float* delta, float scale,
                    std::size_t count, hipStream_t stream);

/// `x = 0.5 * x * (1 + erf(x / sqrt(2)))`, element-wise, in place.
void LaunchGeluErf(float* x, std::size_t count, hipStream_t stream);

/// `y = bf16(x)`, element-wise, rounded to nearest even.
void LaunchCastBf16(const float* x, std::uint16_t* y, std::size_t count,
                    hipStream_t stream);

/// The gated linear unit of the conv module: `y[t][c] = pw[t][c] *
/// sigmoid(pw[t][cols + c])` over a [rows][2 * cols] input.
void LaunchGlu(const float* pw, float* y, std::size_t rows, std::size_t cols,
               hipStream_t stream);

/// Depthwise convolution along time with zero padding of (kernel - 1) / 2 on
/// both sides: `y[t][c] = sum_j w[c * kernel + j] * x[t + j - pad][c]`, plus
/// `b[c]` when `b` is not null. The weight is [cols][kernel].
void LaunchDepthwise(const float* x, const float* w, const float* b, float* y,
                     std::size_t rows, std::size_t cols, int kernel,
                     hipStream_t stream);

/// `mag[c] = sqrt(sum_t x[t][c]^2)`, the global response norm magnitudes.
void LaunchGrnMagnitudes(const float* x, float* mag, std::size_t rows,
                         std::size_t cols, hipStream_t stream);

/// `mean[0] = mean_c mag[c]`, one block.
void LaunchGrnMean(const float* mag, float* mean, std::size_t cols,
                   hipStream_t stream);

/// `y[t][c] = x * (mag[c] / (mean[0] + 1e-6)) * w[c] + b[c] + x`.
void LaunchGrnApply(const float* x, const float* mag, const float* mean,
                    const float* w, const float* b, float* y,
                    std::size_t rows, std::size_t cols, hipStream_t stream);

/// NeoX rotary embedding in place over a [rows][heads * head_dim] query or
/// key: row `t` rotates pair `(i, i + head_dim / 2)` of every head by the
/// angle `t * inv_freq[i]`. `inv_freq` holds head_dim / 2 floats.
void LaunchRope(float* x, std::size_t rows, std::size_t heads,
                std::size_t head_dim, const float* inv_freq,
                hipStream_t stream);

/// Softmax over the contiguous columns of every row, in place, with the
/// reference's max subtraction. `stride` is the row pitch in floats; it equals
/// `cols` for packed buffers.
void LaunchSoftmaxRows(float* x, std::size_t rows, std::size_t cols,
                       std::size_t stride, hipStream_t stream);

/// `h = embed[token] + positions[pos_row]`, both [dim] rows.
void LaunchEmbedAdd(const float* embed, const float* positions, float* h,
                    std::uint32_t token, std::uint32_t pos_row,
                    std::size_t dim, hipStream_t stream);

/// Writes one head-split row into the self-attention cache: the cache is
/// [heads][max_out][head_dim] and `src` the projected [heads * head_dim]
/// vector, so `dst[(h * max_out + row) * head_dim + d] = src[h * head_dim +
/// d]`.
void LaunchWriteCacheRow(const float* src, float* dst, std::size_t row,
                         std::size_t max_out, std::size_t head_dim,
                         std::size_t heads, hipStream_t stream);

/// LaunchWriteCacheRow for `count` consecutive rows from `row` on: `src` is
/// [count][heads * head_dim].
void LaunchWriteCacheRows(const float* src, float* dst, std::size_t row,
                          std::size_t count, std::size_t max_out,
                          std::size_t head_dim, std::size_t heads,
                          hipStream_t stream);

/// Hides later positions from a [size][size] score matrix, one query per row:
/// entries right of the diagonal become -infinity.
void LaunchCausalMask(float* scores, std::size_t size, hipStream_t stream);

/// Batched row dots: `y[head][i] = scale * dot(a + head * a_head_stride +
/// head * col_step + i * lda, x + head * x_head_stride, k)` over `rows` rows
/// of every head, plus `bias[i]` when `bias` is not null. One warp per row. This stands in for the GEMV of the
/// decoder, whose single-column rocBLAS FP32 kernels do not load on
/// gfx1151.
void LaunchRowDot(const float* a, std::size_t a_head_stride, std::size_t lda,
                  std::size_t col_step, const float* x,
                  std::size_t x_head_stride, std::size_t k, float* y,
                  std::size_t y_head_stride, std::size_t rows,
                  std::size_t heads, float scale, hipStream_t stream,
                  const float* bias = nullptr);

/// Batched weighted column sums: `y[head][d] = sum_i x[head * x_head_stride +
/// i] * a[head * a_head_stride + head * col_step + i * lda + d]` over `rows`
/// rows and `k` outputs per head. One block per head, its threads splitting
/// the reduction.
void LaunchAttnReduce(const float* a, std::size_t a_head_stride,
                      std::size_t lda, std::size_t col_step, const float* x,
                      std::size_t x_head_stride, float* y,
                      std::size_t y_head_stride, std::size_t rows,
                      std::size_t heads, std::size_t k, hipStream_t stream);

}  // namespace gufo::models::sheetsage2::hip

#endif  // GUFO_MODELS_SHEETSAGE2_HIP_KERNELS_HPP_