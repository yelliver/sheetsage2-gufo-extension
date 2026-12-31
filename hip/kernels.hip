#include "hip/bf16.hpp"
#include "hip/kernels.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gufo::models::sheetsage2::hip {
namespace {

constexpr std::size_t kThreads = 256;

void RequireHip(hipError_t status, std::string_view operation) {
  if (status != hipSuccess) {
    throw std::runtime_error("SheetSage2 " + std::string(operation) + ": " +
                             hipGetErrorString(status));
  }
}

std::size_t Blocks(std::size_t elements) {
  return (elements + kThreads - 1U) / kThreads;
}

// Sums one value per thread across the block. `shared` must be 16 floats of
// scratch that no other reduction of this kernel touches.
__device__ float BlockReduceSum(float value, float* shared) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor(value, offset);
  }
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  if (lane == 0) {
    shared[warp] = value;
  }
  __syncthreads();
  const int warps = (static_cast<int>(blockDim.x) + 31) / 32;
  value = static_cast<int>(threadIdx.x) < warps ? shared[threadIdx.x] : 0.0F;
  if (warp == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_xor(value, offset);
    }
  }
  if (threadIdx.x == 0) {
    shared[0] = value;
  }
  __syncthreads();
  return shared[0];
}

__device__ float BlockReduceMax(float value, float* shared) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_xor(value, offset));
  }
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  if (lane == 0) {
    shared[warp] = value;
  }
  __syncthreads();
  const int warps = (static_cast<int>(blockDim.x) + 31) / 32;
  value = static_cast<int>(threadIdx.x) < warps ? shared[threadIdx.x]
                                                : -INFINITY;
  if (warp == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      value = fmaxf(value, __shfl_xor(value, offset));
    }
  }
  if (threadIdx.x == 0) {
    shared[0] = value;
  }
  __syncthreads();
  return shared[0];
}

__global__ void LayerNormKernel(const float* x, const float* w, const float* b,
                                float* y, std::size_t cols, float eps) {
  extern __shared__ float shared[];
  float* cache = shared;
  float* mean_red = shared + cols;
  float* var_red = mean_red + 16;
  const std::size_t row = blockIdx.x;
  const float* source = x + row * cols;
  float sum = 0.0F;
  for (std::size_t i = threadIdx.x; i < cols; i += blockDim.x) {
    const float value = source[i];
    cache[i] = value;
    sum += value;
  }
  const float mean = BlockReduceSum(sum, mean_red) / static_cast<float>(cols);
  float squares = 0.0F;
  for (std::size_t i = threadIdx.x; i < cols; i += blockDim.x) {
    const float delta = cache[i] - mean;
    squares += delta * delta;
  }
  const float inv =
      rsqrtf(BlockReduceSum(squares, var_red) / static_cast<float>(cols) + eps);
  for (std::size_t i = threadIdx.x; i < cols; i += blockDim.x) {
    y[row * cols + i] = (cache[i] - mean) * inv * w[i] + b[i];
  }
}

__global__ void AddBiasKernel(const float* x, const float* bias, float* y,
                              std::size_t total, std::size_t cols) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < total) {
    y[index] = x[index] + bias[index % cols];
  }
}

__global__ void AddResidualKernel(float* x, const float* delta,
                                  std::size_t total) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < total) {
    x[index] += delta[index];
  }
}

__global__ void ScaleAddKernel(float* x, const float* delta, float scale,
                               std::size_t total) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < total) {
    x[index] += scale * delta[index];
  }
}

__global__ void GeluErfKernel(float* x, std::size_t total) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < total) {
    const float value = x[index];
    x[index] = 0.5F * value * (1.0F + erff(value * 0.70710678118654752440F));
  }
}

__global__ void CastBf16Kernel(const float* x, std::uint16_t* y,
                               std::size_t total) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < total) {
    y[index] = Bf16FromFloat(x[index]);
  }
}

__global__ void GluKernel(const float* pw, float* y, std::size_t total,
                          std::size_t cols) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const std::size_t row = index / cols;
  const std::size_t col = index % cols;
  const float gate = pw[row * 2 * cols + cols + col];
  y[index] = pw[row * 2 * cols + col] / (1.0F + expf(-gate));
}

__global__ void DepthwiseKernel(const float* x, const float* w, const float* b,
                                float* y, std::size_t rows, std::size_t cols,
                                int kernel) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * cols) {
    return;
  }
  const std::size_t t = index / cols;
  const std::size_t c = index % cols;
  const int pad = (kernel - 1) / 2;
  float sum = 0.0F;
  for (int j = 0; j < kernel; ++j) {
    const long long source = static_cast<long long>(t) + j - pad;
    if (source >= 0 && source < static_cast<long long>(rows)) {
      sum += w[c * static_cast<std::size_t>(kernel) + j] *
             x[static_cast<std::size_t>(source) * cols + c];
    }
  }
  if (b != nullptr) {
    sum += b[c];
  }
  y[index] = sum;
}

__global__ void GrnMagnitudesKernel(const float* x, float* mag,
                                    std::size_t rows, std::size_t cols) {
  extern __shared__ float shared[];
  const std::size_t c = blockIdx.x;
  float sum = 0.0F;
  for (std::size_t t = threadIdx.x; t < rows; t += blockDim.x) {
    const float value = x[t * cols + c];
    sum += value * value;
  }
  sum = BlockReduceSum(sum, shared);
  if (threadIdx.x == 0) {
    mag[c] = sqrtf(sum);
  }
}

__global__ void GrnMeanKernel(const float* mag, float* mean,
                              std::size_t cols) {
  extern __shared__ float shared[];
  float sum = 0.0F;
  for (std::size_t i = threadIdx.x; i < cols; i += blockDim.x) {
    sum += mag[i];
  }
  sum = BlockReduceSum(sum, shared);
  if (threadIdx.x == 0) {
    mean[0] = sum / static_cast<float>(cols);
  }
}

__global__ void GrnApplyKernel(const float* x, const float* mag,
                               const float* mean, const float* w,
                               const float* b, float* y, std::size_t total,
                               std::size_t cols) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const std::size_t c = index % cols;
  const float value = x[index];
  const float scaled = value * (mag[c] / (mean[0] + 1e-6F));
  y[index] = scaled * w[c] + b[c] + value;
}

__global__ void RopeKernel(float* x, std::size_t rows, std::size_t stride,
                           std::size_t head_dim, const float* inv_freq) {
  const std::size_t half = head_dim / 2;
  const std::size_t heads = stride / head_dim;
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * heads * half) {
    return;
  }
  const std::size_t t = index / (heads * half);
  const std::size_t rest = index % (heads * half);
  const std::size_t head = rest / half;
  const std::size_t i = rest % half;
  float* pair = x + t * stride + head * head_dim;
  float sine, cosine;
  sincosf(static_cast<float>(t) * inv_freq[i], &sine, &cosine);
  const float first = pair[i];
  const float second = pair[i + half];
  pair[i] = first * cosine - second * sine;
  pair[i + half] = first * sine + second * cosine;
}

__global__ void SoftmaxRowsKernel(float* x, std::size_t cols,
                                  std::size_t stride) {
  extern __shared__ float shared[];
  float* cache = shared;
  float* max_red = shared + cols;
  float* sum_red = max_red + 16;
  float* row = x + static_cast<std::size_t>(blockIdx.x) * stride;
  float max_value = -INFINITY;
  for (std::size_t i = threadIdx.x; i < cols; i += blockDim.x) {
    const float value = row[i];
    cache[i] = value;
    max_value = fmaxf(max_value, value);
  }
  max_value = BlockReduceMax(max_value, max_red);
  float sum = 0.0F;
  for (std::size_t i = threadIdx.x; i < cols; i += blockDim.x) {
    const float value = expf(cache[i] - max_value);
    cache[i] = value;
    sum += value;
  }
  sum = BlockReduceSum(sum, sum_red);
  for (std::size_t i = threadIdx.x; i < cols; i += blockDim.x) {
    row[i] = cache[i] / sum;
  }
}

__global__ void EmbedAddKernel(const float* embed, const float* positions,
                               float* h, std::uint32_t token,
                               std::uint32_t pos_row, std::size_t dim) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < dim) {
    h[index] = embed[static_cast<std::size_t>(token) * dim + index] +
               positions[static_cast<std::size_t>(pos_row) * dim + index];
  }
}

__global__ void WriteCacheRowKernel(const float* src, float* dst,
                                    std::size_t row, std::size_t max_out,
                                    std::size_t head_dim,
                                    std::size_t heads) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= heads * head_dim) {
    return;
  }
  const std::size_t head = index / head_dim;
  const std::size_t d = index % head_dim;
  dst[(head * max_out + row) * head_dim + d] = src[index];
}

__global__ void WriteCacheRowsKernel(const float* src, float* dst,
                                     std::size_t row, std::size_t count,
                                     std::size_t max_out, std::size_t head_dim,
                                     std::size_t heads) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t width = heads * head_dim;
  if (index >= count * width) {
    return;
  }
  const std::size_t r = index / width;
  const std::size_t head = index % width / head_dim;
  const std::size_t d = index % head_dim;
  dst[(head * max_out + row + r) * head_dim + d] = src[index];
}

__global__ void CausalMaskKernel(float* scores, std::size_t size) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < size * size && index % size > index / size) {
    scores[index] = -INFINITY;
  }
}

}  // namespace

void LaunchLayerNorm(const float* x, const float* w, const float* b, float* y,
                     std::size_t rows, std::size_t cols, float eps,
                     hipStream_t stream) {
  LayerNormKernel<<<dim3(static_cast<unsigned>(rows)), dim3(kThreads),
                    (cols + 32) * sizeof(float), stream>>>(x, w, b, y, cols,
                                                           eps);
  RequireHip(hipGetLastError(), "layer norm");
}

void LaunchAddBias(const float* x, const float* bias, float* y,
                   std::size_t rows, std::size_t cols,
                   hipStream_t stream) {
  AddBiasKernel<<<dim3(static_cast<unsigned>(Blocks(rows * cols))),
                  dim3(kThreads), 0, stream>>>(x, bias, y, rows * cols, cols);
  RequireHip(hipGetLastError(), "bias add");
}

void LaunchAddResidual(float* x, const float* delta, std::size_t count,
                       hipStream_t stream) {
  AddResidualKernel<<<dim3(static_cast<unsigned>(Blocks(count))), dim3(kThreads),
                      0, stream>>>(x, delta, count);
  RequireHip(hipGetLastError(), "residual add");
}

void LaunchScaleAdd(float* x, const float* delta, float scale,
                    std::size_t count, hipStream_t stream) {
  ScaleAddKernel<<<dim3(static_cast<unsigned>(Blocks(count))), dim3(kThreads),
                   0, stream>>>(x, delta, scale, count);
  RequireHip(hipGetLastError(), "scaled add");
}

void LaunchGeluErf(float* x, std::size_t count, hipStream_t stream) {
  GeluErfKernel<<<dim3(static_cast<unsigned>(Blocks(count))), dim3(kThreads),
                  0, stream>>>(x, count);
  RequireHip(hipGetLastError(), "gelu");
}

void LaunchCastBf16(const float* x, std::uint16_t* y, std::size_t count,
                    hipStream_t stream) {
  CastBf16Kernel<<<dim3(static_cast<unsigned>(Blocks(count))), dim3(kThreads),
                   0, stream>>>(x, y, count);
  RequireHip(hipGetLastError(), "bf16 cast");
}

void LaunchGlu(const float* pw, float* y, std::size_t rows, std::size_t cols,
               hipStream_t stream) {
  GluKernel<<<dim3(static_cast<unsigned>(Blocks(rows * cols))), dim3(kThreads),
              0, stream>>>(pw, y, rows * cols, cols);
  RequireHip(hipGetLastError(), "glu");
}

void LaunchDepthwise(const float* x, const float* w, const float* b, float* y,
                     std::size_t rows, std::size_t cols, int kernel,
                     hipStream_t stream) {
  DepthwiseKernel<<<dim3(static_cast<unsigned>(Blocks(rows * cols))),
                    dim3(kThreads), 0, stream>>>(x, w, b, y, rows, cols,
                                                 kernel);
  RequireHip(hipGetLastError(), "depthwise");
}

void LaunchGrnMagnitudes(const float* x, float* mag, std::size_t rows,
                         std::size_t cols, hipStream_t stream) {
  GrnMagnitudesKernel<<<dim3(static_cast<unsigned>(cols)), dim3(kThreads),
                        16 * sizeof(float), stream>>>(x, mag, rows, cols);
  RequireHip(hipGetLastError(), "grn magnitudes");
}

void LaunchGrnMean(const float* mag, float* mean, std::size_t cols,
                   hipStream_t stream) {
  GrnMeanKernel<<<dim3(1U), dim3(kThreads), 16 * sizeof(float), stream>>>(
      mag, mean, cols);
  RequireHip(hipGetLastError(), "grn mean");
}

void LaunchGrnApply(const float* x, const float* mag, const float* mean,
                    const float* w, const float* b, float* y,
                    std::size_t rows, std::size_t cols, hipStream_t stream) {
  GrnApplyKernel<<<dim3(static_cast<unsigned>(Blocks(rows * cols))),
                   dim3(kThreads), 0, stream>>>(x, mag, mean, w, b, y,
                                                rows * cols, cols);
  RequireHip(hipGetLastError(), "grn apply");
}

void LaunchRope(float* x, std::size_t rows, std::size_t heads,
                std::size_t head_dim, const float* inv_freq,
                hipStream_t stream) {
  RopeKernel<<<dim3(static_cast<unsigned>(
                   Blocks(rows * heads * (head_dim / 2)))),
               dim3(kThreads), 0, stream>>>(x, rows, heads * head_dim,
                                            head_dim, inv_freq);
  RequireHip(hipGetLastError(), "rope");
}

void LaunchSoftmaxRows(float* x, std::size_t rows, std::size_t cols,
                       std::size_t stride, hipStream_t stream) {
  SoftmaxRowsKernel<<<dim3(static_cast<unsigned>(rows)), dim3(kThreads),
                      (cols + 32) * sizeof(float), stream>>>(x, cols, stride);
  RequireHip(hipGetLastError(), "softmax");
}

void LaunchEmbedAdd(const float* embed, const float* positions, float* h,
                    std::uint32_t token, std::uint32_t pos_row,
                    std::size_t dim, hipStream_t stream) {
  EmbedAddKernel<<<dim3(static_cast<unsigned>(Blocks(dim))), dim3(kThreads),
                   0, stream>>>(embed, positions, h, token, pos_row, dim);
  RequireHip(hipGetLastError(), "embed add");
}

void LaunchWriteCacheRow(const float* src, float* dst, std::size_t row,
                         std::size_t max_out, std::size_t head_dim,
                         std::size_t heads, hipStream_t stream) {
  WriteCacheRowKernel<<<dim3(static_cast<unsigned>(Blocks(heads * head_dim))),
                        dim3(kThreads), 0, stream>>>(src, dst, row, max_out,
                                                     head_dim, heads);
  RequireHip(hipGetLastError(), "cache row");
}

void LaunchWriteCacheRows(const float* src, float* dst, std::size_t row,
                          std::size_t count, std::size_t max_out,
                          std::size_t head_dim, std::size_t heads,
                          hipStream_t stream) {
  WriteCacheRowsKernel<<<dim3(static_cast<unsigned>(
                             Blocks(count * heads * head_dim))),
                         dim3(kThreads), 0, stream>>>(src, dst, row, count,
                                                      max_out, head_dim, heads);
  RequireHip(hipGetLastError(), "cache rows");
}

void LaunchCausalMask(float* scores, std::size_t size, hipStream_t stream) {
  CausalMaskKernel<<<dim3(static_cast<unsigned>(Blocks(size * size))),
                     dim3(kThreads), 0, stream>>>(scores, size);
  RequireHip(hipGetLastError(), "causal mask");
}

__global__ void RowDotKernel(const float* __restrict__ a,
                             std::size_t a_head_stride, std::size_t lda,
                             std::size_t col_step, const float* __restrict__ x,
                             std::size_t x_head_stride, std::size_t k,
                             float* __restrict__ y,
                             std::size_t y_head_stride, std::size_t rows,
                             float scale, const float* __restrict__ bias) {
  const std::size_t head = blockIdx.y;
  const std::size_t row =
      static_cast<std::size_t>(blockIdx.x) * 4 + threadIdx.x / 32;
  if (row >= rows) {
    return;
  }
  const std::size_t lane = threadIdx.x % 32;
  const float* a_row = a + head * a_head_stride + head * col_step + row * lda;
  const float* x_row = x + head * x_head_stride;
  float acc = 0.0F;
  for (std::size_t j = lane; j < k; j += 32) {
    acc += a_row[j] * x_row[j];
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_xor(acc, offset);
  }
  if (lane == 0) {
    const float dot = scale * acc;
    y[head * y_head_stride + row] = bias == nullptr ? dot : dot + bias[row];
  }
}

void LaunchRowDot(const float* a, std::size_t a_head_stride, std::size_t lda,
                  std::size_t col_step, const float* x,
                  std::size_t x_head_stride, std::size_t k, float* y,
                  std::size_t y_head_stride, std::size_t rows,
                  std::size_t heads, float scale, hipStream_t stream,
                  const float* bias) {
  RowDotKernel<<<dim3(static_cast<unsigned>((rows + 3) / 4),
                      static_cast<unsigned>(heads)),
                 dim3(128), 0, stream>>>(a, a_head_stride, lda, col_step, x,
                                         x_head_stride, k, y, y_head_stride,
                                         rows, scale, bias);
  RequireHip(hipGetLastError(), "row dot");
}

__global__ void AttnReduceKernel(const float* __restrict__ a,
                                 std::size_t a_head_stride, std::size_t lda,
                                 std::size_t col_step,
                                 const float* __restrict__ x,
                                 std::size_t x_head_stride,
                                 float* __restrict__ y,
                                 std::size_t y_head_stride, std::size_t rows,
                                 std::size_t k) {
  const std::size_t head = blockIdx.x;
  const std::size_t d = threadIdx.x;
  const std::size_t slice = threadIdx.y;
  extern __shared__ float partial[];
  const float* a_head = a + head * a_head_stride + head * col_step;
  const float* x_head = x + head * x_head_stride;
  float acc = 0.0F;
  for (std::size_t i = slice; i < rows; i += 16) {
    acc += x_head[i] * a_head[i * lda + d];
  }
  partial[slice * k + d] = acc;
  __syncthreads();
  if (slice == 0) {
    float sum = 0.0F;
    for (std::size_t s = 0; s < 16; s++) {
      sum += partial[s * k + d];
    }
    y[head * y_head_stride + d] = sum;
  }
}

void LaunchAttnReduce(const float* a, std::size_t a_head_stride,
                      std::size_t lda, std::size_t col_step, const float* x,
                      std::size_t x_head_stride, float* y,
                      std::size_t y_head_stride, std::size_t rows,
                      std::size_t heads, std::size_t k, hipStream_t stream) {
  AttnReduceKernel<<<dim3(static_cast<unsigned>(heads)),
                     dim3(static_cast<unsigned>(k), 16),
                     16 * k * sizeof(float), stream>>>(
      a, a_head_stride, lda, col_step, x, x_head_stride, y, y_head_stride,
      rows, k);
  RequireHip(hipGetLastError(), "attn reduce");
}

}  // namespace gufo::models::sheetsage2::hip

#endif  // ENGINE_ENABLE_HIP