#ifndef GUFO_MODELS_SHEETSAGE2_HIP_BLAS_HPP_
#define GUFO_MODELS_SHEETSAGE2_HIP_BLAS_HPP_

#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::sheetsage2::hip {

/// The hipBLAS handle of the whole pipeline. The verified reference computes
/// in float32 through the plain Sgemm entry point; GemmBf16 serves the opt-in
/// BF16 encoder. Every call runs on the
/// stream bound at construction; throws std::runtime_error on failure.
///
/// Only matrices go through hipBLAS: rocBLAS on gfx1151 has no loadable FP32
/// kernel for a single-column result (Gemm with n == 1 or Sgemv), so the
/// decoder's vectors use the row-dot and attention-reduce kernels instead.
class Blas {
 public:
  Blas() = default;
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;
  ~Blas();

  /// Creates the handle and binds it to `stream`.
  void CreateAndBind(hipStream_t stream);

  /// C = alpha * op(A) op(B) + beta * C, the raw hipblasSgemm. The derived
  /// row-major call patterns (activations frame-major [rows][cols], weights
  /// [out][in] row-major) live in the runtime:
  ///   linear Y[n][m] = X[n][k] W^T:
  ///     gemm(T, N, m, n, k, W lda=k, X ldb=k, Y ldc=m).
  void Gemm(hipblasOperation_t trans_a, hipblasOperation_t trans_b,
            std::size_t m, std::size_t n, std::size_t k, float alpha,
            const float* a, std::size_t lda, const float* b, std::size_t ldb,
            float beta, float* c, std::size_t ldc) const;

  /// C = op(A) op(B) with BF16 inputs, computed and written in FP32.
  void GemmBf16(hipblasOperation_t trans_a, hipblasOperation_t trans_b,
                std::size_t m, std::size_t n, std::size_t k,
                const std::uint16_t* a, std::size_t lda, const std::uint16_t* b,
                std::size_t ldb, float* c, std::size_t ldc) const;

 private:
  hipblasHandle_t handle_{nullptr};
};

}  // namespace gufo::models::sheetsage2::hip

#endif  // GUFO_MODELS_SHEETSAGE2_HIP_BLAS_HPP_