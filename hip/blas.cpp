#include "hip/blas.hpp"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace gufo::models::sheetsage2::hip {
namespace {

void RequireBlas(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("SheetSage2 hipBLAS failed: status " +
                             std::to_string(static_cast<int>(status)));
  }
}

}  // namespace

Blas::~Blas() {
  if (handle_ != nullptr) {
    (void)hipblasDestroy(handle_);
  }
}

void Blas::CreateAndBind(hipStream_t stream) {
  RequireBlas(hipblasCreate(&handle_));
  RequireBlas(hipblasSetStream(handle_, stream));
}

void Blas::Gemm(hipblasOperation_t trans_a, hipblasOperation_t trans_b,
                std::size_t m, std::size_t n, std::size_t k, float alpha,
                const float* a, std::size_t lda, const float* b,
                std::size_t ldb, float beta, float* c,
                std::size_t ldc) const {
  RequireBlas(hipblasSgemm(handle_, trans_a, trans_b,
                           static_cast<int>(m), static_cast<int>(n),
                           static_cast<int>(k), &alpha, a,
                           static_cast<int>(lda), b, static_cast<int>(ldb),
                           &beta, c, static_cast<int>(ldc)));
}

void Blas::GemmBf16(hipblasOperation_t trans_a, hipblasOperation_t trans_b,
                    std::size_t m, std::size_t n, std::size_t k,
                    const std::uint16_t* a, std::size_t lda,
                    const std::uint16_t* b, std::size_t ldb, float* c,
                    std::size_t ldc) const {
  const float alpha = 1.0F;
  const float beta = 0.0F;
  RequireBlas(hipblasGemmEx(
      handle_, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
      static_cast<int>(k), &alpha, a, HIP_R_16BF, static_cast<int>(lda), b,
      HIP_R_16BF, static_cast<int>(ldb), &beta, c, HIP_R_32F,
      static_cast<int>(ldc), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

}  // namespace gufo::models::sheetsage2::hip