#include "ops/dotprod.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

#include "common/cuda_check.h"
#include "common/timer.h"
#include "cuda_runtime.h"

namespace {
void init_vector_a(float* data, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    data[i] = static_cast<float>(i % 100) * 0.25f;
  }
}

void init_vector_b(float* data, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    data[i] = static_cast<float>(i % 64) * 0.125f;
  }
}

double host_dotprod(const float* a, const float* b, size_t size) {
  constexpr size_t kPeriodA = 100;
  constexpr size_t kPeriodB = 64;
  constexpr size_t kPeriod = 1600;      // lcm(100, 64)
  constexpr double kPeriodSum = 78025;  // sum over one full 1600-length period

  const size_t full_periods = size / kPeriod;
  const size_t remainder = size % kPeriod;
  double sum = static_cast<double>(full_periods) * kPeriodSum;
  for (size_t i = 0; i < remainder; ++i) {
    const double va = static_cast<double>(i % kPeriodA) * 0.25;
    const double vb = static_cast<double>(i % kPeriodB) * 0.125;
    sum += va * vb;
  }
  return sum;
}

bool check_result(float actual, double expected) {
  const double abs_err = std::abs(static_cast<double>(actual) - expected);
  const double rel_err = abs_err / std::max(std::abs(expected), 1.0);
  constexpr double abs_tol = 64.0;
  constexpr double rel_tol = 5e-5;
  if (abs_err > abs_tol && rel_err > rel_tol) {
    std::cout << "Check failed. actual: " << actual
              << ", expected: " << expected << ", abs_err: " << abs_err
              << ", rel_err: " << rel_err << std::endl;
    return false;
  }
  std::cout << "Check passed. actual: " << actual << ", expected: " << expected
            << std::endl;
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  size_t size = (1 << 15);
  if (argc > 1) {
    size = static_cast<size_t>(std::strtoull(argv[1], nullptr, 10));
  }
  if (size == 0 ||
      size > static_cast<size_t>(std::numeric_limits<int>::max())) {
    std::cerr << "size must be in (0, INT_MAX], got: " << size << std::endl;
    return 1;
  }

  float* a_h = nullptr;
  float* b_h = nullptr;
  float* a_d = nullptr;
  float* b_d = nullptr;
  float* out_d = nullptr;

  CUDA_CHECK(cudaMallocHost(&a_h, size * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&b_h, size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&a_d, size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&b_d, size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&out_d, sizeof(float)));

  init_vector_a(a_h, size);
  init_vector_b(b_h, size);
  const double expected = host_dotprod(a_h, b_h, size);

  CUDA_CHECK(
      cudaMemcpy(a_d, a_h, size * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(b_d, b_h, size * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(out_d, 0, sizeof(float)));

  CudaEventTimer timer;
  CUDA_CHECK(cudaDeviceSynchronize());
  timer.start();
  ops::dot_prod_f32<256>(a_d, b_d, out_d, static_cast<int>(size));
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("dot_prod_f32<256>: %f ms\n", timer.StopMillis());

  float actual = 0.0f;
  CUDA_CHECK(cudaMemcpy(&actual, out_d, sizeof(float), cudaMemcpyDeviceToHost));
  const bool pass = check_result(actual, expected);

  CUDA_CHECK(cudaFree(out_d));
  CUDA_CHECK(cudaFree(b_d));
  CUDA_CHECK(cudaFree(a_d));
  CUDA_CHECK(cudaFreeHost(b_h));
  CUDA_CHECK(cudaFreeHost(a_h));

  return pass ? 0 : 1;
}
