#include "ops/reduce.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

#include "common/cuda_check.h"
#include "common/timer.h"
#include "cuda_runtime.h"

namespace {
void init_vector(float* data, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    data[i] = static_cast<float>(i % 100) * 0.25f;
  }
}

double host_sum_formula(size_t size) {
  constexpr size_t kPeriod = 100;
  constexpr double kScale = 0.25;
  constexpr double kPeriodSum =
      kScale * (static_cast<double>(kPeriod - 1) * kPeriod / 2.0);

  const size_t full_periods = size / kPeriod;
  const size_t remainder = size % kPeriod;
  const double remainder_sum =
      remainder == 0
          ? 0.0
          : kScale * (static_cast<double>(remainder - 1) * remainder / 2.0);
  return static_cast<double>(full_periods) * kPeriodSum + remainder_sum;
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

void kernel_call_common(float* input_d, float* output_d, int size,
                        CudaEventTimer& timer, ops::KernelPtr func,
                        const char* func_name) {
  CUDA_CHECK(cudaDeviceSynchronize());
  timer.start();
  func(input_d, output_d, static_cast<int>(size));
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("%s<256>: %f ms\n", func_name, timer.StopMillis());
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

  float* input_h = nullptr;
  float* input_d = nullptr;
  float* output_d = nullptr;
  CUDA_CHECK(cudaMallocHost(&input_h, size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&input_d, size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&output_d, sizeof(float)));

  init_vector(input_h, size);
  const double expected = host_sum_formula(size);
  CUDA_CHECK(cudaMemcpy(input_d, input_h, size * sizeof(float),
                        cudaMemcpyHostToDevice));

  CudaEventTimer timer;

  kernel_call_common(input_d, output_d, size, timer,
                     ops::reduce_sum_f32_naive<256>, "reduce_sum_f32_naive");
  CUDA_CHECK(cudaMemcpy(input_d, input_h, size * sizeof(float),
                        cudaMemcpyHostToDevice));

  kernel_call_common(input_d, output_d, size, timer,
                     ops::reduce_sum_f32_v2<256>, "reduce_sum_f32_v2");
  CUDA_CHECK(cudaMemcpy(input_d, input_h, size * sizeof(float),
                        cudaMemcpyHostToDevice));

  kernel_call_common(input_d, output_d, size, timer,
                     ops::reduce_sum_f32_v3<256>, "reduce_sum_f32_v3");
  CUDA_CHECK(cudaMemcpy(input_d, input_h, size * sizeof(float),
                        cudaMemcpyHostToDevice));

  kernel_call_common(input_d, output_d, size, timer,
                     ops::reduce_sum_f32_v4<256>, "reduce_sum_f32_v4");
  CUDA_CHECK(cudaMemcpy(input_d, input_h, size * sizeof(float),
                        cudaMemcpyHostToDevice));

  kernel_call_common(input_d, output_d, size, timer,
                     ops::reduce_sum_f32_v5<256>, "reduce_sum_f32_v4");
  CUDA_CHECK(cudaMemcpy(input_d, input_h, size * sizeof(float),
                        cudaMemcpyHostToDevice));

  float actual = 0.0f;
  CUDA_CHECK(
      cudaMemcpy(&actual, output_d, sizeof(float), cudaMemcpyDeviceToHost));

  const bool pass = check_result(actual, expected);

  CUDA_CHECK(cudaFree(output_d));
  CUDA_CHECK(cudaFree(input_d));
  CUDA_CHECK(cudaFreeHost(input_h));
  return pass ? 0 : 1;
}
