#include "ops/scan.h"

#include <algorithm>
#include <array>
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

double host_prefix_formula(size_t count) {
  constexpr size_t kPeriod = 100;
  constexpr double kScale = 0.25;
  constexpr double kPeriodSum =
      kScale * (static_cast<double>(kPeriod - 1) * kPeriod / 2.0);

  const size_t full_periods = count / kPeriod;
  const size_t remainder = count % kPeriod;
  const double remainder_sum =
      remainder == 0
          ? 0.0
          : kScale * (static_cast<double>(remainder - 1) * remainder / 2.0);
  return static_cast<double>(full_periods) * kPeriodSum + remainder_sum;
}

bool check_position(float* output_d, size_t index) {
  float actual = 0.0f;
  CUDA_CHECK(cudaMemcpy(&actual, output_d + index, sizeof(float),
                        cudaMemcpyDeviceToHost));

  const double expected = host_prefix_formula(index + 1);
  const double abs_err = std::abs(static_cast<double>(actual) - expected);
  const double rel_err = abs_err / std::max(std::abs(expected), 1.0);
  constexpr double abs_tol = 1.0;
  constexpr double rel_tol = 1e-4;

  if (abs_err > abs_tol && rel_err > rel_tol) {
    std::cout << "Check failed at index " << index << ". actual: " << actual
              << ", expected: " << expected << ", abs_err: " << abs_err
              << ", rel_err: " << rel_err << std::endl;
    return false;
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  size_t size = (1 << 20);
  if (argc > 1) {
    size = static_cast<size_t>(std::strtoull(argv[1], nullptr, 10));
  }
  if (size == 0 ||
      size > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    std::cerr << "size must be in (0, UINT32_MAX], got: " << size << std::endl;
    return 1;
  }

  float* input_h = nullptr;
  float* input_d = nullptr;

  CUDA_CHECK(cudaMallocHost(&input_h, size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&input_d, size * sizeof(float)));

  init_vector(input_h, size);
  CUDA_CHECK(cudaMemcpy(input_d, input_h, size * sizeof(float),
                        cudaMemcpyHostToDevice));

  CudaEventTimer timer;
  CUDA_CHECK(cudaDeviceSynchronize());
  timer.start();
  ops::scan_hillis_inclusive_f32<256>(input_d, static_cast<uint32_t>(size));
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("scan_prefixsum_f32_naive<256>: %f ms\n", timer.StopMillis());

  bool pass = true;
  std::array<size_t, 12> probe = {
      0,
      1,
      2,
      31,
      32,
      255,
      256,
      size / 4,
      size / 3,
      size / 2,
      (size * 3) / 4,
      size - 1,
  };

  size_t last = static_cast<size_t>(-1);
  for (size_t idx : probe) {
    if (idx >= size || idx == last) {
      continue;
    }
    pass = check_position(input_d, idx) && pass;
    last = idx;
  }

  if (pass) {
    std::cout << "Check passed." << std::endl;
  }

  CUDA_CHECK(cudaFree(input_d));
  CUDA_CHECK(cudaFreeHost(input_h));

  return pass ? 0 : 1;
}
