#include "ops/mat_transpose.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

#include "common/cuda_check.h"
#include "common/timer.h"
#include "cuda_runtime.h"

namespace {
void init_matrix(float* data, int m, int n) {
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < n; ++col) {
      data[static_cast<size_t>(row) * n + col] =
          static_cast<float>((row * 131 + col * 17) % 1000) * 0.125f;
    }
  }
}

float expected_value(int out_row, int out_col, int m, int n) {
  (void)m;
  const int in_row = out_col;
  const int in_col = out_row;
  return static_cast<float>((in_row * 131 + in_col * 17) % 1000) * 0.125f;
}

bool check_transpose(const float* output_h, int m, int n) {
  constexpr float kAbsTol = 1e-4f;
  constexpr size_t kMaxReport = 8;
  size_t fail_count = 0;

  for (int out_row = 0; out_row < n; ++out_row) {
    for (int out_col = 0; out_col < m; ++out_col) {
      const size_t out_idx = static_cast<size_t>(out_row) * m + out_col;
      const float actual = output_h[out_idx];
      const float expected = expected_value(out_row, out_col, m, n);
      if (std::abs(actual - expected) > kAbsTol) {
        if (fail_count < kMaxReport) {
          std::cout << "Mismatch at output(" << out_row << ", " << out_col
                    << "), actual: " << actual << ", expected: " << expected
                    << std::endl;
        }
        ++fail_count;
      }
    }
  }

  if (fail_count != 0) {
    std::cout << "Check failed. mismatch count: " << fail_count << std::endl;
    return false;
  }
  std::cout << "Check passed." << std::endl;
  return true;
}

template <typename KernelLaunch>
bool run_and_check(const char* kernel_name, float* input_d, float* output_d,
                   float* output_h, int m, int n, size_t output_bytes,
                   CudaEventTimer& timer, KernelLaunch&& launch) {
  CUDA_CHECK(cudaMemset(output_d, 0, output_bytes));
  CUDA_CHECK(cudaDeviceSynchronize());
  timer.start();
  launch();
  CUDA_CHECK(cudaDeviceSynchronize());
  std::printf("%s: %f ms\n", kernel_name, timer.StopMillis());

  CUDA_CHECK(cudaMemcpy(output_h, output_d, output_bytes, cudaMemcpyDeviceToHost));
  const bool pass = check_transpose(output_h, m, n);
  std::cout << kernel_name << (pass ? " check passed." : " check failed.")
            << std::endl;
  return pass;
}
}  // namespace

int main(int argc, char** argv) {
  int m = 1 << 15;
  int n = 1 << 15;
  if (argc > 1) {
    m = std::atoi(argv[1]);
  }
  if (argc > 2) {
    n = std::atoi(argv[2]);
  }

  if (m <= 0 || n <= 0) {
    std::cerr << "M and N must be positive, got M=" << m << ", N=" << n
              << std::endl;
    return 1;
  }

  const size_t input_count = static_cast<size_t>(m) * n;
  const size_t output_count = static_cast<size_t>(n) * m;
  if (input_count > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      output_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
    std::cerr << "M*N is too large for this checker, got M=" << m << ", N=" << n
              << std::endl;
    return 1;
  }

  float* input_h = nullptr;
  float* output_h = nullptr;
  float* input_d = nullptr;
  float* output_d = nullptr;

  CUDA_CHECK(cudaMallocHost(&input_h, input_count * sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&output_h, output_count * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&input_d, input_count * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&output_d, output_count * sizeof(float)));

  init_matrix(input_h, m, n);
  CUDA_CHECK(cudaMemcpy(input_d, input_h, input_count * sizeof(float),
                        cudaMemcpyHostToDevice));

  const size_t output_bytes = output_count * sizeof(float);
  CudaEventTimer timer;

  bool pass = true;
  pass = run_and_check("transpose_f32_naive", input_d, output_d, output_h, m, n,
                       output_bytes, timer,
                       [&]() { ops::transpose_f32_naive(input_d, output_d, m, n); }) &&
         pass;
  pass = run_and_check("transpose_f32_v1<32>", input_d, output_d, output_h, m, n,
                       output_bytes, timer,
                       [&]() { ops::transpose_f32_v1<32>(input_d, output_d, m, n); }) &&
         pass;
  pass = run_and_check("transpose_f32_v2<32>", input_d, output_d, output_h, m, n,
                       output_bytes, timer,
                       [&]() { ops::transpose_f32_v2<32>(input_d, output_d, m, n); }) &&
         pass;

  CUDA_CHECK(cudaFree(output_d));
  CUDA_CHECK(cudaFree(input_d));
  CUDA_CHECK(cudaFreeHost(output_h));
  CUDA_CHECK(cudaFreeHost(input_h));

  return pass ? 0 : 1;
}
