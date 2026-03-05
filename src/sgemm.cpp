#include "ops/sgemm.h"

#include <algorithm>
#include <cmath>
#include <iostream>

#include "common/timer.h"
#include "cuda_runtime.h"

void init_matrix(float* matrix, int rows, int cols) {
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      matrix[i * cols + j] = static_cast<float>(j);
    }
  }
}

void check_matrix(float* matrix, int rows, int cols, int K) {
  // FP32 SGEMM accumulates rounding error; use mixed absolute/relative
  // tolerance.
  const double sum_k =
      static_cast<double>(K) * static_cast<double>(K - 1) / 2.0;
  constexpr double abs_tol = 1.0;
  constexpr double rel_tol = 1e-4;
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      const double expected = sum_k * static_cast<double>(j);
      const double actual = static_cast<double>(matrix[i * cols + j]);
      const double abs_err = std::abs(actual - expected);
      const double rel_err = abs_err / std::max(std::abs(expected), 1.0);
      if (abs_err > abs_tol && rel_err > rel_tol) {
        std::cout << "Error at (" << i << ", " << j << "): " << actual
                  << ", expected: " << expected << ", abs_err: " << abs_err
                  << ", rel_err: " << rel_err << std::endl;
        return;
      }
    }
  }
  std::cout << "Check passed." << std::endl;
}

void print_matrix(float* matrix, int rows, int cols) {
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      std::cout << matrix[i * cols + j] << " ";
    }
    std::cout << std::endl;
  }
}

int main() {
  CudaEventTimer timer;
  float *a, *a_d;
  float *b, *b_d;
  float *c, *c_d;
  int M = (2 << 12), N = (2 << 15), K = (2 << 12);

  cudaMallocHost(&a, M * K * sizeof(float));
  cudaMallocHost(&b, K * N * sizeof(float));
  cudaMallocHost(&c, M * N * sizeof(float));

  init_matrix(a, M, K);
  init_matrix(b, K, N);

  cudaMalloc(&a_d, M * K * sizeof(float));
  cudaMalloc(&b_d, K * N * sizeof(float));
  cudaMalloc(&c_d, M * N * sizeof(float));
  cudaMemcpy(a_d, a, M * K * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(b_d, b, K * N * sizeof(float), cudaMemcpyHostToDevice);
  // sgemm_f32_v1
  CUDA_CHECK(cudaDeviceSynchronize());
  timer.start();
  // ops::sgemm_f32_v1(a_d, b_d, c_d, M, N, K);
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("sgemm_f32_v1: %f ms\n", timer.StopMillis());

  // sgemm_f32_smem_tiled
  CUDA_CHECK(cudaDeviceSynchronize());
  timer.start();
  // ops::sgemm_f32_smem_tiled<32, 32, 32>(a_d, b_d, c_d, M, N, K);
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("sgemm_f32_smem_tiled<32, 32, 32>: %f ms\n", timer.StopMillis());

  CUDA_CHECK(cudaDeviceSynchronize());
  timer.start();
  // ops::sgemm_f32_reg_tiled<32, 32, 32, 8>(a_d, b_d, c_d, M, N, K);
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("sgemm_f32_reg_tiled<32, 32, 32, 8>: %f ms\n", timer.StopMillis());

  CUDA_CHECK(cudaDeviceSynchronize());
  timer.start();
  ops::sgemm_f32_reg_tiled_2D<32, 32, 32, 4, 4>(a_d, b_d, c_d, M, N, K);
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("sgemm_f32_reg_tiled_2D<32, 32, 32, 4, 4>: %f ms\n",
         timer.StopMillis());

  init_matrix(c, M, N);
  cudaMemcpy(c_d, c, M * N * sizeof(float), cudaMemcpyHostToDevice);

  CUDA_CHECK(cudaDeviceSynchronize());
  timer.start();
  ops::sgemm_f32_reg_tiled_2D_prefetch<32, 32, 32, 4, 4>(a_d, b_d, c_d, M, N,
                                                         K);
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("sgemm_f32_reg_tiled_2D_prefetch<32, 32, 32, 4, 4>: %f ms\n",
         timer.StopMillis());

  // Only check the newly added operator.
  cudaMemcpy(c, c_d, M * N * sizeof(float), cudaMemcpyDeviceToHost);
  check_matrix(c, M, N, K);
}
