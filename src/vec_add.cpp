#include "ops/vec_add.h"

#include <iostream>

#include "common/timer.h"
#include "cuda_runtime.h"

int main(int argc, char** argv) {
  size_t size = 1e9;
  if (argc > 1) {
    size = atoi(argv[1]);
  }
  float *a, *b, *c;
  cudaMallocHost<float>(&a, size * sizeof(float));
  cudaMallocHost<float>(&b, size * sizeof(float));
  cudaMallocHost<float>(&c, size * sizeof(float));
  for (size_t i = 0; i < size; i++) {
    a[i] = i * 1.0;
    b[i] = i * 0.1;
    c[i] = 0.0;
  }

  float *a_dev, *b_dev, *c_dev;
  cudaMalloc(&a_dev, size * sizeof(float));
  cudaMalloc(&b_dev, size * sizeof(float));
  cudaMalloc(&c_dev, size * sizeof(float));
  cudaMemcpy(a_dev, a, size * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(b_dev, b, size * sizeof(float), cudaMemcpyHostToDevice);
  cudaDeviceSynchronize();
  CudaEventTimer timer;
  timer.start();
  ops::vec_add_f32_v1<128>(a_dev, b_dev, c_dev, size);
  cudaDeviceSynchronize();
  printf("Vec add: %f ms \n", timer.StopMillis());


  timer.start();
  ops::vec_add_f32_v2<128>(a_dev, b_dev, c_dev, size);
  cudaDeviceSynchronize();
  printf("Vec add: %f ms \n", timer.StopMillis());
  cudaMemcpy(c, c_dev, size * sizeof(float), cudaMemcpyDeviceToHost);

  cudaFree(a_dev);
  cudaFree(b_dev);
  cudaFree(c_dev);

  return 0;
}