#include <cstddef>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <cstdio>

using namespace std;

void vec_add_cpu(float *a, float *b, float *c, size_t size) {
  for (size_t i = 0; i < size; i++) {
    c[i] = a[i] + b[i];
  }
  return;
}

__global__ void vec_add_gpu(float *a, float *b, float *c, size_t size) {
  unsigned int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < size) {
    c[tid] = a[tid] + b[tid];
  }
  return;
}

int main(int argc, char **argv) {
  size_t size = 1e6;
  if (argc > 1) {
    size = atoi(argv[1]);
  }
  float *a, *b, *c;
  a = new float[size];
  b = new float[size];
  c = new float[size];
  clock_t start, end;
  for (size_t i = 0; i < size; i++) {
    a[i] = i * 1.0;
    b[i] = i * 0.1;
    c[i] = 0.0;
  }

  // CPU
  start = clock();
  vec_add_cpu(a, b, c, size);
  end = clock();

  printf("CPU time: %lf\n", (end-start)*1.0/CLOCKS_PER_SEC);


  float *a_dev, *b_dev, *c_dev;
  cudaMalloc(&a_dev, size * sizeof(float));
  cudaMalloc(&b_dev, size * sizeof(float));
  cudaMalloc(&c_dev, size * sizeof(float));
  cudaMemcpy(a_dev, a, size * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(b_dev, b, size * sizeof(float), cudaMemcpyHostToDevice);
  cudaDeviceSynchronize();
  start = clock();
  const unsigned int numThreadsPerBlock = 1024;
  const unsigned int numBlocks =
      (size + numThreadsPerBlock - 1) / numThreadsPerBlock;

  vec_add_gpu<<<numBlocks, numThreadsPerBlock>>>(a_dev, b_dev, c_dev, size);
  cudaMemcpy(c, c_dev, size * sizeof(float), cudaMemcpyDeviceToHost);
  cudaError_t err = cudaDeviceSynchronize();
  end = clock();
  if (err != cudaSuccess){
    // 。。。
  }
  for (unsigned int i=0; i < 20; i++) {
    printf("%f ",c[i]);
  }
  printf("\nGPU time: %lf", (end-start)*1.0/CLOCKS_PER_SEC);
  cudaFree(a_dev);
  cudaFree(b_dev);
  cudaFree(c_dev);

  return 0;
}