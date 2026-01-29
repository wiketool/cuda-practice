#include <cstdio>
#include <ctime>
#include <fstream>
#include <iostream>

using namespace std;

__global__ void gemm_basic_kernel(float *a, float *b, float *out,
                                  unsigned int n, unsigned int k,
                                  unsigned int m) {
  unsigned int tid = blockDim.x * blockIdx.x + threadIdx.x;
  float acc = 0;
  if (tid < n * m) {
    unsigned int row = tid / m;
    unsigned int col = tid % m;
    for (unsigned int i = 0; i < k; i++) {
      acc += a[k * row + i] * b[i * m + col];
    }
    out[tid] = acc;
  }
};

void gemm_basic_cpu(float *a, float *b, float *out, unsigned int n,
                    unsigned int k, unsigned int m) {
  float acc = 0;
  for (unsigned int i = 0; i < n; i++) {
    for (unsigned int j = 0; j < m; j++) {
      for (unsigned int e = 0; e < k; e++) {
        acc += a[k * i + e] * b[e * m + j];
      }
      out[i * m + j] = acc;
      acc = 0;
    }
  }
}

int main() {
  clock_t start, end;
  float cpu_secs, gpu_basic_secs;
  cudaEvent_t start_evt, end_evt;
  unsigned int n, k, m;
  ifstream ifs("inputs.txt");
  ifs >> n >> k >> m;
  float *a, *b, *out, *out2;
  float *a_d, *b_d, *out_d;
  a = new float[n * k];
  b = new float[k * m];
  out = new float[n * m];
  out2 = new float[n * m];
  for (unsigned int i = 0; i < n * k; i++) {
    ifs >> a[i];
  }
  for (unsigned int i = 0; i < k * m; i++) {
    ifs >> b[i];
  }
  cudaEventCreate(&start_evt);
  cudaEventCreate(&end_evt);
  cudaMalloc(&a_d, sizeof(float) * n * k);
  cudaMalloc(&b_d, sizeof(float) * k * m);
  cudaMalloc(&out_d, sizeof(float) * n * m);
  cudaMemcpy(a_d, a, n * k * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(b_d, b, k * m * sizeof(float), cudaMemcpyHostToDevice);
  unsigned int numThreadPerBlock = 32;
  unsigned int numBlocks = (n * m + numThreadPerBlock - 1) / numThreadPerBlock;

  cudaEventRecord(start_evt);
  gemm_basic_kernel<<<numBlocks, numThreadPerBlock>>>(a_d, b_d, out_d, n, k, m);
  cudaEventRecord(end_evt);
  cudaMemcpy(out, out_d, n * m * sizeof(float), cudaMemcpyDeviceToHost);
  cudaEventSynchronize(end_evt);

  cudaEventElapsedTime(&gpu_basic_secs, start_evt, end_evt);
  gpu_basic_secs /= 1000;

  start = clock();
  gemm_basic_cpu(a, b, out2, n, k, m);
  end = clock();
  cpu_secs = (end - start) * 1.0 / CLOCKS_PER_SEC;
  for (unsigned int i = 0; i < n * m; i++) {
    if ((abs(out2[i] - out[i]) / (abs(out2[i]) + 1e-7) > 1e-5)) {
      printf("Error result in row %u, col %u, cpu: %f,gpu: %f", i / m, i % m,
             out2[i], out[i]);
    }
  }
  printf("CPU time: %f, GPU time: %f, speedup: %fX\n", cpu_secs, gpu_basic_secs,
         cpu_secs / gpu_basic_secs);
  // ofstream ofs("outputs.txt");
  // ofs << n << " " << m << std::endl;
  // for (unsigned int i = 0; i < n * m; i++) {
  //   ofs << out[i] << " ";
  // }
  return 0;
}