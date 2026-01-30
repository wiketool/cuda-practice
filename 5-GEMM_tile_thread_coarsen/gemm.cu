#include <cstdio>
#include <ctime>
#include <fstream>
#include <iostream>

#define row(idx, dim) x / dim
#define col(idx, dim) idx % dim

using namespace std;

__global__ void gemm_basic_kernel(float* a, float* b, float* out,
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

constexpr unsigned int TILE_WIDTH = 32;

__global__ void gemm_tile_kernel(float* a, float* b, float* out, unsigned int n,
                                 unsigned int k, unsigned int m) {
  __shared__ float a_s[TILE_WIDTH][TILE_WIDTH];
  __shared__ float b_s[TILE_WIDTH][TILE_WIDTH];

  unsigned int row = blockDim.y * blockIdx.y + threadIdx.y;
  unsigned int col = blockDim.x * blockIdx.x + threadIdx.x;

  float sum = 0.0f;
  for (unsigned int tile = 0; tile < (k + TILE_WIDTH - 1) / TILE_WIDTH;
       tile++) {
    unsigned a_col = tile * TILE_WIDTH + threadIdx.x;
    if (row < n && a_col < k) {
      a_s[threadIdx.y][threadIdx.x] = a[row * k + a_col];
    } else {
      a_s[threadIdx.y][threadIdx.x] = 0.0f;
    }
    unsigned b_row = tile * TILE_WIDTH + threadIdx.y;
    if (b_row < k && col < m) {
      b_s[threadIdx.y][threadIdx.x] = b[b_row * m + col];
    } else {
      b_s[threadIdx.y][threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (unsigned i = 0; i < TILE_WIDTH; i++) {
      sum += a_s[threadIdx.y][i] * b_s[i][threadIdx.x];
    }
    __syncthreads();
  }
  if (row < n && col < m) {
    out[row * m + col] = sum;
  }
};

constexpr unsigned int COARSEN_FACTOR = 4;
// 现在仅对Global mem->shared_mem这一段Coarsen优化
/**
 * TODO: 不要为了粗化而扩大 Output Tile 的尺寸（因为那会导致 Shared Mem
 * 不够用）。 保持 Output Tile 尺寸不变（与 Shared Mem
 * 匹配），减少线程数量，让每个线程利用寄存器计算更多数据。 这才是 GEMM
 * 优化的正道。
 */
__global__ void gemm_tile_thread_coarsen(float* a, float* b, float* out,
                                         unsigned int n, unsigned int k,
                                         unsigned int m) {
  __shared__ float a_s[TILE_WIDTH][TILE_WIDTH];
  __shared__ float b_s[TILE_WIDTH][TILE_WIDTH];

  unsigned int row = blockDim.y * blockIdx.y + threadIdx.y;
  unsigned int colStart =
      blockDim.x * blockIdx.x * COARSEN_FACTOR + threadIdx.x;

  float sum[COARSEN_FACTOR];
  for (unsigned int i = 0; i < COARSEN_FACTOR; i++) {
    sum[i] = 0.0f;
  }

  for (unsigned int tile = 0; tile < (k + TILE_WIDTH - 1) / TILE_WIDTH;
       tile++) {
    unsigned a_col = tile * TILE_WIDTH + threadIdx.x;
    if (row < n && a_col < k) {
      a_s[threadIdx.y][threadIdx.x] = a[row * k + a_col];
    } else {
      a_s[threadIdx.y][threadIdx.x] = 0.0f;
    }

    for (unsigned c = 0; c < COARSEN_FACTOR; c++) {
      unsigned col = colStart + c * TILE_WIDTH;
      unsigned b_row = tile * TILE_WIDTH + threadIdx.y;
      if (b_row < k && col < m) {
        b_s[threadIdx.y][threadIdx.x] = b[b_row * m + col];
      } else {
        b_s[threadIdx.y][threadIdx.x] = 0.0f;
      }
      __syncthreads();

      for (unsigned i = 0; i < TILE_WIDTH; i++) {
        sum[c] += a_s[threadIdx.y][i] * b_s[i][threadIdx.x];
      }
      __syncthreads();
    }
  }
  for (unsigned c = 0; c < COARSEN_FACTOR; c++) {
    unsigned col = colStart + c * TILE_WIDTH;
    if (row < n && col < m) {
      out[row * m + col] = sum[c];
    }
  }
};

__global__ void gemm_register_tiling(float* a, float* b, float* out,
                                     unsigned int n, unsigned int k,
                                     unsigned int m) {

};

int main() {
  float gpu_basic_secs, gpu_tile_secs, gpu_tile_thread_coarsen;
  cudaEvent_t start_evt, end_evt;
  cudaError_t cuda_err;
  unsigned int n, k, m;
  ifstream ifs("inputs.txt");
  ifs >> n >> k >> m;
  float *a, *b, *out;
  float *a_d, *b_d, *out_d;
  a = new float[n * k];
  b = new float[k * m];
  out = new float[n * m];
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

  // Tile优化
  cudaMemset(out_d, 0, sizeof(float) * n * m);
  dim3 blocksize(TILE_WIDTH, TILE_WIDTH);
  dim3 numBlocks_tile((m + blocksize.x - 1) / blocksize.x,
                      (n + blocksize.y - 1) / blocksize.y);
  cudaEventRecord(start_evt);
  gemm_tile_kernel<<<numBlocks_tile, blocksize>>>(a_d, b_d, out_d, n, k, m);
  cudaEventRecord(end_evt);
  cudaMemcpy(out, out_d, n * m * sizeof(float), cudaMemcpyDeviceToHost);
  cuda_err = cudaEventSynchronize(end_evt);
  if (cuda_err != cudaSuccess) {
    printf("cudaError: %d\n", cuda_err);
  }
  cudaEventElapsedTime(&gpu_tile_secs, start_evt, end_evt);
  gpu_tile_secs /= 1000;

  // Tile引入Global mem->Shared mem的优化
  cudaMemset(out_d, 0, sizeof(float) * n * m);
  blocksize = dim3(TILE_WIDTH, TILE_WIDTH);
  numBlocks_tile = dim3((m + blocksize.x - 1) / (blocksize.x * COARSEN_FACTOR),
                        (n + blocksize.y - 1) / blocksize.y);
  cudaEventRecord(start_evt);
  gemm_tile_thread_coarsen<<<numBlocks_tile, blocksize>>>(a_d, b_d, out_d, n, k,
                                                          m);
  cudaEventRecord(end_evt);
  cudaMemcpy(out, out_d, n * m * sizeof(float), cudaMemcpyDeviceToHost);
  cuda_err = cudaEventSynchronize(end_evt);
  if (cuda_err != cudaSuccess) {
    printf("cudaError: %d\n", cuda_err);
  }
  cudaEventElapsedTime(&gpu_tile_thread_coarsen, start_evt, end_evt);
  gpu_tile_thread_coarsen /= 1000;

  printf("GPU basic kernels: %f, GPU tile_optimize kernel: %f, speedup: %.3f\n",
         gpu_basic_secs, gpu_tile_secs, gpu_basic_secs / gpu_tile_secs);

  printf(
      "GPU tile_optimize kernel: %f, GPU tile coarsen kernel: %f, speedup: "
      "%.3f\n",
      gpu_tile_secs, gpu_tile_thread_coarsen,
      gpu_tile_secs / gpu_tile_thread_coarsen);

  ofstream ofs("outputs.txt");
  ofs << n << " " << m << std::endl;
  for (unsigned int i = 0; i < n * m; i++) {
    ofs << out[i] << " ";
  }
  return 0;
}