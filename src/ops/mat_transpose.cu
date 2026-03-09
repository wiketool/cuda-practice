#include "ops/mat_transpose.h"

namespace ops {
__global__ void transpose_f32_naive_kernel(float* input, float* output, int M,
                                           int N) {
  int row = blockDim.y * blockIdx.y + threadIdx.y;
  int col = blockDim.x * blockIdx.x + threadIdx.x;
  if (row < M && col < N) {
    output[col * M + row] = input[row * N + col];
  }
}

void transpose_f32_naive(float* input, float* output, int M, int N) {
  dim3 block_dim{32, 32};
  dim3 grid_dim{(N + block_dim.x - 1) / block_dim.x,
                (M + block_dim.y - 1) / block_dim.y};
  transpose_f32_naive_kernel<<<grid_dim, block_dim>>>(input, output, M, N);
}

template <const uint32_t TILE_DIM>
__global__ void transpose_f32_v1_kernel(float* input, float* output, int M,
                                        int N) {
  __shared__ float s_input[TILE_DIM][TILE_DIM + 1];

  const uint32_t bx = blockDim.x * blockIdx.x;
  const uint32_t by = blockDim.y * blockIdx.y;
  const uint32_t x1 = bx + threadIdx.x;
  const uint32_t y1 = by + threadIdx.y;
  if (y1 < M && x1 < N) {
    s_input[threadIdx.y][threadIdx.x] = input[y1 * N + x1];
  }
  __syncthreads();
  const uint32_t x2 = by + threadIdx.x;
  const uint32_t y2 = bx + threadIdx.y;
  if (y2 < N && x2 < M) {
    output[y2 * M + x2] = s_input[threadIdx.x][threadIdx.y];
  }
}

template <const uint32_t TILE_DIM>
__global__ void transpose_f32_v2_kernel(float* input, float* output, int M,
                                        int N) {
  __shared__ float s_input[TILE_DIM][TILE_DIM];

  const uint32_t bx = blockDim.x * blockIdx.x;
  const uint32_t by = blockDim.y * blockIdx.y;
  const uint32_t x1 = bx + threadIdx.x;
  const uint32_t y1 = by + threadIdx.y;
  if (y1 < M && x1 < N) {
    s_input[threadIdx.y][threadIdx.x ^ threadIdx.y] = input[y1 * N + x1];
  }
  __syncthreads();
  const uint32_t x2 = by + threadIdx.x;
  const uint32_t y2 = bx + threadIdx.y;
  if (y2 < N && x2 < M) {
    output[y2 * M + x2] = s_input[threadIdx.x][threadIdx.y ^ threadIdx.x];
  }
}

template <const uint32_t TILE_DIM>
void transpose_f32_v1(float* input, float* output, int M, int N) {
  dim3 block_dim{TILE_DIM, TILE_DIM};
  dim3 grid_dim{(N + block_dim.x - 1) / block_dim.x,
                (M + block_dim.y - 1) / block_dim.y};
  transpose_f32_v1_kernel<TILE_DIM>
      <<<grid_dim, block_dim>>>(input, output, M, N);
}

template <const uint32_t TILE_DIM>
void transpose_f32_v2(float* input, float* output, int M, int N) {
  dim3 block_dim{TILE_DIM, TILE_DIM};
  dim3 grid_dim{(N + block_dim.x - 1) / block_dim.x,
                (M + block_dim.y - 1) / block_dim.y};
  transpose_f32_v2_kernel<TILE_DIM>
      <<<grid_dim, block_dim>>>(input, output, M, N);
}

template void transpose_f32_v1<32>(float* input, float* output, int M, int N);
template void transpose_f32_v2<32>(float* input, float* output, int M, int N);
}  // namespace ops