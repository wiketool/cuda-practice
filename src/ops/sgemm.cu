#include <cassert>

#include "common/cuda_check.h"
#include "ops/sgemm.h"

namespace ops {

/**
 * shape(a) = [M,K]; shape(b) = [K,N]; shape(c) = [M,N]
 * 访存计算比：一次acc计算需要从global memory读取2个数据，所以是2
 */
__global__ void sgemm_naive_f32_kernel(float* a, float* b, float* c, int M,
                                       int N, int K) {
  uint32_t n = blockDim.x * blockIdx.x + threadIdx.x;
  uint32_t m = blockDim.y * blockIdx.y + threadIdx.y;

  if (n < N && m < M) {
    float acc = 0;
    for (uint32_t k = 0; k < K; k++) {
      acc += a[m * K + k] * b[k * N + n];
    }
    c[m * N + n] = acc;
  }
}

void sgemm_f32_v1(float* a, float* b, float* c, int M, int N, int K) {
  dim3 block_dim{32, 32};
  dim3 grid_dim{(N + block_dim.x - 1) / block_dim.x,
                (M + block_dim.y - 1) / block_dim.y};
  sgemm_naive_f32_kernel<<<grid_dim, block_dim>>>(a, b, c, M, N, K);
  CUDA_CHECK(cudaGetLastError());
}

template <const int TILE_M, const int TILE_N, const int TILE_K>
__global__ void sgemm_f32_smem_tiled_kernel(float* a, float* b, float* c, int M,
                                            int N, int K) {
  __shared__ float s_a[TILE_M][TILE_K];
  __shared__ float s_b[TILE_K][TILE_N];

  //   loop TILE_K over K
  const uint32_t block_tid = blockDim.x * threadIdx.y + threadIdx.x;
  const uint32_t block_threads = blockDim.x * blockDim.y;
  float acc = 0.0f;

  for (uint32_t k = 0; k < (K + TILE_K - 1) / TILE_K; k++) {
    uint32_t k0 = k * TILE_K;
    // 搬运a矩阵的[M,K]到s_a
    for (uint32_t idx = block_tid; idx < TILE_M * TILE_K;
         idx += block_threads) {
      uint32_t block_m = idx / TILE_K;
      uint32_t block_k = idx % TILE_K;
      uint32_t a_m = blockDim.y * blockIdx.y + block_m;
      uint32_t a_k = k0 + block_k;
      s_a[block_m][block_k] = (a_m < M && a_k < K) ? a[a_m * K + a_k] : 0.0f;
    }
    for (uint32_t idx = block_tid; idx < TILE_N * TILE_K;
         idx += block_threads) {
      uint32_t block_k = idx / TILE_N;
      uint32_t block_n = idx % TILE_N;
      uint32_t b_k = k0 + block_k;
      uint32_t b_n = blockDim.x * blockIdx.x + block_n;
      s_b[block_k][block_n] = (b_k < K && b_n < N) ? b[b_k * N + b_n] : 0.0f;
    }
    __syncthreads();
    for (uint32_t kk = 0; kk < TILE_K; kk++) {
      acc += s_a[threadIdx.y][kk] * s_b[kk][threadIdx.x];
    }
    __syncthreads();
  }
  uint32_t c_m = blockDim.y * blockIdx.y + threadIdx.y;
  uint32_t c_n = blockDim.x * blockIdx.x + threadIdx.x;
  if (c_m < M && c_n < N) {
    c[c_m * N + c_n] = acc;
  }
}

template <const int TILE_M, const int TILE_N, const int TILE_K>
void sgemm_f32_smem_tiled(float* a, float* b, float* c, int M, int N, int K) {
  dim3 block_dim{TILE_N, TILE_M};
  dim3 grid_dim{(N + block_dim.x - 1) / block_dim.x,
                (M + block_dim.y - 1) / block_dim.y};
  sgemm_f32_smem_tiled_kernel<TILE_M, TILE_N, TILE_K>
      <<<grid_dim, block_dim>>>(a, b, c, M, N, K);
  CUDA_CHECK(cudaGetLastError());
};

// 沿着TM进行线程粗化，这样对于同一个warp内，线程在写入c时对global
// memory是地址连续的，可以被合并访问
// Tips: 当TileN < 32时，存在潜在的bank conflict
template <const int TILE_M, const int TILE_N, const int TILE_K, const int TM>
__global__ void sgemm_f32_reg_tiled_kernel(float* a, float* b, float* c, int M,
                                           int N, int K) {
  // 规避潜在的bank conflict
  __shared__ float s_a[TILE_M][TILE_K + 1];
  __shared__ float s_b[TILE_K][TILE_N];

  // tid inside block
  const uint32_t tid = blockDim.x * threadIdx.y + threadIdx.x;
  // threads inside block
  const uint32_t threads = blockDim.x * blockDim.y;
  // 一个block负责m,n方向上的多少个元素
  const uint32_t m_eles = TILE_M;
  const uint32_t n_eles = TILE_N;
  // TM register
  float reg_acc[TM] = {0.};

  //   loop TILE_K over K
  for (uint32_t k = 0; k < (K + TILE_K - 1) / TILE_K; k++) {
    uint32_t k0 = k * TILE_K;
    // 搬运a矩阵的[M,K]到s_a
    for (uint32_t idx = tid; idx < TILE_M * TILE_K; idx += threads) {
      // 当前线程负责block内m,k方向的索引
      uint32_t tile_index_m = idx / TILE_K;
      uint32_t tile_index_k = idx % TILE_K;
      // 对于a矩阵而言，其索引映射
      uint32_t a_m = blockIdx.y * m_eles + tile_index_m;
      uint32_t a_k = k0 + tile_index_k;
      s_a[tile_index_m][tile_index_k] =
          (a_m < M && a_k < K) ? a[a_m * K + a_k] : 0.0f;
    }
    for (uint32_t idx = tid; idx < TILE_N * TILE_K; idx += threads) {
      uint32_t tile_index_k = idx / TILE_N;
      uint32_t tile_index_n = idx % TILE_N;
      uint32_t b_k = k0 + tile_index_k;
      uint32_t b_n = blockIdx.x * n_eles + tile_index_n;
      s_b[tile_index_k][tile_index_n] =
          (b_k < K && b_n < N) ? b[b_k * N + b_n] : 0.0f;
    }
    __syncthreads();
    for (uint32_t kk = 0; kk < TILE_K; kk++) {
      float reg_s_b = s_b[kk][threadIdx.x];
#pragma unroll
      for (uint32_t tm = 0; tm < TM; tm++) {
        uint32_t row = tm + threadIdx.y * TM;
        if (row < m_eles) {
          reg_acc[tm] += s_a[row][kk] * reg_s_b;
        }
      }
    }
    __syncthreads();
  }
  uint32_t block_row = m_eles * blockIdx.y;
  uint32_t block_col = n_eles * blockIdx.x;
#pragma unroll
  for (uint32_t tm = 0; tm < TM; tm++) {
    uint32_t row = block_row + threadIdx.y * TM + tm;
    uint32_t col = block_col + threadIdx.x;
    if (row < M && col < N) {
      c[row * N + col] = reg_acc[tm];
    }
  }
}

template <const int TILE_M, const int TILE_N, const int TILE_K, const int TM>
void sgemm_f32_reg_tiled(float* a, float* b, float* c, int M, int N, int K) {
  dim3 block_dim{TILE_N, (TILE_M + TM - 1) / TM};
  dim3 grid_dim{static_cast<uint>((N + TILE_N - 1) / TILE_N),
                static_cast<uint>((M + TILE_M - 1) / TILE_M)};
  sgemm_f32_reg_tiled_kernel<TILE_M, TILE_N, TILE_K, TM>
      <<<grid_dim, block_dim>>>(a, b, c, M, N, K);
  CUDA_CHECK(cudaGetLastError());
};

// 1.
// 如果想用向量化加载优化这个Kernel，对a需要保证K和TILE_K是4的倍数，对b需要保证N和TILE_N是4的倍数
// 2.
// 在TILE_K循环时，直接判断当前block顶到头会不会超出[M,K]或者[K,N]，如果超出了，则failback到标量加载
//    如果没有超出则使用float4从global memory读
// 3. shared_memory到register也可以用向量化加载优化；对于a，需要在global
// memory到share memory的时候先转置；对于b，直接向量化加载就行
// 4. 双缓冲即数据预取，对于global
// memory->shared可以使用双缓冲，对于shared->register也可以使用双缓冲
template <const int TILE_M, const int TILE_N, const int TILE_K, const int TM,
          const int TN>
__global__ void sgemm_f32_reg_tiled_2D_kernel(float* a, float* b, float* c,
                                              int M, int N, int K) {
  __shared__ float s_a[TILE_M][TILE_K];
  __shared__ float s_b[TILE_K][TILE_N];

  // tid inside block
  const uint32_t tid = blockDim.x * threadIdx.y + threadIdx.x;
  // threads inside block
  const uint32_t threads = blockDim.x * blockDim.y;
  // 一个block负责m,n方向上的多少个元素
  const uint32_t m_eles = TILE_M;
  const uint32_t n_eles = TILE_N;
  // TM register
  float reg_acc[TM][TN] = {0.};
  float reg_s_a[TM];
  float reg_s_b[TN];
  //   loop TILE_K over K
  for (uint32_t k = 0; k < (K + TILE_K - 1) / TILE_K; k++) {
    uint32_t k0 = k * TILE_K;
    // 搬运a矩阵的[M,K]到s_a
    for (uint32_t idx = tid; idx < TILE_M * TILE_K; idx += threads) {
      // 当前线程负责block内m,k方向的索引
      uint32_t tile_index_m = idx / TILE_K;
      uint32_t tile_index_k = idx % TILE_K;
      // 对于a矩阵而言，其索引映射
      uint32_t a_m = blockIdx.y * m_eles + tile_index_m;
      uint32_t a_k = k0 + tile_index_k;
      s_a[tile_index_m][tile_index_k] =
          (a_m < M && a_k < K) ? a[a_m * K + a_k] : 0.0f;
    }
    for (uint32_t idx = tid; idx < TILE_N * TILE_K; idx += threads) {
      uint32_t tile_index_k = idx / TILE_N;
      uint32_t tile_index_n = idx % TILE_N;
      uint32_t b_k = k0 + tile_index_k;
      uint32_t b_n = blockIdx.x * n_eles + tile_index_n;
      s_b[tile_index_k][tile_index_n] =
          (b_k < K && b_n < N) ? b[b_k * N + b_n] : 0.0f;
    }
    __syncthreads();
    for (uint32_t kk = 0; kk < TILE_K; kk++) {
      for (uint32_t tm = 0; tm < TM; tm++) {
        uint32_t row = threadIdx.y * TM + tm;
        if (row < TILE_M) {
          reg_s_a[tm] = s_a[row][kk];
        } else {
          reg_s_a[tm] = 0.0f;
        }
      }
      for (uint32_t tn = 0; tn < TN; tn++) {
        uint32_t col = threadIdx.x * TN + tn;
        if (col < TILE_N) {
          reg_s_b[tn] = s_b[kk][col];
        } else {
          reg_s_b[tn] = 0.0f;
        }
      }
      for (uint32_t tm = 0; tm < TM; tm++) {
        for (uint32_t tn = 0; tn < TN; tn++) {
          reg_acc[tm][tn] += reg_s_a[tm] * reg_s_b[tn];
        }
      }
    }
    __syncthreads();
  }
  // write to c
  uint32_t block_row = m_eles * blockIdx.y + threadIdx.y * TM;
  uint32_t block_col = n_eles * blockIdx.x + threadIdx.x * TN;
  for (uint32_t tm = 0; tm < TM; tm++) {
    uint32_t row = block_row + tm;
    for (uint32_t tn = 0; tn < TN; tn++) {
      uint32_t col = block_col + tn;
      if (row < M && col < N) {
        c[row * N + col] = reg_acc[tm][tn];
      }
    }
  }
}

template <const int TILE_M, const int TILE_N, const int TILE_K, const int TM,
          const int TN>
void sgemm_f32_reg_tiled_2D(float* a, float* b, float* c, int M, int N, int K) {
  dim3 block_dim{(TILE_N + TN - 1) / TN, (TILE_M + TM - 1) / TM};
  dim3 grid_dim{static_cast<uint>((N + TILE_N - 1) / TILE_N),
                static_cast<uint>((M + TILE_M - 1) / TILE_M)};
  sgemm_f32_reg_tiled_2D_kernel<TILE_M, TILE_N, TILE_K, TM, TN>
      <<<grid_dim, block_dim>>>(a, b, c, M, N, K);
  CUDA_CHECK(cudaGetLastError());
}

#define FETCH_FLOAT4(addr) (reinterpret_cast<float4*>(addr)[0])

// 1.
// 如果想用向量化加载优化这个Kernel，对a需要保证K和TILE_K是4的倍数，对b需要保证N和TILE_N是4的倍数
// 2.
// 在TILE_K循环时，直接判断当前block顶到头会不会超出[M,K]或者[K,N]，如果超出了，则failback到标量加载
//    如果没有超出则使用float4从global memory读
// 3. shared_memory到register也可以用向量化加载优化；对于a，需要在global
// memory到share memory的时候先转置；对于b，直接向量化加载就行
// 4. 双缓冲即数据预取，对于global
// memory->shared可以使用双缓冲，对于shared->register也可以使用双缓冲
template <const int TILE_M, const int TILE_N, const int TILE_K, const int TM,
          const int TN>
__global__ void sgemm_f32_reg_tiled_2D_prefetch_kernel(float* a, float* b,
                                                       float* c, int M, int N,
                                                       int K) {
  __shared__ float s_a[2][TILE_M][TILE_K];
  __shared__ float s_b[2][TILE_K][TILE_N];
  float reg_acc[TM][TN] = {0.};
  float reg_a[2][TM];
  float reg_b[2][TN];
  uint32_t write_shared_idx = 0;

  uint32_t tid = blockDim.x * threadIdx.y + threadIdx.x;
  uint32_t a_tile_row_offset = blockIdx.y * TILE_M;
  uint32_t b_tile_col_offset = blockIdx.x * TILE_N;
  for (uint32_t k = 0; k < K; k += TILE_K) {
    for (uint32_t t0 = tid * 4; t0 < TILE_M * TILE_K;
         t0 += blockDim.x * blockDim.y * 4) {
      uint32_t a_tile_row = t0 / TILE_K;
      uint32_t a_tile_col = t0 % TILE_K;
      FETCH_FLOAT4(&s_a[write_shared_idx][a_tile_row][a_tile_col]) =
          FETCH_FLOAT4(
              &a[(a_tile_row_offset + a_tile_row) * K + a_tile_col + k]);
    }
    for (uint32_t t0 = tid * 4; t0 < TILE_K * TILE_N;
         t0 += blockDim.x * blockDim.y * 4) {
      uint32_t b_tile_row = t0 / TILE_N;
      uint32_t b_tile_col = t0 % TILE_N;
      FETCH_FLOAT4(&s_b[write_shared_idx][b_tile_row][b_tile_col]) =
          FETCH_FLOAT4(
              &b[(k + b_tile_row) * N + b_tile_col_offset + b_tile_col]);
    }
    __syncthreads();
    uint32_t read_shared_idx = write_shared_idx;
    write_shared_idx ^= 1;
    for (uint32_t kk = 0; kk < TILE_K; kk++) {
      for (uint32_t tm = 0; tm < TM; tm++) {
        reg_a[kk & 1][tm] = s_a[read_shared_idx][threadIdx.y * TM + tm][kk];
      }
      for (uint32_t tn = 0; tn < TN; tn += 4) {
        FETCH_FLOAT4(&reg_b[kk & 1][tn]) =
            FETCH_FLOAT4(&s_b[read_shared_idx][kk][threadIdx.x * TN + tn]);
      }
      for (uint32_t tm = 0; tm < TM; tm++) {
        for (uint32_t tn = 0; tn < TN; tn++) {
          reg_acc[tm][tn] += reg_a[kk & 1][tm] * reg_b[kk & 1][tn];
        }
      }
    }
    // 注意这里不需要sync，让线程继续跑到下一个去预读取
  }

  uint32_t row = blockIdx.y * TILE_M + threadIdx.y * TM;
  uint32_t col = blockIdx.x * TILE_N + threadIdx.x * TN;
  for (uint32_t tm = 0; tm < TM; tm++) {
    for (uint32_t tn = 0; tn < TN; tn++) {
      c[(row + tm) * N + col + tn] = reg_acc[tm][tn];
    }
  }
}

template <const int TILE_M, const int TILE_N, const int TILE_K, const int TM,
          const int TN>
void sgemm_f32_reg_tiled_2D_prefetch(float* a, float* b, float* c, int M, int N,
                                     int K) {
  static_assert(TILE_K % 4 == 0, "Float4 require");
  assert(K % 4 == 0);
  static_assert(TILE_N % 4 == 0, "Float4 require");
  assert(N % 4 == 0);
  assert(TILE_M % TM == 0);
  assert(TILE_N % TN == 0);
  assert(M % TILE_M == 0);
  assert(N % TILE_N == 0);
  assert(K % TILE_K == 0);

  dim3 block_dim{TILE_N / TN, TILE_M / TM};
  dim3 grid_dim{static_cast<uint>(N / TILE_N), static_cast<uint>(M / TILE_M)};
  sgemm_f32_reg_tiled_2D_prefetch_kernel<TILE_M, TILE_N, TILE_K, TM, TN>
      <<<grid_dim, block_dim>>>(a, b, c, M, N, K);
  CUDA_CHECK(cudaGetLastError());
}

template void sgemm_f32_smem_tiled<32, 32, 32>(float* a, float* b, float* c,
                                               int M, int N, int K);
template void sgemm_f32_reg_tiled<32, 32, 32, 8>(float* a, float* b, float* c,
                                                 int M, int N, int K);
template void sgemm_f32_reg_tiled_2D<32, 32, 32, 4, 4>(float* a, float* b,
                                                       float* c, int M, int N,
                                                       int K);
template void sgemm_f32_reg_tiled_2D_prefetch<32, 32, 32, 4, 4>(float* a,
                                                                float* b,
                                                                float* c, int M,
                                                                int N, int K);
}  // namespace ops
