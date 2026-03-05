#pragma once

namespace ops {
void sgemm_f32_v1(float* a, float* b, float* c, int M, int N, int K);

template <const int TILE_M, const int TILE_N, const int TILE_K>
void sgemm_f32_smem_tiled(float* a, float* b, float* c, int M, int N, int K);

template <const int TILE_M, const int TILE_N, const int TILE_K, const int TM>
void sgemm_f32_reg_tiled(float* a, float* b, float* c, int M, int N, int K);

template <const int TILE_M, const int TILE_N, const int TILE_K, const int TM,
          const int TN>
void sgemm_f32_reg_tiled_2D(float* a, float* b, float* c, int M, int N, int K);

template <const int TILE_M, const int TILE_N, const int TILE_K, const int TM,
          const int TN>
void sgemm_f32_reg_tiled_2D_prefetch(float* a, float* b, float* c, int M, int N,
                                     int K);
}  // namespace ops