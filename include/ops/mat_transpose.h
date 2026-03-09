#pragma once

#include <cstdint>

namespace ops {

void transpose_f32_naive(float* input, float* output, int M, int N);
template <const uint32_t TILE_DIM>
void transpose_f32_v1(float* input, float* output, int M, int N);
template <const uint32_t TILE_DIM>
void transpose_f32_v2(float* input, float* output, int M, int N);
}  // namespace ops
