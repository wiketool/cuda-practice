#pragma once

#include <cstddef>

namespace ops {
template <const int BLOCKDIM>
void vec_add_f32_v1(float* d_a, float* d_b, float* d_c, std::size_t n);

template <const int BLOCKDIM>
void vec_add_f32_v2(float* d_a, float* d_b, float* d_c, std::size_t n);
}  // namespace ops
