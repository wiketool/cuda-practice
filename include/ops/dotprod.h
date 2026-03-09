#pragma once

namespace ops {

template <const int NUM_THREADS>
void dot_prod_f32(float* a, float* b, float* out, int size);
}  // namespace ops
