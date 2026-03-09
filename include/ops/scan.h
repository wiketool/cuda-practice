#pragma once
#include <cstdint>
namespace ops {

template <const uint32_t NUM_THREADS>
void scan_hillis_inclusive_f32(float* input, uint32_t size);
}  // namespace ops
