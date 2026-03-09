#pragma once

namespace ops {
using KernelPtr = void (*)(float*, float*, int);

template <const int NUM_THREADS>
void reduce_sum_f32_naive(float* input, float* output, int size);
template <const int NUM_THREADS>
void reduce_sum_f32_v2(float* input, float* output, int size);
template <const int NUM_THREADS>
void reduce_sum_f32_v3(float* input, float* output, int size);
template <const int NUM_THREADS>
void reduce_sum_f32_v4(float* input, float* output, int size);
template <const int NUM_THREADS>
void reduce_sum_f32_v5(float* input, float* output, int size);
}  // namespace ops
