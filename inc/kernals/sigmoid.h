#ifndef __SIGMOID_H__
#define __SIGMOID_H__
#include<stdint.h>
void kernel_sigmoid_cpu_f32_forward(const float* __restrict x, float* __restrict y, const uint32_t len);
#endif