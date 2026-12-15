#ifndef LOOKUP_H
#define LOOKUP_H
#include <stdint.h>
#include <stdbool.h>
#include "../backend/vk_core.h"

// Kernel IDs used in a config array, e.g. { KERNEL_RELU, KERNEL_GELU, KERNEL_SCALE }
enum {
    KERNEL_RELU = 1,
    KERNEL_GELU = 2,
    KERNEL_SILU = 3,
    KERNEL_SCALE = 4,
    KERNEL_COUNT
};

// CPU reference function, used to check the GPU result
typedef void (*CpuKernelFn)(const float* x, float* y, const uint32_t len);

typedef struct {
    uint32_t id;
    const char* name;
    const char* spv_path;   // shader loaded into a GPU partition
    float alpha;            // passed to the shader as PushParams.eps (used by scale)
    CpuKernelFn cpu;
} KernelEntry;

// Returns the entry for an id, or NULL if the id is unknown
const KernelEntry* kernel_lookup(uint32_t id);

// Compiles every shader in the table once. Call after vk_init.
bool kernel_table_init(VkContext* ctx);

// Destroys the compiled shaders. Call before vk_cleanup.
void kernel_table_cleanup(VkContext* ctx);

// Returns the compiled shader for an id, or VK_NULL_HANDLE if the id is unknown or not compiled
VkPipeline kernel_pipeline(uint32_t id);

#endif
