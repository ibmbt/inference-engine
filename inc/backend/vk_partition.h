#ifndef VK_PARTITION_H
#define VK_PARTITION_H

#include "vk_core.h"
#include "vk_mem.h"

#define MAX_PARTITIONS 8

// One part of GPU memory holding a loaded shader
typedef struct {
    int kernel_id;              // id from the lookup table, -1 when empty
    VkPipeline pipeline;        // the loaded shader (compiled once by kernel_table_init)
    VkCommandBuffer cmd;        // the work recorded for this partition
    VkFence fence;              // signalled by the GPU when this partition's shader finishes
    bool done;                  // flag: set once the fence is signalled
} GpuPartition;

// GPU memory layout: [ data | partition 0 | partition 1 | ... ]
// Every partition reads and writes the same reserved data region, so nothing is copied between them.
typedef struct {
    VkDeviceSize gpu_memory;        // size of the GPU's main memory heap
    VkTensorBuffer data;            // reserved space for the data all kernels work on
    VkDeviceSize partition_size;    // (gpu_memory - data size) / count
    uint32_t count;
    GpuPartition parts[MAX_PARTITIONS];
} PartitionTable;

// Returns the size of the largest device-local memory heap
VkDeviceSize vk_query_gpu_memory(VkContext* ctx);

// Reserves `data_bytes` for the data, then divides the remaining GPU memory into `count` partitions
bool vk_partitions_init(VkContext* ctx, PartitionTable* table, uint32_t count, size_t data_bytes);

// Loads a shader from the lookup table into a partition (kernel_table_init must have been called)
bool vk_partition_load(VkContext* ctx, PartitionTable* table, uint32_t slot, uint32_t kernel_id);

// Empties a partition
void vk_partition_unload(VkContext* ctx, PartitionTable* table, uint32_t slot);

// Runs the kernels in `config` in order on the shared data. `data` is the input and receives the output.
// All partitions are queued on the GPU at once; when the oldest one finishes, its partition is
// reloaded with the next kernel and queued again, so the GPU always has work.
bool vk_partitions_run(
    VkContext* ctx, PartitionTable* table,
    const uint32_t* config, uint32_t config_len,
    float* data, uint32_t len
);

// Waits for the GPU, empties every partition and frees the data region
void vk_partitions_cleanup(VkContext* ctx, PartitionTable* table);

#endif
