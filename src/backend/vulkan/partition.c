#include "../../../inc/backend/vk_partition.h"
#include "../../../inc/backend/vk_ops.h"
#include "../../../inc/kernals/lookup.h"
#include <stdio.h>
#include <string.h>

#define WORKGROUP_SIZE 256

VkDeviceSize vk_query_gpu_memory(VkContext* ctx) {
    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(ctx->physical_device, &mem_props);

    VkDeviceSize largest = 0;
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; i++) {
        if ((mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            mem_props.memoryHeaps[i].size > largest) {
            largest = mem_props.memoryHeaps[i].size;
        }
    }
    return largest;
}

bool vk_partitions_init(VkContext* ctx, PartitionTable* table, uint32_t count, size_t data_bytes) {
    if (count < 1 || count > MAX_PARTITIONS) {
        printf("ERROR: Partition count must be between 1 and %d.\n", MAX_PARTITIONS);
        return false;
    }

    memset(table, 0, sizeof(*table));
    table->count = count;
    table->gpu_memory = vk_query_gpu_memory(ctx);

    if (data_bytes >= table->gpu_memory) {
        printf("ERROR: %zu bytes of data do not fit in GPU memory.\n", data_bytes);
        return false;
    }

    // 1. Reserve the data region shared by all partitions
    if (!vk_allocate_tensor(ctx, &table->data, data_bytes)) {
        return false;
    }

    // 2. Split the remaining memory into partitions, each with its own command buffer and done fence
    table->partition_size = (table->gpu_memory - data_bytes) / count;
    for (uint32_t i = 0; i < count; i++) {
        table->parts[i].kernel_id = -1;
    }

    VkCommandBufferAllocateInfo cmd_info = { 0 };
    cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_info.commandPool = ctx->command_pool;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_info.commandBufferCount = 1;

    VkFenceCreateInfo fence_info = { 0 };
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    for (uint32_t i = 0; i < count; i++) {
        if (!vk_check(vkAllocateCommandBuffers(ctx->device, &cmd_info, &table->parts[i].cmd), "vkAllocateCommandBuffers") ||
            !vk_check(vkCreateFence(ctx->device, &fence_info, NULL, &table->parts[i].fence), "vkCreateFence")) {
            vk_partitions_cleanup(ctx, table);
            return false;
        }
    }

    printf("GPU memory: %.1f MB = data %.1f MB + %u partitions of %.1f MB\n",
        table->gpu_memory / (1024.0 * 1024.0), data_bytes / (1024.0 * 1024.0),
        count, table->partition_size / (1024.0 * 1024.0));
    return true;
}

bool vk_partition_load(VkContext* ctx, PartitionTable* table, uint32_t slot, uint32_t kernel_id) {
    (void)ctx;
    GpuPartition* part = &table->parts[slot];
    const KernelEntry* kernel = kernel_lookup(kernel_id);

    if (!kernel) {
        printf("ERROR: Unknown kernel id %u.\n", kernel_id);
        return false;
    }

    // The shader was compiled once at startup, so loading only assigns it
    part->pipeline = kernel_pipeline(kernel_id);
    if (part->pipeline == VK_NULL_HANDLE) {
        printf("ERROR: %s is not compiled. Call kernel_table_init first.\n", kernel->name);
        return false;
    }

    part->kernel_id = kernel_id;
    part->done = false;
    printf("[partition %u] loaded %s\n", slot, kernel->name);
    return true;
}

void vk_partition_unload(VkContext* ctx, PartitionTable* table, uint32_t slot) {
    (void)ctx;
    GpuPartition* part = &table->parts[slot];
    part->kernel_id = -1;
    part->pipeline = VK_NULL_HANDLE;   // the pipeline itself is owned by the lookup table
    part->done = false;
}

void vk_partitions_cleanup(VkContext* ctx, PartitionTable* table) {
    vkQueueWaitIdle(ctx->compute_queue);   // nothing may still be running when we free things

    for (uint32_t i = 0; i < table->count; i++) {
        GpuPartition* part = &table->parts[i];
        vk_partition_unload(ctx, table, i);
        if (part->fence) {
            vkDestroyFence(ctx->device, part->fence, NULL);
        }
        if (part->cmd) {
            vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &part->cmd);
        }
        part->fence = VK_NULL_HANDLE;
        part->cmd = VK_NULL_HANDLE;
    }
    if (table->data.buffer) {
        vk_free_tensor(ctx, &table->data);
        memset(&table->data, 0, sizeof(table->data));
    }
}

// Records this partition's shader and queues it on the GPU without waiting
static bool submit_partition(VkContext* ctx, PartitionTable* table, GpuPartition* part, uint32_t len) {
    const KernelEntry* kernel = kernel_lookup(part->kernel_id);
    VkCommandBuffer cmd = part->cmd;

    VkCommandBufferBeginInfo begin_info = { 0 };
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (!vk_check(vkBeginCommandBuffer(cmd, &begin_info), "vkBeginCommandBuffer")) {
        return false;
    }

    // 1. Wait for the kernels queued before this one to finish writing the data
    vk_cmd_barrier(cmd);

    // 2. Run the shader on the shared data
    VkTensorBuffer* buffers[] = { &table->data };
    PushParams params = { 0 };
    params.N = len;
    params.eps = kernel->alpha;
    vk_cmd_dispatch(ctx, cmd, part->pipeline, buffers, 1, &params, (len + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE, 1, 1);

    // 3. Make the result visible to the host (needed for the final read back)
    VkMemoryBarrier to_host = { 0 };
    to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    to_host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &to_host, 0, NULL, 0, NULL);

    if (!vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer")) {
        return false;
    }

    // 4. Queue it. The GPU signals part->fence when it finishes.
    VkSubmitInfo submit_info = { 0 };
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd;
    return vk_check(vkQueueSubmit(ctx->compute_queue, 1, &submit_info, part->fence), "vkQueueSubmit");
}

// Blocks until the GPU signals this partition's fence, then sets its done flag
static bool wait_partition(VkContext* ctx, GpuPartition* part) {
    if (!vk_check(vkWaitForFences(ctx->device, 1, &part->fence, VK_TRUE, UINT64_MAX), "vkWaitForFences") ||
        !vk_check(vkResetFences(ctx->device, 1, &part->fence), "vkResetFences")) {
        return false;
    }
    part->done = true;
    return true;
}

bool vk_partitions_run(
    VkContext* ctx, PartitionTable* table,
    const uint32_t* config, uint32_t config_len,
    float* data, uint32_t len
) {
    size_t bytes = (size_t)len * sizeof(float);
    if (config_len == 0 || bytes > table->data.size) return false;

    uint32_t queued = 0;

    // 1. Copy the input into the data region
    memcpy(table->data.mapped_ptr, data, bytes);

    // 2. Load the first kernels of the config into the partitions and queue them all
    for (uint32_t i = 0; i < table->count && i < config_len; i++) {
        if (!vk_partition_load(ctx, table, i, config[i]) ||
            !submit_partition(ctx, table, &table->parts[i], len)) {
            return false;
        }
        queued++;
    }

    // 3. Wait for the oldest kernel. When the GPU signals it done, unload its partition, load the
    //    next kernel of the config into it and queue it. The other partitions keep the GPU busy.
    for (uint32_t i = 0; i < config_len; i++) {
        uint32_t slot = i % table->count;
        GpuPartition* part = &table->parts[slot];

        if (!wait_partition(ctx, part)) {
            return false;
        }
        queued--;

        // Flag is set by the GPU: the data is ready for the next kernel, so this partition can be unloaded
        if (part->done) {
            printf("[partition %u] %s done, unloading (%u still queued on the GPU)\n",
                slot, kernel_lookup(part->kernel_id)->name, queued);
            vk_partition_unload(ctx, table, slot);
        }

        if (i + table->count < config_len) {
            if (!vk_partition_load(ctx, table, slot, config[i + table->count]) ||
                !submit_partition(ctx, table, part, len)) {
                return false;
            }
            queued++;
        }
    }

    // 4. Copy the result back to the CPU
    memcpy(data, table->data.mapped_ptr, bytes);
    return true;
}
