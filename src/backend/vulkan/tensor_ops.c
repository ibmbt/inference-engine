#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include "../../../inc/backend/vk_mem.h"
#include "../../../inc/backend/vk_ops.h"


void vk_cmd_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier memory_barrier = { 0 };
    memory_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memory_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memory_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &memory_barrier,
        0, NULL, 0, NULL
    );
}

#define MAX_BUFFERS 6


void vk_cmd_dispatch(VkContext* ctx, VkCommandBuffer cmd, VkPipeline pipeline,
    VkTensorBuffer** buffers, uint32_t buffer_count, PushParams* params,
    uint32_t group_x, uint32_t group_y, uint32_t group_z) {

    // 1. Prepare buffer bindings
    VkDescriptorBufferInfo buffer_infos[MAX_BUFFERS] = { 0 };
    VkWriteDescriptorSet writes[MAX_BUFFERS];
    for (uint32_t i = 0; i < buffer_count; i++) {
        buffer_infos[i].buffer = buffers[i]->buffer;
        buffer_infos[i].offset = 0;
        buffer_infos[i].range = buffers[i]->size;

        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].pNext = NULL;
        writes[i].dstSet = 0;
        writes[i].dstBinding = i;
        writes[i].dstArrayElement = 0;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buffer_infos[i];
    }

    // 2. Record commands
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

    ctx->vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->universal_pipe_layout, 0, buffer_count, writes);

    vkCmdPushConstants(cmd, ctx->universal_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushParams), params);
    vkCmdDispatch(cmd, group_x, group_y, group_z);
}

void vk_dispatch(VkContext* ctx, VkPipeline pipeline, VkPipelineLayout layout,
    VkTensorBuffer** buffers, uint32_t buffer_count,
    PushParams* params, uint32_t group_x, uint32_t group_y, uint32_t group_z) {

    VkCommandBufferAllocateInfo cmd_info = { 0 };
    cmd_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_info.commandPool = ctx->command_pool;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_info.commandBufferCount = 1;

    VkCommandBuffer cmd;
    if (!vk_check(vkAllocateCommandBuffers(ctx->device, &cmd_info, &cmd), "vkAllocateCommandBuffers")) {
        return;
    }

    VkCommandBufferBeginInfo begin_info = { 0 };
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (!vk_check(vkBeginCommandBuffer(cmd, &begin_info), "vkBeginCommandBuffer")) {
        vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
        return;
    }

    vk_cmd_dispatch(ctx, cmd, pipeline, buffers, buffer_count, params, group_x, group_y, group_z);

    if (!vk_check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer")) {
        vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
        return;
    }

    VkSubmitInfo submit_info = { 0 };
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd;

    if (!vk_check(vkQueueSubmit(ctx->compute_queue, 1, &submit_info, VK_NULL_HANDLE), "vkQueueSubmit")) {
        printf("[ENGINE PANIC] Failed to submit command buffer to GPU queue.\n");
        vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
        exit(EXIT_FAILURE);
    }

    VkResult wait_result = vkQueueWaitIdle(ctx->compute_queue);
    if (!vk_check(wait_result, "vkQueueWaitIdle")) {
        if (wait_result == VK_ERROR_DEVICE_LOST) {
            printf("The OS watchdog likely killed the GPU process because a shader took too long.\n");
        }
        vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
        exit(EXIT_FAILURE);
    }

    vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
}
