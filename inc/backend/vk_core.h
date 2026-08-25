#ifndef VK_CORE_H
#define VK_CORE_H

#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>

static inline const char* vk_result_string(VkResult result) {
    switch (result) {
    case VK_SUCCESS: return "ERROR CODE 0: VK_SUCCESS";
    case VK_NOT_READY: return "ERROR CODE 1: VK_NOT_READY";
    case VK_TIMEOUT: return "ERROR CODE 2: VK_TIMEOUT";
    case VK_EVENT_SET: return "ERROR CODE 3: VK_EVENT_SET";
    case VK_EVENT_RESET: return "ERROR CODE 4: VK_EVENT_RESET";
    case VK_INCOMPLETE: return "ERROR CODE 5: VK_INCOMPLETE";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "ERROR CODE -1: VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "ERROR CODE -2: VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "ERROR CODE -3: VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "ERROR CODE -4: VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "ERROR CODE -5: VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "ERROR CODE -6: VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "ERROR CODE -7: VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "ERROR CODE -8: VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "ERROR CODE -9: VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "ERROR CODE -10: VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "ERROR CODE -11: VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_FRAGMENTED_POOL: return "ERROR CODE -12: VK_ERROR_FRAGMENTED_POOL";
    case VK_ERROR_UNKNOWN: return "ERROR CODE -13: VK_ERROR_UNKNOWN";
    case VK_ERROR_OUT_OF_POOL_MEMORY: return "ERROR CODE -1000069000: VK_ERROR_OUT_OF_POOL_MEMORY";
    case VK_ERROR_INVALID_EXTERNAL_HANDLE: return "ERROR CODE -1000072003: VK_ERROR_INVALID_EXTERNAL_HANDLE";
    case VK_ERROR_FRAGMENTATION: return "ERROR CODE -1000161000: VK_ERROR_FRAGMENTATION";
    case VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS: return "ERROR CODE -1000257000: VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS";
    default: return "VK_RESULT_UNKNOWN";
    }
}

// Prints the Vulkan call, named result, and numeric code. Returns true on VK_SUCCESS.
static inline bool vk_check(VkResult result, const char* call) {
    if (result == VK_SUCCESS) {
        return true;
    }
    fprintf(stderr, "ERROR: %s failed: %s (%d)\n", call, vk_result_string(result), (int)result);
    if (result == VK_ERROR_DEVICE_LOST) {
        fprintf(stderr, "HINT: GPU device was lost (driver crash, hung shader, or watchdog timeout).\n");
    }
    else if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
        fprintf(stderr, "HINT: GPU ran out of device memory.\n");
    }
    else if (result == VK_ERROR_OUT_OF_HOST_MEMORY) {
        fprintf(stderr, "HINT: CPU ran out of host memory.\n");
    }
    return false;
}

// holds connection to the GPU.
typedef struct {
    VkInstance instance;                 // vulkan instance
    VkPhysicalDevice physical_device;    // The physical silicon (e.g., your AMD GPU)
    VkDevice device;                     // The software connection to the GPU
    VkQueue compute_queue;               // The mailbox where you send commands
    uint32_t queue_family_index;         // The ID of the compute mailbox
    VkCommandPool command_pool;          // The memory pool used to write your "to-do lists"

    // Persistent global state
    VkDescriptorSetLayout universal_desc_layout;
    VkPipelineLayout universal_pipe_layout;

    PFN_vkCmdPushDescriptorSetKHR vkCmdPushDescriptorSetKHR; // Function pointer for push descriptors
} VkContext;

// Initializes the Vulkan context
bool vk_init(VkContext* ctx);

// Cleans up resources
void vk_cleanup(VkContext* ctx);

// Reads spv into buffer
char* vk_read_spv(const char* filename, size_t* file_length);

// Creates one universal blueprint for all shaders
bool vk_create_universal_layout(
    VkContext* ctx,
    VkDescriptorSetLayout* out_desc_layout,
    VkPipelineLayout* out_pipe_layout
);

VkPipeline vk_create_compute_pipeline(
    VkContext* ctx,
    const char* spv_path,
    VkPipelineLayout layout
);

#endif 