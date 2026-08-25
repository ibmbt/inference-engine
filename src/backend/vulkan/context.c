#include "../../../inc/backend/vk_core.h"
#include <stdio.h>
#include <stdlib.h>

bool vk_init(VkContext* ctx) {
    // 1. Create Vulkan Instance
    VkApplicationInfo app_info = { 0 };
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "Transformer Inference Engine";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName = "NoEngine";
    app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion = VK_API_VERSION_1_3;

    // const char* validation_layers[] = { "VK_LAYER_KHRONOS_validation" };
    const char* validation_layers[] = {};

    VkInstanceCreateInfo create_info = { 0 };
    create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create_info.pApplicationInfo = &app_info;
    // create_info.enabledLayerCount = 1;
    // create_info.ppEnabledLayerNames = validation_layers;
    create_info.enabledLayerCount = 0;
    create_info.ppEnabledLayerNames = NULL;


    if (!vk_check(vkCreateInstance(&create_info, NULL, &ctx->instance), "vkCreateInstance")) {
        return false;
    }

    // 2. choose physical device (GPU) that supports compute operations
    uint32_t device_count = 0;
    if (!vk_check(vkEnumeratePhysicalDevices(ctx->instance, &device_count, NULL), "vkEnumeratePhysicalDevices")) {
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }
    if (device_count == 0) {
        printf("ERROR: No GPUs found with Vulkan support!\n");
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }

    VkPhysicalDevice* devices = malloc(sizeof(VkPhysicalDevice) * device_count);
    if (!devices) {
        printf("ERROR: Failed to allocate physical device list.\n");
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }
    if (!vk_check(vkEnumeratePhysicalDevices(ctx->instance, &device_count, devices), "vkEnumeratePhysicalDevices")) {
        free(devices);
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }

    ctx->physical_device = VK_NULL_HANDLE;
    ctx->queue_family_index = UINT32_MAX;

    int best_score = -1; // Track the highest score across all devices

    for (uint32_t i = 0; i < device_count; i++) {
        uint32_t queue_family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_family_count, NULL);

        VkQueueFamilyProperties* queue_families = malloc(sizeof(VkQueueFamilyProperties) * queue_family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &queue_family_count, queue_families);

        uint32_t current_queue_index = UINT32_MAX;
        uint32_t fallback_index = UINT32_MAX;

        // 1. Find a valid compute queue for this specific device
        for (uint32_t j = 0; j < queue_family_count; j++) {
            VkQueueFlags flags = queue_families[j].queueFlags;
            if (queue_families[j].queueCount == 0) continue;

            if ((flags & VK_QUEUE_COMPUTE_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT)) {
                current_queue_index = j; // Dedicated compute
                break;
            }
            if ((flags & VK_QUEUE_COMPUTE_BIT) && fallback_index == UINT32_MAX) {
                fallback_index = j; // Combo fallback
            }
        }

        if (current_queue_index == UINT32_MAX && fallback_index != UINT32_MAX) {
            current_queue_index = fallback_index;
        }

        // 2. If it can run compute, score it based on hardware architecture
        if (current_queue_index != UINT32_MAX) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(devices[i], &props);

            int score = 0;

            // Prioritize dedicated PCIe hardware first
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 3000;
            // Prioritize integrated silicon (like the Mali-G31) second
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 2000;
            // CPU fallbacks get the lowest passing score
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 1000;

            // Only lock it in if it beats the previous best device
            if (score > best_score) {
                best_score = score;
                ctx->physical_device = devices[i];
                ctx->queue_family_index = current_queue_index;
            }
        }

        free(queue_families);
        // Notice the 'break' is gone. We must check every device in the array.
    }
    free(devices);


    if (ctx->physical_device == VK_NULL_HANDLE) {
        printf("ERROR: Failed to find a GPU that supports compute operations.\n");
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }

    VkPhysicalDeviceProperties device_props;
    vkGetPhysicalDeviceProperties(ctx->physical_device, &device_props);
    printf("Selected GPU Device: %s\n", device_props.deviceName);
    // 4. Creating logical device with Push Descriptor extension
    float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo queue_create_info = { 0 };
    queue_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_create_info.queueFamilyIndex = ctx->queue_family_index;
    queue_create_info.queueCount = 1;
    queue_create_info.pQueuePriorities = &queue_priority;

    VkPhysicalDeviceMaintenance4Features maint4_features = { 0 };
    maint4_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
    maint4_features.maintenance4 = VK_TRUE;

    const char* device_extensions[] = { VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME };

    VkDeviceCreateInfo device_create_info = { 0 };
    device_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_create_info.pNext = &maint4_features;
    device_create_info.queueCreateInfoCount = 1;
    device_create_info.pQueueCreateInfos = &queue_create_info;
    device_create_info.enabledExtensionCount = 1;
    device_create_info.ppEnabledExtensionNames = device_extensions;

    if (!vk_check(vkCreateDevice(ctx->physical_device, &device_create_info, NULL, &ctx->device), "vkCreateDevice")) {
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }

    // Load Push Descriptor function pointer directly from driver
    ctx->vkCmdPushDescriptorSetKHR = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(ctx->device, "vkCmdPushDescriptorSetKHR");
    if (!ctx->vkCmdPushDescriptorSetKHR) {
        printf("ERROR: GPU does not support VK_KHR_push_descriptor.\n");
        vkDestroyDevice(ctx->device, NULL);
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }

    // 5. get compute queue
    vkGetDeviceQueue(ctx->device, ctx->queue_family_index, 0, &ctx->compute_queue);

    // 6. create command pool
    VkCommandPoolCreateInfo pool_info = { 0 };
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = ctx->queue_family_index;

    if (!vk_check(vkCreateCommandPool(ctx->device, &pool_info, NULL, &ctx->command_pool), "vkCreateCommandPool")) {
        vkDestroyDevice(ctx->device, NULL);
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }

    // 7. Create the universal layouts once
    if (!vk_create_universal_layout(ctx, &ctx->universal_desc_layout, &ctx->universal_pipe_layout)) {
        vkDestroyCommandPool(ctx->device, ctx->command_pool, NULL);
        vkDestroyDevice(ctx->device, NULL);
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }

    printf("Vulkan Context Initialized successfully!\n");
    return true;
}

void vk_cleanup(VkContext* ctx) {
    if (!ctx) return;

    if (ctx->universal_pipe_layout) {
        vkDestroyPipelineLayout(ctx->device, ctx->universal_pipe_layout, NULL);
    }
    if (ctx->universal_desc_layout) {
        vkDestroyDescriptorSetLayout(ctx->device, ctx->universal_desc_layout, NULL);
    }
    if (ctx->command_pool) {
        vkDestroyCommandPool(ctx->device, ctx->command_pool, NULL);
    }
    if (ctx->device) {
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) {
        vkDestroyInstance(ctx->instance, NULL);
    }
    printf("Vulkan Context gracefully destroyed.\n");
}