// SPDX-License-Identifier: MIT
#include "vk_harness.hpp"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace {
void checked(VkResult r, const char *m) {
    if (r != VK_SUCCESS)
        throw std::runtime_error(std::string(m) + " VkResult=" + std::to_string(r));
}
VKAPI_ATTR VkBool32 VKAPI_CALL debug(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                     VkDebugUtilsMessageTypeFlagsEXT,
                                     const VkDebugUtilsMessengerCallbackDataEXT *data, void *user) {
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        ++static_cast<VkHarness *>(user)->validationErrors;
        std::cerr << "Vulkan validation: " << data->pMessage << '\n';
    }
    return VK_FALSE;
}
std::string lower(std::string s) {
    for (char &c : s)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
} // namespace
VkHarness::~VkHarness() {
    if (device)
        vkDeviceWaitIdle(device);
    ctx.reset();
    if (device) {
        if (fence)
            vkDestroyFence(device, fence, nullptr);
        if (pool)
            vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyDevice(device, nullptr);
    }
    if (messenger && vkDestroyDebugUtilsMessengerEXT)
        vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
    if (instance)
        vkDestroyInstance(instance, nullptr);
}
bool VkHarness::init(std::string &reason) {
    if (volkInitialize() != VK_SUCCESS) {
        reason = "No Vulkan loader";
        return false;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "CyNAC validation";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    const char *layer = "VK_LAYER_KHRONOS_validation";
    const char *extension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    bool validation = std::getenv("CYNAC_VK_VALIDATION") != nullptr;
    if (validation) {
        uint32_t count = 0;
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> layers(count);
        vkEnumerateInstanceLayerProperties(&count, layers.data());
        bool found = false;
        for (auto &x : layers)
            found |= std::strcmp(x.layerName, layer) == 0;
        if (!found)
            throw std::runtime_error("Requested Vulkan validation layer unavailable");
        ici.enabledLayerCount = 1;
        ici.ppEnabledLayerNames = &layer;
        ici.enabledExtensionCount = 1;
        ici.ppEnabledExtensionNames = &extension;
    }
    auto result = vkCreateInstance(&ici, nullptr, &instance);
    if (result == VK_ERROR_INCOMPATIBLE_DRIVER) {
        reason = "No Vulkan 1.3 driver";
        return false;
    }
    checked(result, "Create instance");
    volkLoadInstance(instance);
    if (validation) {
        VkDebugUtilsMessengerCreateInfoEXT ci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        ci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        ci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        ci.pfnUserCallback = debug;
        ci.pUserData = this;
        checked(vkCreateDebugUtilsMessengerEXT(instance, &ci, nullptr, &messenger), "Debug messenger");
    }
    uint32_t count = 0;
    checked(vkEnumeratePhysicalDevices(instance, &count, nullptr), "Enumerate devices");
    std::vector<VkPhysicalDevice> devices(count);
    checked(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "Enumerate devices");
    const char *filter = std::getenv("CYNAC_VK_DEVICE");
    for (auto pd : devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3 ||
            (filter && lower(props.deviceName).find(lower(filter)) == std::string::npos))
            continue;
        uint32_t n = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, families.data());
        for (uint32_t f = 0; f < n; ++f)
            if (families[f].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                physical = pd;
                family = f;
                timestampBits = families[f].timestampValidBits;
                break;
            }
        if (physical)
            break;
    }
    if (!physical) {
        reason = "No matching Vulkan 1.3 compute device";
        return false;
    }
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> exts(extCount);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &extCount, exts.data());
    auto has = [&](const char *s) {
        return std::any_of(exts.begin(), exts.end(),
                           [&](const auto &x) { return std::strcmp(x.extensionName, s) == 0; });
    };
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceCooperativeVectorFeaturesNV cv{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.pNext = &f12;
    f12.pNext = &f13;
    void **tail = &f13.pNext;
    std::vector<const char *> enabled;
    if (has(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) {
        *tail = &af;
        tail = &af.pNext;
        enabled.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    }
    if (has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
        *tail = &cm;
        tail = &cm.pNext;
        enabled.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
    if (has(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME)) {
        *tail = &cv;
        tail = &cv.pNext;
        enabled.push_back(VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME);
    }
    vkGetPhysicalDeviceFeatures2(physical, &features);
    if (!f13.synchronization2) {
        reason = "Device lacks synchronization2";
        return false;
    }
    float priority = 1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &features;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(enabled.size());
    dci.ppEnabledExtensionNames = enabled.data();
    checked(vkCreateDevice(physical, &dci, nullptr, &device), "Create device");
    volkLoadDevice(device);
    vkGetDeviceQueue(device, family, 0, &queue);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    checked(vkCreateCommandPool(device, &pci, nullptr, &pool), "Create command pool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    checked(vkAllocateCommandBuffers(device, &cai, &command), "Allocate command");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    checked(vkCreateFence(device, &fci, nullptr, &fence), "Create fence");
    auto c = cynnl::vk::VkContext::create({instance, physical, device, family, vkGetInstanceProcAddr});
    if (!c)
        throw std::runtime_error(c.status().message);
    ctx = std::make_unique<cynnl::vk::VkContext>(std::move(c.value()));
    std::cout << "GPU: " << ctx->capabilities().deviceName << '\n';
    return true;
}
void VkHarness::run(const std::function<void(VkCommandBuffer)> &fn) {
    checked(vkResetCommandBuffer(command, 0), "Reset command");
    checked(vkResetFences(device, 1, &fence), "Reset fence");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checked(vkBeginCommandBuffer(command, &begin), "Begin command");
    fn(command);
    checked(vkEndCommandBuffer(command), "End command");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    checked(vkQueueSubmit(queue, 1, &submit, fence), "Submit command");
    checked(vkWaitForFences(device, 1, &fence, VK_TRUE, 30'000'000'000ull), "GPU timeout");
}
cynnl::vk::GpuBuffer VkHarness::buffer(VkDeviceSize n) {
    auto r = cynnl::vk::GpuBuffer::create(
        *ctx, n,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!r)
        throw std::runtime_error(r.status().message);
    return std::move(r.value());
}
