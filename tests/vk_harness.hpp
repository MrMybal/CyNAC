// SPDX-License-Identifier: MIT
#pragma once
#include <atomic>
#include <cynnl/vk/buffer.hpp>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
struct VkHarness {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    uint32_t family = 0, timestampBits = 0;
    std::atomic<uint32_t> validationErrors{0};
    std::unique_ptr<cynnl::vk::VkContext> ctx;
    ~VkHarness();
    bool init(std::string &reason);
    void run(const std::function<void(VkCommandBuffer)> &);
    cynnl::vk::GpuBuffer buffer(VkDeviceSize bytes);
};
inline void requireVk(const cynnl::Status &s) {
    if (!s)
        throw std::runtime_error(s.message);
}
