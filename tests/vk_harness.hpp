// SPDX-License-Identifier: MIT
#pragma once
#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/headless_host.hpp>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
// Thin test host over cynnl::vk::HeadlessHost (device created from queryDeviceRequirements,
// optional Khronos validation + synchronization validation). Adds one reusable command buffer
// and fence so tests can exercise fence-based CyNAC calls.
// Environment: CYNAC_VK_VALIDATION=1 / CYNAC_VK_DEVICE=<substring> (CYNNL_VK_* are honoured too).
struct VkHarness {
    std::unique_ptr<cynnl::vk::HeadlessHost> host;
    const cynnl::vk::VkContext *ctx = nullptr;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    uint32_t timestampBits = 0;
    ~VkHarness();
    bool init(std::string &reason);
    void run(const std::function<void(VkCommandBuffer)> &);
    cynnl::vk::GpuBuffer buffer(VkDeviceSize bytes);
    uint32_t validationErrors() const { return host ? host->validationErrorCount() : 0; }
};
inline void requireVk(const cynnl::Status &s) {
    if (!s)
        throw std::runtime_error(s.message);
}
