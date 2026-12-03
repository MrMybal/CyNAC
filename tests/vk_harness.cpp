// SPDX-License-Identifier: MIT
#include "vk_harness.hpp"
#include <cstdlib>
#include <iostream>
#include <vector>
namespace {
void checked(VkResult r, const char *m) {
    if (r != VK_SUCCESS)
        throw std::runtime_error(std::string(m) + " VkResult=" + std::to_string(r));
}
} // namespace
VkHarness::~VkHarness() {
    if (!host)
        return;
    auto &t = ctx->table();
    auto d = ctx->device();
    t.vkDeviceWaitIdle(d);
    if (fence)
        t.vkDestroyFence(d, fence, nullptr);
    if (command)
        t.vkFreeCommandBuffers(d, pool, 1, &command);
}
bool VkHarness::init(std::string &reason) {
    cynnl::vk::HeadlessHostOptions options;
    options.enableValidation = std::getenv("CYNAC_VK_VALIDATION") != nullptr;
    if (const char *filter = std::getenv("CYNAC_VK_DEVICE"))
        options.deviceNameFilter = filter;
    auto created = cynnl::vk::HeadlessHost::create(options);
    if (!created) {
        // A missing validation layer that was explicitly requested is a failure, not a skip.
        if (options.enableValidation)
            throw std::runtime_error(created.status().message);
        reason = created.status().message;
        return false;
    }
    host = std::move(created.value());
    ctx = &host->ctx();
    queue = host->queue();
    pool = host->commandPool();
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(host->physicalDevice(), &n, nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    vkGetPhysicalDeviceQueueFamilyProperties(host->physicalDevice(), &n, families.data());
    timestampBits = families.at(host->queueFamilyIndex()).timestampValidBits;
    auto &t = ctx->table();
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    checked(t.vkAllocateCommandBuffers(ctx->device(), &cai, &command), "Allocate command");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    checked(t.vkCreateFence(ctx->device(), &fci, nullptr, &fence), "Create fence");
    const auto &caps = ctx->capabilities();
    std::cout << "GPU: " << caps.deviceName << " push descriptors=" << caps.supportsPushDescriptor
              << " validation=" << host->validationEnabled() << '\n';
    return true;
}
void VkHarness::run(const std::function<void(VkCommandBuffer)> &fn) {
    auto &t = ctx->table();
    // The pool may lack RESET_COMMAND_BUFFER_BIT: reset the whole (single-use) pool instead.
    checked(t.vkResetCommandPool(ctx->device(), pool, 0), "Reset command pool");
    checked(t.vkResetFences(ctx->device(), 1, &fence), "Reset fence");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checked(t.vkBeginCommandBuffer(command, &begin), "Begin command");
    fn(command);
    // Results are read by the host after the fence.
    ctx->barrierToHost(command);
    checked(t.vkEndCommandBuffer(command), "End command");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    checked(t.vkQueueSubmit(queue, 1, &submit, fence), "Submit command");
    checked(t.vkWaitForFences(ctx->device(), 1, &fence, VK_TRUE, 30'000'000'000ull), "GPU timeout");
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
