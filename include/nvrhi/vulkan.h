/*
* Copyright (c) 2014-2021, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

#pragma once

#include <vulkan/vulkan.h>
#include <nvrhi/nvrhi.h>

namespace nvrhi 
{
    namespace ObjectTypes
    {
        constexpr ObjectType Nvrhi_VK_Device = 0x00030101;
    };
}

namespace nvrhi::vulkan
{
    class IDevice : public nvrhi::IDevice
    {
    public:
        // Additional Vulkan-specific public methods
        virtual VkSemaphore getQueueSemaphore(CommandQueue queue) = 0;
        virtual void queueWaitForSemaphore(CommandQueue waitQueue, VkSemaphore semaphore, uint64_t value) = 0;
        virtual void queueSignalSemaphore(CommandQueue executionQueue, VkSemaphore semaphore, uint64_t value) = 0;
        virtual uint64_t queueGetCompletedInstance(CommandQueue queue) = 0;

        // (Draxor fork) The contents of the device's VkPipelineCache (vkGetPipelineCacheData), for saving and passing
        // back in DeviceDesc::pipelineCacheData next time. False if there is no cache or the call fails.
        virtual bool getPipelineCacheData(std::vector<uint8_t>& outData) = 0;
    };

    typedef RefCountPtr<IDevice> DeviceHandle;

    // (Draxor fork) DeviceDesc::dynamicRendering, synchronization2 and timelineSemaphores can be off
#define NVRHI_HAS_VULKAN_1_1_FALLBACKS 1

    struct DeviceDesc
    {
        IMessageCallback* errorCB = nullptr;

        VkInstance instance;
        VkPhysicalDevice physicalDevice;
        VkDevice device;

        // any of the queues can be null if this context doesn't intend to use them
        VkQueue graphicsQueue = nullptr;
        int graphicsQueueIndex = -1;
        VkQueue transferQueue = nullptr;
        int transferQueueIndex = -1;
        VkQueue computeQueue = nullptr;
        int computeQueueIndex = -1;

        VkAllocationCallbacks *allocationCallbacks = nullptr;

        const char **instanceExtensions = nullptr;
        size_t numInstanceExtensions = 0;
        
        const char **deviceExtensions = nullptr;
        size_t numDeviceExtensions = 0;

        uint32_t maxTimerQueries = 256;

        // Indicates if VkPhysicalDeviceVulkan12Features::bufferDeviceAddress was set to 'true' at device creation time
        bool bufferDeviceAddressSupported = false;
        // Indicates if VkPhysicalDeviceVulkan12Features::descriptorBindingUniformBufferUpdateAfterBind was set to
        // 'true' at device creation time. Without it, ConstantBuffer entries of a bindless layout do not get
        // UPDATE_AFTER_BIND. The other descriptorBinding*UpdateAfterBind features are required by bindless layouts.
        bool descriptorBindingUniformBufferUpdateAfterBind = false;
        bool aftermathEnabled = false;
        bool logBufferLifetime = false;

        std::string vulkanLibraryName; // if empty, use default

        // (Draxor fork) Optional initial contents of the device's VkPipelineCache (what getPipelineCacheData returned
        // in an earlier run). The application should check the cache header (vendor, device, pipelineCacheUUID) before
        // passing it.
        const void* pipelineCacheData = nullptr;
        size_t pipelineCacheDataSize = 0;

        // (Draxor fork) Set to false what this device was created without: drivers below Vulkan 1.3 that lack the
        // extensions (many Android phones) still run, a little slower. NVRHI_HAS_VULKAN_1_1_FALLBACKS says these exist.
        // Without...
        bool dynamicRendering = true;       // VkRenderPass and VkFramebuffer objects, made as they are first needed
        bool synchronization2 = true;       // vkCmdPipelineBarrier
        bool timelineSemaphores = true;     // a fence per submission. One queue only: queueWaitForCommandList between two
                                            // queues is an error, and getQueueSemaphore returns null
    };

    NVRHI_API DeviceHandle createDevice(const DeviceDesc& desc);
   
    NVRHI_API VkFormat convertFormat(nvrhi::Format format);

    NVRHI_API const char* resultToString(VkResult result);
}