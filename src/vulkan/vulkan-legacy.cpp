/*
* (Draxor fork) What Vulkan drivers without dynamic rendering, synchronization2 or timeline semaphores get in their place: render pass
* objects, vkCmdPipelineBarrier, and a fence per submission (DeviceDesc::dynamicRendering, synchronization2,
* timelineSemaphores). Which it is, is decided as the device is created; the code that records passes and barriers tests it
* once per pass and per batch of barriers, never per draw.
*
* Part of the Draxor fork of NVRHI (github.com/Chaos192/nvrhi), under the same MIT license as NVRHI (LICENSE.txt).
* SPDX-License-Identifier: MIT
*/

#include "vulkan-backend.h"

#include <algorithm>

namespace nvrhi::vulkan
{
    // ------------------------------------------------------------------------------------------------ render passes

    namespace
    {
        enum : size_t
        {
            Key_Counts, // colour attachments | samples << 8
            Key_ColorFormats,
            Key_ColorOps = Key_ColorFormats + c_MaxRenderTargets, // load | store << 8 | resolve mode << 16
            Key_DepthFormat = Key_ColorOps + c_MaxRenderTargets,
            Key_DepthOps,
            Key_StencilOps,
            Key_DepthLayout,
            Key_TileReads, // FramebufferInfo::tileReadMask
            Key_Count
        };
        static_assert(size_t(Key_Count) == std::tuple_size_v<RenderPassCache::Key>);

        uint32_t packOps(vk::AttachmentLoadOp load, vk::AttachmentStoreOp store)
        {
            return uint32_t(load) | (uint32_t(store) << 8);
        }

        vk::AttachmentLoadOp unpackLoadOp(uint32_t ops) { return vk::AttachmentLoadOp(ops & 0xff); }
        vk::AttachmentStoreOp unpackStoreOp(uint32_t ops) { return vk::AttachmentStoreOp((ops >> 8) & 0xff); }

        // The attachments' formats and samples, and which are read on the tile: all that a pipeline's compatibility with a
        // pass depends on
        RenderPassCache::Key makeKey(const FramebufferInfo& info)
        {
            RenderPassCache::Key key{};
            key[Key_Counts] = uint32_t(info.colorFormats.size()) | (std::max(info.sampleCount, 1u) << 8);
            const uint32_t defaultOps = packOps(vk::AttachmentLoadOp::eLoad, vk::AttachmentStoreOp::eStore);
            for (size_t i = 0; i < info.colorFormats.size(); i++)
            {
                key[Key_ColorFormats + i] = uint32_t(convertFormat(info.colorFormats[i]));
                key[Key_ColorOps + i] = defaultOps;
            }
            key[Key_DepthFormat] = uint32_t(convertFormat(info.depthFormat));
            key[Key_DepthOps] = key[Key_StencilOps] = defaultOps;
            key[Key_DepthLayout] = uint32_t(vk::ImageLayout::eDepthStencilAttachmentOptimal);
            key[Key_TileReads] = info.tileReadMask;
            return key;
        }
    }

    RenderPassCache::~RenderPassCache()
    {
        for (const auto& [key, renderPass] : m_RenderPasses)
            m_Context.device.destroyRenderPass(renderPass, m_Context.allocationCallbacks);
    }

    vk::RenderPass RenderPassCache::getForPipeline(const FramebufferInfo& info)
    {
        std::lock_guard lockGuard(m_Mutex);
        return getOrCreate(makeKey(info));
    }

    vk::RenderPass RenderPassCache::getOrCreate(const Key& key)
    {
        if (const auto it = m_RenderPasses.find(key); it != m_RenderPasses.end())
            return it->second;

        const uint32_t numColors = key[Key_Counts] & 0xff;
        const vk::SampleCountFlagBits samples = vk::SampleCountFlagBits(key[Key_Counts] >> 8);
        static_vector<vk::AttachmentDescription, c_MaxRenderTargets * 2 + 1> attachments;
        std::array<vk::AttachmentReference, c_MaxRenderTargets> colorRefs;
        std::array<vk::AttachmentReference, c_MaxRenderTargets> resolveRefs;
        std::array<vk::AttachmentReference, c_MaxRenderTargets> inputRefs;
        const uint32_t tileReads = key[Key_TileReads];
        bool anyResolve = false;

        // The attachments are in their layouts before the pass and stay in them: NVRHI's barriers do the transitions
        auto addAttachment = [&attachments](uint32_t format, vk::SampleCountFlagBits sampleCount, uint32_t ops, uint32_t stencilOps, vk::ImageLayout layout)
        {
            attachments.push_back(vk::AttachmentDescription()
                .setFormat(vk::Format(format))
                .setSamples(sampleCount)
                .setLoadOp(unpackLoadOp(ops))
                .setStoreOp(unpackStoreOp(ops))
                .setStencilLoadOp(unpackLoadOp(stencilOps))
                .setStencilStoreOp(unpackStoreOp(stencilOps))
                .setInitialLayout(layout)
                .setFinalLayout(layout));
            return vk::AttachmentReference(uint32_t(attachments.size() - 1), layout);
        };
        const uint32_t noOps = packOps(vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare);
        for (uint32_t i = 0; i < numColors; i++)
        {
            colorRefs[i] = resolveRefs[i] = inputRefs[i] = vk::AttachmentReference(VK_ATTACHMENT_UNUSED, vk::ImageLayout::eUndefined);
            const bool tileRead = (tileReads & (1u << i)) != 0;
            if (key[Key_ColorFormats + i] != uint32_t(vk::Format::eUndefined))
                colorRefs[i] = addAttachment(key[Key_ColorFormats + i], samples, key[Key_ColorOps + i], noOps,
                    tileRead ? vk::ImageLayout::eGeneral : vk::ImageLayout::eColorAttachmentOptimal);
            if (tileRead)
                inputRefs[i] = colorRefs[i]; // (input attachment i is colour attachment i, as with dynamic rendering)
        }
        for (uint32_t i = 0; i < numColors; i++)
        {
            if ((key[Key_ColorOps + i] >> 16) == 0)
                continue;
            resolveRefs[i] = addAttachment(key[Key_ColorFormats + i], vk::SampleCountFlagBits::e1,
                packOps(vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eStore), noOps, vk::ImageLayout::eColorAttachmentOptimal);
            anyResolve = true;
        }
        vk::AttachmentReference depthRef;
        const bool hasDepth = key[Key_DepthFormat] != uint32_t(vk::Format::eUndefined);
        if (hasDepth)
            depthRef = addAttachment(key[Key_DepthFormat], samples, key[Key_DepthOps], key[Key_StencilOps], vk::ImageLayout(key[Key_DepthLayout]));

        const auto subpass = vk::SubpassDescription()
            .setPipelineBindPoint(vk::PipelineBindPoint::eGraphics)
            .setInputAttachmentCount(tileReads ? numColors : 0)
            .setPInputAttachments(tileReads ? inputRefs.data() : nullptr)
            .setColorAttachmentCount(numColors)
            .setPColorAttachments(colorRefs.data())
            .setPResolveAttachments(anyResolve ? resolveRefs.data() : nullptr)
            .setPDepthStencilAttachment(hasDepth ? &depthRef : nullptr);
        // What CommandList::tileReadBarrier waits for
        const auto tileReadDependency = vk::SubpassDependency()
            .setSrcSubpass(0)
            .setDstSubpass(0)
            .setSrcStageMask(vk::PipelineStageFlagBits::eColorAttachmentOutput)
            .setSrcAccessMask(vk::AccessFlagBits::eColorAttachmentWrite)
            .setDstStageMask(vk::PipelineStageFlagBits::eFragmentShader)
            .setDstAccessMask(vk::AccessFlagBits::eInputAttachmentRead)
            .setDependencyFlags(vk::DependencyFlagBits::eByRegion);
        const auto passInfo = vk::RenderPassCreateInfo()
            .setAttachmentCount(uint32_t(attachments.size()))
            .setPAttachments(attachments.data())
            .setSubpassCount(1)
            .setPSubpasses(&subpass)
            .setDependencyCount(tileReads ? 1 : 0)
            .setPDependencies(tileReads ? &tileReadDependency : nullptr);

        vk::RenderPass renderPass;
        const vk::Result res = m_Context.device.createRenderPass(&passInfo, m_Context.allocationCallbacks, &renderPass);
        if (res != vk::Result::eSuccess)
        {
            m_Context.error(std::string("Failed to create a render pass, VkResult = ") + resultToString(VkResult(res)));
            return vk::RenderPass();
        }
        m_RenderPasses.emplace(key, renderPass);
        return renderPass;
    }

    void RenderPassCache::begin(vk::CommandBuffer cmdBuf, Framebuffer* framebuffer, const vk::RenderingInfo& info, const RenderPassDesc* desc)
    {
        Key key = makeKey(framebuffer->framebufferInfo);
        std::array<vk::ImageView, c_MaxRenderTargets> resolveViews;
        std::array<TextureHandle, c_MaxRenderTargets> resolveTextures;
        static_vector<vk::ImageView, c_MaxRenderTargets * 2 + 1> views;
        static_vector<vk::ClearValue, c_MaxRenderTargets * 2 + 1> clearValues;
        for (uint32_t i = 0; i < info.colorAttachmentCount; i++)
        {
            const vk::RenderingAttachmentInfo& attachment = info.pColorAttachments[i];
            key[Key_ColorOps + i] = packOps(attachment.loadOp, attachment.storeOp);
            views.push_back(attachment.imageView);
            clearValues.push_back(attachment.clearValue);
        }
        for (uint32_t i = 0; i < info.colorAttachmentCount; i++)
        {
            const vk::RenderingAttachmentInfo& attachment = info.pColorAttachments[i];
            if (attachment.resolveMode == vk::ResolveModeFlagBits::eNone)
                continue;
            key[Key_ColorOps + i] |= uint32_t(attachment.resolveMode) << 16;
            resolveViews[i] = attachment.resolveImageView;
            if (desc && i < desc->colorAttachments.size())
                resolveTextures[i] = desc->colorAttachments[i].resolveTexture;
            views.push_back(attachment.resolveImageView);
            clearValues.push_back(vk::ClearValue());
        }
        if (const vk::RenderingAttachmentInfo* depth = info.pDepthAttachment ? info.pDepthAttachment : info.pStencilAttachment)
        {
            key[Key_DepthOps] = packOps(depth->loadOp, depth->storeOp);
            key[Key_StencilOps] = info.pStencilAttachment ? packOps(info.pStencilAttachment->loadOp, info.pStencilAttachment->storeOp)
                : packOps(vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare);
            key[Key_DepthLayout] = uint32_t(depth->imageLayout);
            views.push_back(depth->imageView);
            clearValues.push_back(depth->clearValue);
        }

        // The framebuffer keeps an object for each way it is used: mostly one or two
        vk::RenderPass renderPass;
        vk::Framebuffer nativeFramebuffer;
        {
            std::lock_guard lockGuard(m_Mutex);
            const auto it = std::find_if(framebuffer->legacyPasses.begin(), framebuffer->legacyPasses.end(),
                [&](const Framebuffer::LegacyPass& pass) { return pass.key == key && pass.resolveViews == resolveViews; });
            if (it != framebuffer->legacyPasses.end())
            {
                renderPass = it->renderPass;
                nativeFramebuffer = it->framebuffer;
            }
            else
            {
                renderPass = getOrCreate(key);
                const auto framebufferInfo = vk::FramebufferCreateInfo()
                    .setRenderPass(renderPass)
                    .setAttachmentCount(uint32_t(views.size()))
                    .setPAttachments(views.data())
                    .setWidth(info.renderArea.extent.width)
                    .setHeight(info.renderArea.extent.height)
                    .setLayers(info.layerCount);
                const vk::Result res = m_Context.device.createFramebuffer(&framebufferInfo, m_Context.allocationCallbacks, &nativeFramebuffer);
                if (res != vk::Result::eSuccess)
                    m_Context.error(std::string("Failed to create a framebuffer, VkResult = ") + resultToString(VkResult(res)));
                framebuffer->renderPassCache = this;
                framebuffer->legacyPasses.push_back({ key, resolveViews, std::move(resolveTextures), renderPass, nativeFramebuffer });
            }
        }

        cmdBuf.beginRenderPass(vk::RenderPassBeginInfo()
            .setRenderPass(renderPass)
            .setFramebuffer(nativeFramebuffer)
            .setRenderArea(info.renderArea)
            .setClearValueCount(uint32_t(clearValues.size()))
            .setPClearValues(clearValues.data()), vk::SubpassContents::eInline);
    }

    void RenderPassCache::release(Framebuffer& framebuffer)
    {
        for (const Framebuffer::LegacyPass& pass : framebuffer.legacyPasses)
            m_Context.device.destroyFramebuffer(pass.framebuffer, m_Context.allocationCallbacks);
        framebuffer.legacyPasses.clear();
    }

    Framebuffer::~Framebuffer()
    {
        if (renderPassCache)
            renderPassCache->release(*this);
    }

    // ----------------------------------------------------------------------------------------------------- barriers

    // The bits both versions have are the same ones; synchronization2's own (micromaps, acceleration structure copies ...)
    // become the widest scope there is
    static vk::PipelineStageFlags legacyStages(vk::PipelineStageFlags2 stages, vk::PipelineStageFlagBits none)
    {
        constexpr uint64_t common = 0x03FFFFFFull;
        const uint64_t bits = uint64_t(VkPipelineStageFlags2(stages));
        if (bits & ~common)
            return vk::PipelineStageFlagBits::eAllCommands;
        return bits ? vk::PipelineStageFlags(VkPipelineStageFlags(bits)) : vk::PipelineStageFlags(none);
    }

    static vk::AccessFlags legacyAccess(vk::AccessFlags2 access)
    {
        constexpr uint64_t common = 0x0FFFFFFFull;
        const uint64_t bits = uint64_t(VkAccessFlags2(access));
        vk::AccessFlags result = vk::AccessFlags(VkAccessFlags(bits & common));
        if (bits & ~common)
            result |= vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
        return result;
    }

    void legacyPipelineBarrier(vk::CommandBuffer cmdBuf, const vk::DependencyInfo& info)
    {
        // One vkCmdPipelineBarrier for each run of barriers between the same stages: with all of them in one, a colour target
        // about to be sampled would also hold back the vertices behind an unrelated buffer
        vk::PipelineStageFlags srcStages, dstStages;
        std::vector<vk::ImageMemoryBarrier> images;
        std::vector<vk::BufferMemoryBarrier> buffers;
        auto flush = [&]()
        {
            if (!images.empty() || !buffers.empty())
                cmdBuf.pipelineBarrier(srcStages, dstStages, info.dependencyFlags, {}, buffers, images);
            images.clear();
            buffers.clear();
        };
        auto stages = [&](vk::PipelineStageFlags2 src, vk::PipelineStageFlags2 dst)
        {
            const vk::PipelineStageFlags newSrc = legacyStages(src, vk::PipelineStageFlagBits::eTopOfPipe);
            const vk::PipelineStageFlags newDst = legacyStages(dst, vk::PipelineStageFlagBits::eBottomOfPipe);
            if (newSrc != srcStages || newDst != dstStages)
                flush();
            srcStages = newSrc;
            dstStages = newDst;
        };

        for (uint32_t i = 0; i < info.imageMemoryBarrierCount; i++)
        {
            const vk::ImageMemoryBarrier2& barrier = info.pImageMemoryBarriers[i];
            stages(barrier.srcStageMask, barrier.dstStageMask);
            images.push_back(vk::ImageMemoryBarrier()
                .setSrcAccessMask(legacyAccess(barrier.srcAccessMask))
                .setDstAccessMask(legacyAccess(barrier.dstAccessMask))
                .setOldLayout(barrier.oldLayout)
                .setNewLayout(barrier.newLayout)
                .setSrcQueueFamilyIndex(barrier.srcQueueFamilyIndex)
                .setDstQueueFamilyIndex(barrier.dstQueueFamilyIndex)
                .setImage(barrier.image)
                .setSubresourceRange(barrier.subresourceRange));
        }
        for (uint32_t i = 0; i < info.bufferMemoryBarrierCount; i++)
        {
            const vk::BufferMemoryBarrier2& barrier = info.pBufferMemoryBarriers[i];
            stages(barrier.srcStageMask, barrier.dstStageMask);
            buffers.push_back(vk::BufferMemoryBarrier()
                .setSrcAccessMask(legacyAccess(barrier.srcAccessMask))
                .setDstAccessMask(legacyAccess(barrier.dstAccessMask))
                .setSrcQueueFamilyIndex(barrier.srcQueueFamilyIndex)
                .setDstQueueFamilyIndex(barrier.dstQueueFamilyIndex)
                .setBuffer(barrier.buffer)
                .setOffset(barrier.offset)
                .setSize(barrier.size));
        }
        flush();
    }

    // ------------------------------------------------------------------------------------------------------- fences

    SubmissionFences::~SubmissionFences()
    {
        for (const auto& [submissionID, fence] : m_InFlight)
            m_Context.device.destroyFence(fence, m_Context.allocationCallbacks);
        for (vk::Fence fence : m_Free)
            m_Context.device.destroyFence(fence, m_Context.allocationCallbacks);
    }

    vk::Fence SubmissionFences::add(uint64_t submissionID)
    {
        std::lock_guard lockGuard(m_Mutex);
        vk::Fence fence;
        if (!m_Free.empty() && m_Waiters == 0) // (a fence someone still waits on must not be reset)
        {
            fence = m_Free.back();
            m_Free.pop_back();
            (void)m_Context.device.resetFences(1, &fence);
        }
        else
        {
            const auto fenceInfo = vk::FenceCreateInfo();
            const vk::Result res = m_Context.device.createFence(&fenceInfo, m_Context.allocationCallbacks, &fence);
            if (res != vk::Result::eSuccess)
                m_Context.error(std::string("Failed to create a fence, VkResult = ") + resultToString(VkResult(res)));
        }
        m_InFlight.emplace_back(submissionID, fence);
        return fence;
    }

    uint64_t SubmissionFences::poll()
    {
        std::lock_guard lockGuard(m_Mutex);
        while (!m_InFlight.empty())
        {
            const auto [submissionID, fence] = m_InFlight.front();
            if (m_Context.device.getFenceStatus(fence) != vk::Result::eSuccess)
                break;
            m_LastFinished = submissionID;
            m_Free.push_back(fence);
            m_InFlight.pop_front();
        }
        return m_LastFinished;
    }

    bool SubmissionFences::wait(uint64_t submissionID, uint64_t timeout)
    {
        vk::Fence fence;
        {
            std::lock_guard lockGuard(m_Mutex);
            // (a fence covers everything submitted to its queue before it)
            const auto it = std::find_if(m_InFlight.begin(), m_InFlight.end(), [submissionID](const auto& entry) { return entry.first >= submissionID; });
            if (it == m_InFlight.end())
                return m_LastFinished >= submissionID;
            fence = it->second;
            m_Waiters++;
        }
        const vk::Result res = m_Context.device.waitForFences(1, &fence, true, timeout);
        std::lock_guard lockGuard(m_Mutex);
        m_Waiters--;
        return res == vk::Result::eSuccess;
    }

} // namespace nvrhi::vulkan
