/*
* (Draxor fork) D3D12 pipeline library support: the keys pipeline states are stored under in
* DeviceDesc::pPipelineLibrary, and the load-or-create path the graphics and compute pipelines take.
*
* Part of the Draxor fork of NVRHI (github.com/Chaos192/nvrhi), under the same MIT license as NVRHI (LICENSE.txt).
* SPDX-License-Identifier: MIT
*/

#pragma once

#include "d3d12-backend.h"

#include <cstring>
#include <cwchar>
#include <mutex>
#include <string>

namespace nvrhi::d3d12
{
    // FNV-1a over everything that makes one pipeline state differ from another. A key only has to tell pipelines apart:
    // the library checks that a stored pipeline matches the description it is loaded with, and a pipeline whose key is
    // taken by another one is created and left out of the library, so a collision costs a compile, never a wrong
    // pipeline. Structures with padding bytes are hashed field by field, so the key is the same in every run.
    class PipelineKeyHasher
    {
    public:
        PipelineKeyHasher& add(const void* data, size_t size)
        {
            const uint8_t* bytes = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < size; i++)
                m_Value = (m_Value ^ bytes[i]) * 1099511628211ull;
            return *this;
        }

        // A value without padding bytes (integers, enums, floats, and structures made only of them)
        template<typename T> PipelineKeyHasher& addValue(const T& value) { return add(&value, sizeof(value)); }

        PipelineKeyHasher& addBytecode(const D3D12_SHADER_BYTECODE& bytecode)
        {
            addValue(bytecode.BytecodeLength);
            if (bytecode.pShaderBytecode)
                add(bytecode.pShaderBytecode, bytecode.BytecodeLength);
            return *this;
        }

        PipelineKeyHasher& addBlendState(const D3D12_BLEND_DESC& blend)
        {
            addValue(blend.AlphaToCoverageEnable).addValue(blend.IndependentBlendEnable);
            for (const D3D12_RENDER_TARGET_BLEND_DESC& target : blend.RenderTarget)
            {
                addValue(target.BlendEnable).addValue(target.LogicOpEnable);
                addValue(target.SrcBlend).addValue(target.DestBlend).addValue(target.BlendOp);
                addValue(target.SrcBlendAlpha).addValue(target.DestBlendAlpha).addValue(target.BlendOpAlpha);
                addValue(target.LogicOp).addValue(target.RenderTargetWriteMask);
            }
            return *this;
        }

        PipelineKeyHasher& addDepthStencilState(const D3D12_DEPTH_STENCIL_DESC& depthStencil)
        {
            addValue(depthStencil.DepthEnable).addValue(depthStencil.DepthWriteMask).addValue(depthStencil.DepthFunc);
            addValue(depthStencil.StencilEnable).addValue(depthStencil.StencilReadMask).addValue(depthStencil.StencilWriteMask);
            addValue(depthStencil.FrontFace).addValue(depthStencil.BackFace); // (four enums each)
            return *this;
        }

        PipelineKeyHasher& addInputLayout(const D3D12_INPUT_LAYOUT_DESC& inputLayout)
        {
            addValue(inputLayout.NumElements);
            for (UINT i = 0; i < inputLayout.NumElements; i++)
            {
                const D3D12_INPUT_ELEMENT_DESC& element = inputLayout.pInputElementDescs[i];
                add(element.SemanticName, strlen(element.SemanticName) + 1);
                addValue(element.SemanticIndex).addValue(element.Format).addValue(element.InputSlot);
                addValue(element.AlignedByteOffset).addValue(element.InputSlotClass).addValue(element.InstanceDataStepRate);
            }
            return *this;
        }

        [[nodiscard]] uint64_t value() const { return m_Value; }

        // The library's name for the pipeline: its kind (G: graphics, C: compute) and the hash
        [[nodiscard]] std::wstring key(wchar_t kind) const
        {
            wchar_t text[20];
            swprintf(text, 20, L"%c%016llx", kind, (unsigned long long)m_Value);
            return text;
        }

    private:
        uint64_t m_Value = 14695981039346656037ull;
    };

    // A pipeline state from the library (DeviceDesc::pPipelineLibrary) when it has one under `key`, else created and
    // stored into it. Without a library, simply created. Null when creation fails.
    template<typename Desc, typename Load, typename Create>
    RefCountPtr<ID3D12PipelineState> loadOrCreatePipelineState(const Context& context, const std::wstring& key, const Desc& desc,
        Load load, Create create)
    {
        RefCountPtr<ID3D12PipelineState> pipelineState;
        if (context.pipelineLibrary)
        {
            std::lock_guard<std::mutex> lock(*context.pipelineLibraryMutex);
            if (SUCCEEDED(load(context.pipelineLibrary.Get(), key.c_str(), &desc, IID_PPV_ARGS(&pipelineState))))
                return pipelineState;
        }

        if (FAILED(create(&desc, IID_PPV_ARGS(&pipelineState))))
            return nullptr;

        if (context.pipelineLibrary)
        {
            std::lock_guard<std::mutex> lock(*context.pipelineLibraryMutex);
            // (E_INVALIDARG when the name is taken: another thread stored the same pipeline first, or a collision)
            context.pipelineLibrary->StorePipeline(key.c_str(), pipelineState);
        }
        return pipelineState;
    }

} // namespace nvrhi::d3d12
