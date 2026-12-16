#pragma once

#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
#include <atomic>
#include <functional>
#include <memory>
#include <string>

struct MetalSubmissionState;
class MetalEncoder;

// A logical submission has an immutable identity even when its native command
// buffer and allocator are reused. All recording occurs on the renderer thread.
class MetalSubmission
{
public:
    struct CopyStatistics
    {
        uint64_t bufferCopies = 0;
        uint64_t elidedUploadBarriers = 0;
    };
    MetalSubmission* retain();
    void release();
    bool IsNative() const;
    MTL::Device* device() const;
    MTL::CommandBufferStatus status() const;
    void waitUntilCompleted();
    std::string Error() const;
    double GPUStartTime() const;
    double GPUEndTime() const;
    void addCompletedHandler(std::function<void()> handler);
    MetalEncoder* renderCommandEncoder(MTL::RenderPassDescriptor* descriptor);
    MetalEncoder* blitCommandEncoder();
    MetalEncoder* computeCommandEncoder();
    void waitForDrawable(CA::MetalDrawable* drawable);
    void presentDrawable(CA::MetalDrawable* drawable);
    void commit();
    uint64_t Ticket() const;
    // Read on the recording thread, or after observing completed status.
    CopyStatistics GetCopyStatistics() const;
private:
    friend class MetalCommandQueue;
    friend class MetalEncoder;
    explicit MetalSubmission(std::shared_ptr<MetalSubmissionState> state);
    ~MetalSubmission();
    std::atomic_uint m_references{1};
    std::shared_ptr<MetalSubmissionState> m_state;
};

class MetalCommandQueue
{
public:
    MetalCommandQueue(MTL::Device* device, bool preferNative);
    ~MetalCommandQueue();
    MetalCommandQueue(const MetalCommandQueue&) = delete;
    MetalCommandQueue& operator=(const MetalCommandQueue&) = delete;
    bool IsNative() const;
    MetalSubmission* NewSubmission();
private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

// The legacy and Metal 4 branches intentionally share the emulated GPU state.
class MetalEncoder
{
public:
    void release();
    void endEncoding();
    void setLabel(NS::String* label);
    void setRenderPipelineState(MTL::RenderPipelineState* state);
    void setDepthStencilState(MTL::DepthStencilState* state);
    void setCullMode(MTL::CullMode mode);
    void setFrontFacingWinding(MTL::Winding winding);
    void setDepthClipMode(MTL::DepthClipMode mode);
    void setDepthBias(float bias, float slope, float clamp);
    void setBlendColor(float r, float g, float b, float a);
    void setViewport(MTL::Viewport viewport);
    void setScissorRect(MTL::ScissorRect rect);
    void setStencilReferenceValues(uint32_t front, uint32_t back);
    void setVisibilityResultMode(MTL::VisibilityResultMode mode, size_t offset);
#define CEMUX_METAL_STAGE(Name) \
    void set##Name##Buffer(MTL::Buffer* buffer, size_t offset, size_t index); \
    void set##Name##BufferOffset(size_t offset, size_t index); \
    void set##Name##Bytes(const void* bytes, size_t length, size_t index); \
    void set##Name##Texture(MTL::Texture* texture, size_t index); \
    void set##Name##SamplerState(MTL::SamplerState* sampler, size_t index);
    CEMUX_METAL_STAGE(Vertex)
    CEMUX_METAL_STAGE(Object)
    CEMUX_METAL_STAGE(Mesh)
    CEMUX_METAL_STAGE(Fragment)
#undef CEMUX_METAL_STAGE
    void drawPrimitives(MTL::PrimitiveType type, size_t start, size_t count, size_t instances = 1, size_t baseInstance = 0);
    void drawIndexedPrimitives(MTL::PrimitiveType type, size_t count, MTL::IndexType indexType, MTL::Buffer* indices, size_t offset, size_t instances = 1, intptr_t baseVertex = 0, size_t baseInstance = 0);
    void drawMeshThreadgroups(MTL::Size groups, MTL::Size objectThreads, MTL::Size meshThreads);
    void memoryBarrier(const MTL::Resource* const* resources, size_t count, MTL::RenderStages after, MTL::RenderStages before);
    void copyFromBuffer(MTL::Buffer* source, size_t sourceOffset, MTL::Buffer* target, size_t targetOffset, size_t size);
    void copyFromBuffer(MTL::Buffer* source, size_t sourceOffset, size_t rowBytes, size_t imageBytes, MTL::Size size, MTL::Texture* target, size_t slice, size_t level, MTL::Origin origin, MTL::BlitOption options = MTL::BlitOptionNone);
    void copyFromTexture(MTL::Texture* source, size_t slice, size_t level, MTL::Origin origin, MTL::Size size, MTL::Buffer* target, size_t targetOffset, size_t rowBytes, size_t imageBytes, MTL::BlitOption options = MTL::BlitOptionNone);
    void copyFromTexture(MTL::Texture* source, size_t sourceSlice, size_t sourceLevel, MTL::Origin sourceOrigin, MTL::Size size, MTL::Texture* target, size_t targetSlice, size_t targetLevel, MTL::Origin targetOrigin);
    void copyFromTexture(MTL::Texture* source, size_t sourceSlice, size_t sourceLevel, MTL::Texture* target, size_t targetSlice, size_t targetLevel, size_t slices, size_t levels);
private:
    friend class MetalSubmission;
    struct Impl;
    explicit MetalEncoder(std::unique_ptr<Impl> impl);
    ~MetalEncoder();
    std::unique_ptr<Impl> m_impl;
};
