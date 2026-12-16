#include "Cafe/HW/Latte/Renderer/Metal/MetalOutputShaderCache.h"
#include "Cafe/HW/Latte/Renderer/Metal/RendererShaderMtl.h"

MetalOutputShaderCache::~MetalOutputShaderCache()
{
    for (uint8 i = 0; i < METAL_OUTPUT_SHADER_CACHE_SIZE; i++)
    {
        if (m_cache[i])
            m_cache[i]->release();
    }
}

MTL::RenderPipelineState* MetalOutputShaderCache::GetPipeline(RendererOutputShader* shader, uint8 shaderIndex, bool usesSRGB)
{
    uint8 cacheIndex = (usesSRGB ? METAL_SHADER_TYPE_COUNT : 0) + shaderIndex;
    auto& renderPipelineState = m_cache[cacheIndex];
    if (renderPipelineState)
        return renderPipelineState;

    // Create a new render pipeline state
    auto* vertexShaderMtl = static_cast<RendererShaderMtl*>(shader->GetVertexShader());
    auto* fragmentShaderMtl = static_cast<RendererShaderMtl*>(shader->GetFragmentShader());

    NS_STACK_SCOPED auto renderPipelineDescriptor = MTL::RenderPipelineDescriptor::alloc()->init();
    if (!m_mtlr->GetMetal4Compiler())
    {
        renderPipelineDescriptor->setVertexFunction(vertexShaderMtl->GetFunction());
        renderPipelineDescriptor->setFragmentFunction(fragmentShaderMtl->GetFunction());
    }
    renderPipelineDescriptor->colorAttachments()->object(0)->setPixelFormat(usesSRGB ? MTL::PixelFormatBGRA8Unorm_sRGB : MTL::PixelFormatBGRA8Unorm);

    renderPipelineState = m_mtlr->CreateRenderPipeline(renderPipelineDescriptor,
        vertexShaderMtl->GetLibrary(), fragmentShaderMtl->GetLibrary(), {"main0", "main0", nullptr});

    return renderPipelineState;
}
