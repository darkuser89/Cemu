#include "Cafe/HW/Latte/Renderer/Metal/MetalVoidVertexPipeline.h"

MetalVoidVertexPipeline::MetalVoidVertexPipeline(class MetalRenderer* mtlRenderer, MTL::Library* library, const std::string& vertexFunctionName)
{
    // Render pipeline state
    NS_STACK_SCOPED MTL::RenderPipelineDescriptor* renderPipelineDescriptor = MTL::RenderPipelineDescriptor::alloc()->init();
    if (!mtlRenderer->GetMetal4Compiler())
    {
        NS_STACK_SCOPED MTL::Function* vertexFunction = library->newFunction(ToNSString(vertexFunctionName));
        renderPipelineDescriptor->setVertexFunction(vertexFunction);
    }
    renderPipelineDescriptor->setRasterizationEnabled(false);

    m_renderPipelineState = mtlRenderer->CreateRenderPipeline(renderPipelineDescriptor, library, nullptr,
        {vertexFunctionName.c_str(), nullptr, nullptr});
}

MetalVoidVertexPipeline::~MetalVoidVertexPipeline()
{
    m_renderPipelineState->release();
}
