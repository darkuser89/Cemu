#include "MetalCommand.h"
#include "imgui/imgui_impl_metal.h"
#import <Metal/Metal.h>

// Translate only the selectors used by the existing Metal overlay backend.
// This keeps its clipping, font handling and buffer cache unchanged.
@interface CemuXOverlayEncoder : NSObject
@property(nonatomic, assign) MetalEncoder* encoder;
@end
@implementation CemuXOverlayEncoder
- (void)setCullMode:(MTLCullMode)v { _encoder->setCullMode((MTL::CullMode)v); }
- (void)setDepthStencilState:(id<MTLDepthStencilState>)v { _encoder->setDepthStencilState((MTL::DepthStencilState*)(__bridge void*)v); }
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)v { _encoder->setRenderPipelineState((MTL::RenderPipelineState*)(__bridge void*)v); }
- (void)setViewport:(MTLViewport)v { _encoder->setViewport({v.originX,v.originY,v.width,v.height,v.znear,v.zfar}); }
- (void)setScissorRect:(MTLScissorRect)v { _encoder->setScissorRect({v.x,v.y,v.width,v.height}); }
- (void)setVertexBytes:(const void*)data length:(NSUInteger)size atIndex:(NSUInteger)index { _encoder->setVertexBytes(data,size,index); }
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index { _encoder->setVertexBuffer((MTL::Buffer*)(__bridge void*)buffer,offset,index); }
- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index { _encoder->setVertexBufferOffset(offset,index); }
- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index { _encoder->setFragmentTexture((MTL::Texture*)(__bridge void*)texture,index); }
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type indexCount:(NSUInteger)count indexType:(MTLIndexType)format indexBuffer:(id<MTLBuffer>)buffer indexBufferOffset:(NSUInteger)offset
{ _encoder->drawIndexedPrimitives((MTL::PrimitiveType)type,count,(MTL::IndexType)format,(MTL::Buffer*)(__bridge void*)buffer,offset); }
@end

@interface CemuXOverlaySubmission : NSObject
@property(nonatomic, assign) MetalSubmission* submission;
@property(nonatomic, strong) id<MTLDevice> metalDevice;
@end
@implementation CemuXOverlaySubmission
- (id<MTLDevice>)device { return _metalDevice; }
- (void)addCompletedHandler:(MTLCommandBufferHandler)handler
{
    MTLCommandBufferHandler completion = [handler copy];
    auto proxy = self;
    _submission->addCompletedHandler([completion, proxy] { completion((id<MTLCommandBuffer>)proxy); });
}
@end

void ImGui_ImplMetal_RenderDrawData(ImDrawData* data, MetalSubmission* submission, MetalEncoder* encoder)
{
    @autoreleasepool
    {
        auto commandProxy = [CemuXOverlaySubmission new];
        commandProxy.submission = submission;
        commandProxy.metalDevice = (__bridge id<MTLDevice>)submission->device();
        auto encoderProxy = [CemuXOverlayEncoder new];
        encoderProxy.encoder = encoder;
        ImGui_ImplMetal_RenderDrawData(data, (id<MTLCommandBuffer>)commandProxy, (id<MTLRenderCommandEncoder>)encoderProxy);
    }
}
