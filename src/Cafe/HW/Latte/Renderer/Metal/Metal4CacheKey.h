#pragma once

#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <CommonCrypto/CommonDigest.h>
#include <string>
#include <string_view>

namespace Metal4CacheKey
{
inline char libraryIdentity;
class Hash
{
    CC_SHA256_CTX m_context;
public:
    Hash() { CC_SHA256_Init(&m_context); }
    void Bytes(const void* data, size_t size) { CC_SHA256_Update(&m_context, data, CC_LONG(size)); }
    void Number(uint64_t value) { Bytes(&value, sizeof(value)); }
    void Text(std::string_view text) { Number(text.size()); Bytes(text.data(), text.size()); }
    void Text(NSString* text) { Text(std::string_view(text.UTF8String ?: "")); }
    std::string Finish()
    {
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(digest, &m_context);
        constexpr char hex[] = "0123456789abcdef";
        std::string key;
        for (auto value : digest) { key += hex[value >> 4]; key += hex[value & 15]; }
        return key;
    }
};

inline NSString* Library(std::string_view source, MTLCompileOptions* supplied)
{
    auto options = supplied ?: [MTLCompileOptions new];
    // External/dynamic inputs need their own identities before they can be cached.
    if (options.preprocessorMacros.count || options.libraries.count || options.installName)
        return nil;
    Hash hash;
    hash.Text(source);
    hash.Number(options.languageVersion);
    hash.Number(options.fastMathEnabled);
    hash.Number(options.mathMode);
    hash.Number(options.mathFloatingPointFunctions);
    hash.Number(options.preserveInvariance);
    hash.Number(options.libraryType);
    hash.Number(options.optimizationLevel);
    hash.Number(options.compileSymbolVisibility);
    hash.Number(options.allowReferencingUndefinedSymbols);
    hash.Number(options.maxTotalThreadsPerThreadgroup);
    hash.Number(options.requiredThreadsPerThreadgroup.width);
    hash.Number(options.requiredThreadsPerThreadgroup.height);
    hash.Number(options.requiredThreadsPerThreadgroup.depth);
    hash.Number(options.enableLogging);
    return [NSString stringWithUTF8String:hash.Finish().c_str()];
}

inline bool Function(Hash& hash, MTL4FunctionDescriptor* value)
{
    hash.Number(value != nil);
    if (!value) return true;
    if (![value isKindOfClass:MTL4LibraryFunctionDescriptor.class]) return false;
    auto function = (MTL4LibraryFunctionDescriptor*)value;
    NSString* identity = objc_getAssociatedObject(function.library, &libraryIdentity);
    if (!identity) return false;
    hash.Text(identity);
    hash.Text(function.name);
    return true;
}

template<class Descriptor> void Fragment(Hash& hash, Descriptor* value)
{
    hash.Number(value.rasterizationEnabled);
    hash.Number(value.rasterSampleCount);
    hash.Number(value.alphaToCoverageState);
    hash.Number(value.alphaToOneState);
    hash.Number(value.maxVertexAmplificationCount);
    hash.Number(value.supportIndirectCommandBuffers);
    for (size_t i = 0; i < 8; ++i)
    {
        auto attachment = value.colorAttachments[i];
        hash.Number(attachment.pixelFormat);
        hash.Number(attachment.blendingState);
        hash.Number(attachment.sourceRGBBlendFactor);
        hash.Number(attachment.destinationRGBBlendFactor);
        hash.Number(attachment.rgbBlendOperation);
        hash.Number(attachment.sourceAlphaBlendFactor);
        hash.Number(attachment.destinationAlphaBlendFactor);
        hash.Number(attachment.alphaBlendOperation);
        hash.Number(attachment.writeMask);
    }
}

inline std::string Pipeline(MTL4PipelineDescriptor* descriptor)
{
    Hash hash;
    if ([descriptor isKindOfClass:MTL4RenderPipelineDescriptor.class])
    {
        hash.Number(0);
        auto value = (MTL4RenderPipelineDescriptor*)descriptor;
        if (!Function(hash, value.vertexFunctionDescriptor) || !Function(hash, value.fragmentFunctionDescriptor)) return {};
        Fragment(hash, value);
        hash.Number(value.inputPrimitiveTopology);
        hash.Number(value.vertexDescriptor != nil);
        if (value.vertexDescriptor)
            for (size_t i = 0; i < 31; ++i)
            {
                auto attribute = value.vertexDescriptor.attributes[i];
                auto layout = value.vertexDescriptor.layouts[i];
                hash.Number(attribute.format);
                hash.Number(attribute.offset);
                hash.Number(attribute.bufferIndex);
                hash.Number(layout.stride);
                hash.Number(layout.stepFunction);
                hash.Number(layout.stepRate);
            }
    }
    else if ([descriptor isKindOfClass:MTL4MeshRenderPipelineDescriptor.class])
    {
        hash.Number(1);
        auto value = (MTL4MeshRenderPipelineDescriptor*)descriptor;
        if (!Function(hash, value.objectFunctionDescriptor) || !Function(hash, value.meshFunctionDescriptor) ||
            !Function(hash, value.fragmentFunctionDescriptor)) return {};
        Fragment(hash, value);
        hash.Number(value.maxTotalThreadsPerObjectThreadgroup);
        hash.Number(value.maxTotalThreadsPerMeshThreadgroup);
        hash.Number(value.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth);
        hash.Number(value.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth);
        hash.Number(value.payloadMemoryLength);
        hash.Number(value.maxTotalThreadgroupsPerMeshGrid);
    }
    else return {};
    return hash.Finish();
}
}
