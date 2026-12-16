#include "Metal4Compiler.h"
#include "Metal4Archive.h"
#include "Metal4CacheKey.h"
#include "MetalCompileProfile.h"
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <vector>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

void Metal4CompilerTrace(const char* operation, const std::string& key, bool capture)
{
    static const char* path = std::getenv("CEMUX_METAL_COMPILER_TRACE");
    if (!path) return;
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    if (FILE* file = std::fopen(path, "a"))
    {
        std::fprintf(file, "%s\t%s\t%d\n", operation, key.c_str(), capture);
        std::fclose(file);
    }
}

namespace
{
// Reuse only exactly keyed source/options on this compiler's device. Weak
// values follow the renderer's library lifetime without retaining GPU memory.
// Callbacks own the state, so destroying the compiler cannot strand waiters.
template<class Result> struct CompileReuse
{
    std::mutex mutex;
    NSMapTable<NSString*, id>* completed = [NSMapTable strongToWeakObjectsMapTable];
    std::unordered_map<std::string, std::vector<std::promise<Result>>> pending;
    const size_t maxCompleted;
    static constexpr size_t maxPending = 128, maxWaiters = 128;

    explicit CompileReuse(size_t limit) : maxCompleted(limit) {}

    template<class Own> bool Try(NSString* identity, const std::string& key, std::promise<Result>& promise,
        Own own, bool& tracked, const char* hitTrace, const char* joinTrace)
    {
        if (key.empty()) return false;
        std::lock_guard lock(mutex);
        // Promote the weak value while locked before the last external owner
        // can disappear; the returned result then owns its native reference.
        id native = [completed objectForKey:identity];
        if (native)
        {
            promise.set_value(own(native));
            Metal4CompilerTrace(hitTrace, key);
            return true;
        }
        auto entry = pending.find(key);
        if (entry != pending.end() && entry->second.size() < maxWaiters)
        {
            entry->second.emplace_back(std::move(promise));
            Metal4CompilerTrace(joinTrace, key);
            return true;
        }
        if (entry == pending.end() && pending.size() < maxPending)
        {
            pending.emplace(key, std::vector<std::promise<Result>>{});
            tracked = true;
        }
        return false;
    }

    void Complete(NSString* identity, const std::string& key, id native, const Result& result)
    {
        std::vector<std::promise<Result>> waiters;
        {
            std::lock_guard lock(mutex);
            auto entry = pending.find(key);
            waiters = std::move(entry->second);
            pending.erase(entry);
            if (native)
            {
                if (completed.count >= maxCompleted)
                {
                    if (NSString* oldest = completed.keyEnumerator.nextObject)
                        [completed removeObjectForKey:oldest];
                    else
                        [completed removeAllObjects];
                }
                [completed setObject:native forKey:identity];
            }
        }
        // Failed work fans out too, but remains retryable. Never publish under
        // the cache lock or retain native objects solely for the cache.
        for (auto& waiter : waiters) waiter.set_value(result);
    }
};
using LibraryReuse = CompileReuse<Metal4Compiler::LibraryResult>;
using PipelineReuse = CompileReuse<Metal4Compiler::PipelineResult>;

Metal4Compiler::LibraryResult OwnLibrary(id library)
{
    return {std::shared_ptr<void>((__bridge_retained void*)library, [](void* value) { CFRelease(value); }), {}};
}
Metal4Compiler::PipelineResult OwnPipeline(id pipeline)
{
    return {std::shared_ptr<void>((__bridge_retained void*)pipeline, [](void* value) { CFRelease(value); }), {}};
}
}

struct Metal4Compiler::Impl
{
    id<MTL4Compiler> compiler;
    std::string error;
    std::shared_ptr<Metal4ArchiveCache> archives;
    std::shared_ptr<LibraryReuse> libraries = std::make_shared<LibraryReuse>(256);
    std::shared_ptr<PipelineReuse> pipelines = std::make_shared<PipelineReuse>(512);
};

Metal4Compiler::Metal4Compiler(void* device) : Metal4Compiler(device, CacheOptions{}) {}

Metal4Compiler::Metal4Compiler(void* device, const CacheOptions& cacheOptions) : m_impl(std::make_unique<Impl>())
{
    @autoreleasepool
    {
        if (@available(macOS 26.0, *))
        {
            id<MTLDevice> nativeDevice = (__bridge id<MTLDevice>)device;
            if ([nativeDevice supportsFamily:MTLGPUFamilyMetal4])
            {
                MTL4CompilerDescriptor* descriptor = [MTL4CompilerDescriptor new];
                descriptor.label = @"CemuX shader compiler";
                NSError* error = nil;
                m_impl->compiler = [nativeDevice newCompilerWithDescriptor:descriptor error:&error];
                if (!m_impl->compiler)
                    m_impl->error = error.localizedDescription.UTF8String ?: "Unable to create Metal 4 compiler";
                else if (!cacheOptions.directory.empty() && !std::getenv("CEMUX_METAL_NO_ARCHIVES"))
                    m_impl->archives = std::make_shared<Metal4ArchiveCache>(nativeDevice, cacheOptions);
            }
        }
    }
}

Metal4Compiler::~Metal4Compiler() { FlushCache(); }

void Metal4Compiler::FlushCache()
{
    if (m_impl->archives) m_impl->archives->Flush();
}

Metal4Compiler::CacheStatistics Metal4Compiler::GetCacheStatistics() const
{
    return m_impl->archives ? m_impl->archives->Statistics() : CacheStatistics{};
}

bool Metal4Compiler::IsAvailable() const { return m_impl->compiler != nil; }
const std::string& Metal4Compiler::GetError() const { return m_impl->error; }

std::future<Metal4Compiler::LibraryResult> Metal4Compiler::CompileLibraryAsync(std::string_view source, void* options)
{
    struct Request
    {
        std::promise<LibraryResult> promise;
        MTL4LibraryDescriptor* descriptor;
        NSString* identity;
        MetalCompileProfile::Operation profile;
    };
    auto request = std::make_shared<Request>();
    auto future = request->promise.get_future();
    @autoreleasepool
    {
        if (!IsAvailable())
        {
            request->promise.set_value({{}, "Metal 4 compiler unavailable"});
            return future;
        }
        MTL4LibraryDescriptor* descriptor = [MTL4LibraryDescriptor new];
        request->descriptor = descriptor;
        descriptor.source = [[NSString alloc] initWithBytes:source.data() length:source.size() encoding:NSUTF8StringEncoding];
        descriptor.options = (__bridge MTLCompileOptions*)options;
        request->identity = Metal4CacheKey::Library(source, descriptor.options);
        if (!descriptor.source)
        {
            request->promise.set_value({{}, "Shader source is not valid UTF-8"});
            return future;
        }
        const std::string identity = request->identity.UTF8String ?: "";
        auto reuse = m_impl->libraries;
        bool tracked = false;
        if (reuse->Try(request->identity, identity, request->promise, OwnLibrary, tracked, "library-reuse", "library-join"))
            return future;
        // Explicitly selected local reproductions only: keep normal tracing
        // source-free, and never dump every shader during a compilation burst.
        if (const char* selected = std::getenv("CEMUX_METAL_TRACE_LIBRARY"); selected && !identity.empty() &&
            source.size() <= 1024 * 1024 && std::string_view(selected).find(identity) != std::string_view::npos)
        {
            if (const char* path = std::getenv("CEMUX_METAL_COMPILER_TRACE"))
            {
                static std::mutex sourceMutex;
                std::lock_guard lock(sourceMutex);
                if (FILE* file = std::fopen((std::string(path) + "." + identity + ".metal").c_str(), "wb"))
                {
                    std::fwrite(source.data(), 1, source.size(), file);
                    std::fclose(file);
                }
            }
        }
        request->profile.Start(MetalCompileProfile::Kind::LibraryRequest, identity);
        Metal4CompilerTrace("library-begin", identity);
        [m_impl->compiler newLibraryWithDescriptor:descriptor completionHandler:^(id<MTLLibrary> library, NSError* error) {
            @autoreleasepool
            {
                LibraryResult result;
                if (library)
                {
                    objc_setAssociatedObject(library, &Metal4CacheKey::libraryIdentity, request->identity, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                    result = OwnLibrary(library);
                }
                else
                    result.error = error.localizedDescription.UTF8String ?: "Metal 4 returned no shader library";
                Metal4CompilerTrace(library ? "library-end" : "library-error", identity);
                request->profile.Finish(library != nil);
                if (tracked) reuse->Complete(request->identity, identity, library, result);
                request->promise.set_value(std::move(result));
            }
        }];
    }
    return future;
}

namespace
{
MTL4LibraryFunctionDescriptor* FunctionDescriptor(id<MTLFunction> function, void* library, const char* name)
{
    if ((!function && !name) || !library)
        return nil;
    auto descriptor = [MTL4LibraryFunctionDescriptor new];
    descriptor.library = (__bridge id<MTLLibrary>)library;
    descriptor.name = name ? [NSString stringWithUTF8String:name] : function.name;
    // A missing entry point can trigger a system validation assertion before
    // the completion handler. Check names without creating an MTLFunction.
    if (!descriptor.name.length || ![descriptor.library.functionNames containsObject:descriptor.name])
        return nil;
    return descriptor;
}

template<typename OldDescriptor, typename NewDescriptor>
void CopyFragmentState(OldDescriptor* source, NewDescriptor* destination)
{
    destination.label = source.label;
    destination.rasterizationEnabled = source.rasterizationEnabled;
    destination.rasterSampleCount = source.rasterSampleCount;
    destination.alphaToCoverageState = source.alphaToCoverageEnabled ? MTL4AlphaToCoverageStateEnabled : MTL4AlphaToCoverageStateDisabled;
    destination.alphaToOneState = source.alphaToOneEnabled ? MTL4AlphaToOneStateEnabled : MTL4AlphaToOneStateDisabled;
    destination.maxVertexAmplificationCount = source.maxVertexAmplificationCount;
    destination.supportIndirectCommandBuffers = source.supportIndirectCommandBuffers ? MTL4IndirectCommandBufferSupportStateEnabled : MTL4IndirectCommandBufferSupportStateDisabled;
    for (NSUInteger i = 0; i < 8; ++i)
    {
        auto attachment = source.colorAttachments[i];
        auto target = destination.colorAttachments[i];
        target.pixelFormat = attachment.pixelFormat;
        target.blendingState = attachment.blendingEnabled ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
        target.sourceRGBBlendFactor = attachment.sourceRGBBlendFactor;
        target.destinationRGBBlendFactor = attachment.destinationRGBBlendFactor;
        target.rgbBlendOperation = attachment.rgbBlendOperation;
        target.sourceAlphaBlendFactor = attachment.sourceAlphaBlendFactor;
        target.destinationAlphaBlendFactor = attachment.destinationAlphaBlendFactor;
        target.alphaBlendOperation = attachment.alphaBlendOperation;
        target.writeMask = attachment.writeMask;
    }
    // Metal 4 render pipelines do not declare depth/stencil pixel formats.
    // These remain concrete formats on the render pass attachments.
}

struct PipelineRequest : std::enable_shared_from_this<PipelineRequest>
{
    id<MTL4Compiler> compiler;
    MTL4PipelineDescriptor* descriptor;
    std::shared_ptr<Metal4ArchiveCache> archives;
    std::shared_ptr<std::promise<Metal4Compiler::PipelineResult>> promise;
    std::shared_ptr<PipelineReuse> reuse;
    std::string key;
    MetalCompileProfile::Operation profile, compileProfile;

    void Publish(id<MTLRenderPipelineState> pipeline, NSError* error)
    {
        Metal4Compiler::PipelineResult result;
        if (pipeline)
            result = OwnPipeline(pipeline);
        else
            result.error = error.localizedDescription.UTF8String ?: "Metal 4 returned no render pipeline";
        profile.Finish(pipeline != nil);
        if (reuse) reuse->Complete([NSString stringWithUTF8String:key.c_str()], key, pipeline, result);
        promise->set_value(std::move(result));
    }
    void Compile()
    {
        auto lease = archives ? archives->Acquire(compiler, key) : Metal4ArchiveCache::Lease{compiler, {}};
        lease.descriptor = descriptor;
        compileProfile.Start(MetalCompileProfile::Kind::PipelineCompile, key,
            MetalCompileProfile::Native | (lease.batch ? MetalCompileProfile::Capture : 0));
        compileProfile.Relate(profile.ID(), lease.batch ? lease.batch->profileID : 0);
        auto self = shared_from_this();
        Metal4CompilerTrace("pipeline-begin", key, lease.batch != nullptr);
        if (lease.batch)
        {
            archives->CompileCapture(lease, [self, lease](id<MTLRenderPipelineState> pipeline, NSError* error) {
                Metal4CompilerTrace(pipeline ? "pipeline-end" : "pipeline-error", self->key, true);
                self->compileProfile.Finish(pipeline != nil);
                self->Publish(pipeline, error);
                self->archives->Complete(lease, pipeline != nil);
            });
            return;
        }
        auto task = [lease.compiler newRenderPipelineStateWithDescriptor:descriptor compilerTaskOptions:nil
            completionHandler:^(id<MTLRenderPipelineState> pipeline, NSError* error) {
                @autoreleasepool
                {
                    Metal4CompilerTrace(pipeline ? "pipeline-end" : "pipeline-error", self->key, lease.batch != nullptr);
                    self->compileProfile.Finish(pipeline != nil);
                    self->Publish(pipeline, error);
                    if (self->archives) self->archives->Complete(lease, pipeline != nil);
                }
            }];
        if (archives) archives->Register(lease, task);
    }
    void Start()
    {
        if (!archives) { Compile(); return; }
        auto self = shared_from_this();
        archives->LookupAsync(descriptor, key, [self](id<MTLRenderPipelineState> pipeline) {
            if (pipeline) self->Publish(pipeline, nil);
            else self->Compile();
        }, profile.ID());
    }
};
}

std::future<Metal4Compiler::PipelineResult> Metal4Compiler::CompileRenderPipelineAsync(
    void* descriptor, void* vertexOrObjectLibrary, void* fragmentLibrary, void* meshLibrary)
{
    return CompileRenderPipelineAsync(descriptor, vertexOrObjectLibrary, fragmentLibrary, meshLibrary, {});
}

std::future<Metal4Compiler::PipelineResult> Metal4Compiler::CompileRenderPipelineAsync(
    void* descriptor, void* vertexOrObjectLibrary, void* fragmentLibrary, void* meshLibrary, FunctionNames names)
{
    auto promise = std::make_shared<std::promise<PipelineResult>>();
    auto future = promise->get_future();
    @autoreleasepool
    {
        if (!IsAvailable() || !descriptor || !vertexOrObjectLibrary)
        {
            promise->set_value({{}, "Metal 4 pipeline is missing compiler, descriptor or vertex library"});
            return future;
        }
        id source = (__bridge id)descriptor;
        MTL4PipelineDescriptor* nativeDescriptor;
        bool missingStage = false;
        bool archiveEligible = false;
        if ([source isKindOfClass:[MTLMeshRenderPipelineDescriptor class]])
        {
            MTLMeshRenderPipelineDescriptor* old = source;
            auto native = [MTL4MeshRenderPipelineDescriptor new];
            CopyFragmentState(old, native);
            archiveEligible = native.rasterizationEnabled;
            native.objectFunctionDescriptor = FunctionDescriptor(old.objectFunction, vertexOrObjectLibrary, names.vertexOrObject);
            native.meshFunctionDescriptor = FunctionDescriptor(old.meshFunction, meshLibrary, names.mesh);
            native.fragmentFunctionDescriptor = FunctionDescriptor(old.fragmentFunction, fragmentLibrary, names.fragment);
            native.maxTotalThreadsPerObjectThreadgroup = old.maxTotalThreadsPerObjectThreadgroup;
            native.maxTotalThreadsPerMeshThreadgroup = old.maxTotalThreadsPerMeshThreadgroup;
            native.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth = old.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth;
            native.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = old.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth;
            native.payloadMemoryLength = old.payloadMemoryLength;
            native.maxTotalThreadgroupsPerMeshGrid = old.maxTotalThreadgroupsPerMeshGrid;
            missingStage = !native.objectFunctionDescriptor || !native.meshFunctionDescriptor || ((old.fragmentFunction || names.fragment) && !native.fragmentFunctionDescriptor);
            nativeDescriptor = native;
        }
        else if ([source isKindOfClass:[MTLRenderPipelineDescriptor class]])
        {
            MTLRenderPipelineDescriptor* old = source;
            auto native = [MTL4RenderPipelineDescriptor new];
            CopyFragmentState(old, native);
            archiveEligible = native.rasterizationEnabled;
            native.vertexFunctionDescriptor = FunctionDescriptor(old.vertexFunction, vertexOrObjectLibrary, names.vertexOrObject);
            native.fragmentFunctionDescriptor = FunctionDescriptor(old.fragmentFunction, fragmentLibrary, names.fragment);
            native.vertexDescriptor = old.vertexDescriptor;
            native.inputPrimitiveTopology = old.inputPrimitiveTopology;
            missingStage = !native.vertexFunctionDescriptor || ((old.fragmentFunction || names.fragment) && !native.fragmentFunctionDescriptor);
            nativeDescriptor = native;
        }
        else
        {
            promise->set_value({{}, "Unsupported Metal render pipeline descriptor"});
            return future;
        }
        if (missingStage)
        {
            promise->set_value({{}, "Metal 4 pipeline is missing a shader stage library or entry point"});
            return future;
        }
        auto request = std::make_shared<PipelineRequest>();
        request->compiler = m_impl->compiler;
        request->descriptor = nativeDescriptor;
        request->key = Metal4CacheKey::Pipeline(nativeDescriptor);
        request->promise = promise;
        bool tracked = false;
        if (m_impl->pipelines->Try([NSString stringWithUTF8String:request->key.c_str()], request->key,
            *promise, OwnPipeline, tracked, "pipeline-reuse", "pipeline-join"))
            return future;
        if (tracked) request->reuse = m_impl->pipelines;
        request->profile.Start(MetalCompileProfile::Kind::PipelineRequest, request->key);
        if (request->profile.ID())
        {
            auto profileLibrary = [&](MetalCompileProfile::Kind stage, MTL4FunctionDescriptor* function) {
                if (![function isKindOfClass:MTL4LibraryFunctionDescriptor.class]) return;
                auto library = static_cast<MTL4LibraryFunctionDescriptor*>(function).library;
                NSString* identity = objc_getAssociatedObject(library, &Metal4CacheKey::libraryIdentity);
                request->profile.LibraryIdentity(stage, identity.UTF8String ?: "");
            };
            if ([nativeDescriptor isKindOfClass:MTL4MeshRenderPipelineDescriptor.class])
            {
                auto mesh = static_cast<MTL4MeshRenderPipelineDescriptor*>(nativeDescriptor);
                profileLibrary(MetalCompileProfile::Kind::VertexLibrary, mesh.objectFunctionDescriptor);
                profileLibrary(MetalCompileProfile::Kind::FragmentLibrary, mesh.fragmentFunctionDescriptor);
                profileLibrary(MetalCompileProfile::Kind::MeshLibrary, mesh.meshFunctionDescriptor);
            }
            else
            {
                auto regular = static_cast<MTL4RenderPipelineDescriptor*>(nativeDescriptor);
                profileLibrary(MetalCompileProfile::Kind::VertexLibrary, regular.vertexFunctionDescriptor);
                profileLibrary(MetalCompileProfile::Kind::FragmentLibrary, regular.fragmentFunctionDescriptor);
            }
        }
        // Capturing vertex-only pipelines can fault in the system compiler's
        // function-key serialization. Keep these on the native base compiler;
        // their pipeline state and execution path remain unchanged.
        if (archiveEligible && !request->key.empty()) request->archives = m_impl->archives;
        request->Start();
    }
    return future;
}
