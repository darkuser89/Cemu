#include "MetalCommand.h"
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
template<class T> id Obj(T* value) { return (__bridge id)(void*)value; }
MTLSize NativeSize(MTL::Size v) { return MTLSizeMake(v.width, v.height, v.depth); }
MTLOrigin Origin(MTL::Origin v) { return MTLOriginMake(v.x, v.y, v.z); }
bool NeedsDepthPlaneCopy(MTLPixelFormat source, MTLPixelFormat target)
{
    auto depth32 = [](MTLPixelFormat format) {
        return format == MTLPixelFormatDepth32Float || format == MTLPixelFormatDepth32Float_Stencil8;
    };
    return (depth32(source) && target == MTLPixelFormatR32Float) ||
        (source == MTLPixelFormatR32Float && depth32(target)) ||
        (source == MTLPixelFormatDepth16Unorm && target == MTLPixelFormatR16Unorm) ||
        (source == MTLPixelFormatR16Unorm && target == MTLPixelFormatDepth16Unorm);
}
struct Slot;
struct CompletionOrder;
struct PassSample
{
    const char* type;
    size_t width, height;
};
struct PassTrace
{
    FILE* file;
    uint64_t frequency;
    uint32_t heapAttempts = 0;
    MTL4TimestampGranularity granularity;
    MTLRenderStages renderStage = MTLRenderStageFragment;
    std::mutex mutex;
    PassTrace(const char* path, id<MTLDevice> device)
        : file(std::fopen(path, "w")), frequency([device queryTimestampFrequency]),
          granularity(std::getenv("CEMUX_METAL_PASS_PRECISE") ? MTL4TimestampGranularityPrecise : MTL4TimestampGranularityRelaxed)
    {
        if (const char* stage = std::getenv("CEMUX_METAL_PASS_STAGE"))
        {
            if (std::strcmp(stage, "vertex") == 0) renderStage = MTLRenderStageVertex;
            else if (std::strcmp(stage, "object") == 0) renderStage = MTLRenderStageObject;
            else if (std::strcmp(stage, "mesh") == 0) renderStage = MTLRenderStageMesh;
        }
        if (file)
            std::fputs("submission,pass,type,width,height,render_stage,start_tick,end_tick,ticks_per_second,precise,valid,skipped_passes\n", file);
    }
    ~PassTrace() { if (file) std::fclose(file); }
    void Write(uint64_t ticket, const std::vector<PassSample>& samples, id<MTL4CounterHeap> heap, bool success, size_t skipped)
    {
        if (samples.empty() && !skipped) return;
        NSData* data = success && !samples.empty() ? [heap resolveCounterRange:NSMakeRange(0, samples.size() * 2)] : nil;
        const auto* entries = static_cast<const MTL4TimestampHeapEntry*>(data.bytes);
        const bool resolved = data && data.length == samples.size() * 2 * sizeof(MTL4TimestampHeapEntry);
        std::lock_guard lock(mutex);
        for (size_t i = 0; i < samples.size(); ++i)
        {
            uint64_t start = resolved ? entries[i * 2].timestamp : 0;
            uint64_t end = resolved ? entries[i * 2 + 1].timestamp : 0;
            const auto& sample = samples[i];
            std::fprintf(file, "%llu,%zu,%s,%zu,%zu,%lu,%llu,%llu,%llu,%d,%d,0\n",
                static_cast<unsigned long long>(ticket), i, sample.type, sample.width, sample.height,
                std::strcmp(sample.type, "render") == 0 ? static_cast<unsigned long>(renderStage) : 0ul,
                static_cast<unsigned long long>(start), static_cast<unsigned long long>(end),
                static_cast<unsigned long long>(frequency), granularity == MTL4TimestampGranularityPrecise,
                resolved && start && end >= start && frequency);
        }
        if (skipped)
            std::fprintf(file, "%llu,%zu,unprofiled,0,0,0,0,0,%llu,%d,0,%zu\n",
                static_cast<unsigned long long>(ticket), samples.size(), static_cast<unsigned long long>(frequency),
                granularity == MTL4TimestampGranularityPrecise, skipped);
        std::fflush(file);
    }
};
}
struct MetalSubmissionState
{
    id<MTLDevice> device;
    id<MTLCommandBuffer> legacy;
    id<MTL4CommandQueue> queue;
    id<MTLSharedEvent> event;
    NSMutableArray<id<MTLDrawable>>* drawables = [NSMutableArray new];
    std::shared_ptr<Slot> slot;
    uint64_t ticket = 0;
    bool native = false;
    bool batchUploads = true;
    bool serialSubmissions = false;
    bool reuseArgumentTables = true;
    std::shared_ptr<PassTrace> passTrace;
    std::vector<PassSample> passSamples;
    size_t skippedPassSamples = 0;
    std::shared_ptr<CompletionOrder> completionOrder;
    // Accessed only under CompletionOrder::mutex after commit.
    bool gpuFinished = false;
    NSError* feedbackError = nil;
    double feedbackStart = 0, feedbackEnd = 0;
    std::atomic_bool committed{false};
    std::atomic<MTL::CommandBufferStatus> status{MTL::CommandBufferStatusNotEnqueued};
    mutable std::mutex mutex;
    std::condition_variable condition;
    std::vector<std::function<void()>> callbacks;
    std::string error;
    double start = 0, end = 0;
    MetalSubmission::CopyStatistics copies;
};
namespace
{
struct CompletionOrder
{
    std::mutex mutex;
    std::deque<std::shared_ptr<MetalSubmissionState>> pending;
    bool draining = false;
};
struct Slot
{
    id<MTL4CommandBuffer> buffer;
    id<MTL4CommandAllocator> allocator;
    id<MTLResidencySet> residency;
    id<MTL4CounterHeap> counterHeap;
    NSMutableSet* resources = [NSMutableSet new];
    std::vector<id<MTLBuffer>> uploadPages;
    // Tables contain CPU-side bindings; draws snapshot them into the allocator.
    // Recycle only after the owning encoder ends, keeping active encoders distinct.
    std::vector<id<MTL4ArgumentTable>> freeArgumentTables;
    size_t page = 0, offset = 0;
    std::atomic_bool busy{false};
    std::shared_ptr<MetalSubmissionState> completion;
    void Keep(id resource)
    {
        if (!resource || [resources containsObject:resource]) return;
        [resources addObject:resource];
        if ([resource conformsToProtocol:@protocol(MTLAllocation)])
            [residency addAllocation:(id<MTLAllocation>)resource];
        // A view's identifier can refer to an allocation owned by its parent or
        // backing buffer. Keep that allocation resident for the same submission.
        if ([resource conformsToProtocol:@protocol(MTLTexture)])
        {
            id<MTLTexture> texture = resource;
            Keep(texture.parentTexture);
            Keep(texture.buffer);
        }
    }
    void Reset()
    {
        [allocator reset];
        [residency removeAllAllocations];
        [resources removeAllObjects];
        if (counterHeap) [counterHeap invalidateCounterRange:NSMakeRange(0, counterHeap.count)];
        page = offset = 0;
    }
    std::pair<id<MTLBuffer>, size_t> Upload(id<MTLDevice> device, const void* data, size_t length)
    {
        const size_t aligned = (length + 255) & ~size_t(255);
        while (page < uploadPages.size() && offset + aligned > uploadPages[page].length)
        {
            ++page;
            offset = 0;
        }
        if (page == uploadPages.size())
        {
            auto buffer = [device newBufferWithLength:std::max(size_t(65536), aligned) options:MTLResourceStorageModeShared];
            if (!buffer) throw std::runtime_error("Metal inline upload allocation failed");
            uploadPages.push_back(buffer);
        }
        auto buffer = uploadPages[page];
        const size_t position = offset;
        std::memcpy((char*)buffer.contents + position, data, length);
        offset += aligned;
        // The only caller binds this allocation immediately through Set*Buffer,
        // which establishes residency and submission ownership once.
        return {buffer, position};
    }
};
bool Finished(MTL::CommandBufferStatus status)
{
    return status == MTL::CommandBufferStatusCompleted || status == MTL::CommandBufferStatusError;
}
void Wait(const std::shared_ptr<MetalSubmissionState>& state)
{
    std::unique_lock lock(state->mutex);
    state->condition.wait(lock, [&] { return Finished(state->status.load(std::memory_order_acquire)); });
}
void Complete(const std::shared_ptr<MetalSubmissionState>& state, NSError* error, double start, double end)
{
    @autoreleasepool
    {
        // Feedback establishes GPU completion; resolve before making the slot
        // reusable. Profiling adds no explicit GPU wait and is opt-in.
        if (state->passTrace)
            state->passTrace->Write(state->ticket, state->passSamples, state->slot->counterHeap, error == nil, state->skippedPassSamples);
        std::vector<std::function<void()>> callbacks;
        {
            std::lock_guard lock(state->mutex);
            state->error = error ? (error.localizedDescription.UTF8String ?: "Metal GPU submission failed") : "";
            state->start = start;
            state->end = end;
            [state->drawables removeAllObjects];
            state->legacy = nil;
            if (state->slot)
            {
                // Idle slots may never be reused after a loading burst. A
                // residency set retains allocations until removals are committed.
                [state->slot->residency removeAllAllocations];
                [state->slot->residency commit];
                [state->slot->resources removeAllObjects];
                state->slot->busy.store(false, std::memory_order_release);
                state->slot.reset();
            }
            callbacks.swap(state->callbacks);
            state->status.store(error ? MTL::CommandBufferStatusError : MTL::CommandBufferStatusCompleted, std::memory_order_release);
        }
        state->condition.notify_all();
        for (auto& callback : callbacks) callback();
    }
}
void CompleteNative(const std::shared_ptr<MetalSubmissionState>& state, id<MTL4CommitFeedback> feedback)
{
    auto order = state->completionOrder;
    std::unique_lock lock(order->mutex);
    state->feedbackError = feedback.error;
    state->feedbackStart = feedback.GPUStartTime;
    state->feedbackEnd = feedback.GPUEndTime;
    state->gpuFinished = true;
    if (order->draining) return;
    order->draining = true;
    // GPU feedback may arrive out of order, especially for empty buffers.
    // Retire a completed prefix so allocator syncpoints and waiting for the
    // last submission still cover all preceding work, without GPU event stalls.
    while (!order->pending.empty() && order->pending.front()->gpuFinished)
    {
        auto next = std::move(order->pending.front());
        order->pending.pop_front();
        lock.unlock();
        Complete(next, next->feedbackError, next->feedbackStart, next->feedbackEnd);
        lock.lock();
    }
    order->draining = false;
}
}

struct MetalCommandQueue::Impl
{
    id<MTLDevice> device;
    id<MTLCommandQueue> legacy;
    id<MTL4CommandQueue> native;
    id<MTLSharedEvent> event;
    uint64_t ticket = 0;
    std::vector<std::shared_ptr<Slot>> slots;
    std::shared_ptr<MetalSubmissionState> last;
    bool batchUploads = true;
    bool serialSubmissions = false;
    bool reuseArgumentTables = true;
    std::shared_ptr<PassTrace> passTrace;
    std::shared_ptr<CompletionOrder> completionOrder = std::make_shared<CompletionOrder>();
};
MetalCommandQueue::MetalCommandQueue(MTL::Device* device, bool preferNative) : m_impl(std::make_unique<Impl>())
{
    @autoreleasepool
    {
        m_impl->device = Obj(device);
        // Diagnostic A/B switch; one executable retains the conservative path.
        m_impl->batchUploads = std::getenv("CEMUX_METAL_SERIAL_UPLOADS") == nullptr;
        m_impl->serialSubmissions = std::getenv("CEMUX_METAL_SERIAL_SUBMISSIONS") != nullptr;
        m_impl->reuseArgumentTables = std::getenv("CEMUX_METAL_FRESH_ARGUMENT_TABLES") == nullptr;
        if (preferNative && [m_impl->device supportsFamily:MTLGPUFamilyMetal4])
            m_impl->native = [m_impl->device newMTL4CommandQueue];
        if (!m_impl->native) m_impl->legacy = [m_impl->device newCommandQueue];
        if (!m_impl->native || m_impl->serialSubmissions)
            m_impl->event = [m_impl->device newSharedEvent];
        if ((!m_impl->native && !m_impl->legacy) ||
            ((!m_impl->native || m_impl->serialSubmissions) && !m_impl->event))
            throw std::runtime_error("Metal command queue creation failed");
        if (m_impl->native)
            if (const char* path = std::getenv("CEMUX_METAL_PASS_TRACE"))
            {
                auto trace = std::make_shared<PassTrace>(path, m_impl->device);
                if (trace->file && trace->frequency) m_impl->passTrace = std::move(trace);
            }
    }
}
MetalCommandQueue::~MetalCommandQueue()
{
    if (m_impl->last && m_impl->last->committed) Wait(m_impl->last);
    for (auto& slot : m_impl->slots)
    {
        if (slot->completion && slot->completion->committed) Wait(slot->completion);
        // Discarding an uncommitted submission must not create an ownership cycle.
        if (slot->completion) slot->completion->slot.reset();
    }
}
bool MetalCommandQueue::IsNative() const { return m_impl->native != nil; }
MetalSubmission* MetalCommandQueue::NewSubmission()
{
    @autoreleasepool
    {
        if (m_impl->last && !m_impl->last->committed)
            throw std::logic_error("Previous Metal submission has not been committed");
        auto state = std::make_shared<MetalSubmissionState>();
        state->device = m_impl->device;
        state->event = m_impl->event;
        state->native = IsNative();
        state->batchUploads = m_impl->batchUploads;
        state->serialSubmissions = m_impl->serialSubmissions;
        state->reuseArgumentTables = m_impl->reuseArgumentTables;
        state->passTrace = m_impl->passTrace;
        state->completionOrder = m_impl->completionOrder;
        state->ticket = ++m_impl->ticket;
        if (state->native)
        {
            std::shared_ptr<Slot> slot;
            for (auto& candidate : m_impl->slots)
                if (!candidate->busy.load(std::memory_order_acquire)) { slot = candidate; break; }
            if (!slot && m_impl->slots.size() >= 32)
            {
                slot = m_impl->slots.front();
                Wait(slot->completion);
            }
            if (!slot)
            {
                slot = std::make_shared<Slot>();
                slot->buffer = [m_impl->device newCommandBuffer];
                slot->allocator = [m_impl->device newCommandAllocator];
                NSError* error = nil;
                slot->residency = [m_impl->device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
                if (!slot->buffer || !slot->allocator || !slot->residency)
                    throw std::runtime_error("Metal command allocator creation failed");
                // Diagnostic heaps are bounded independently of in-flight work.
                // Unprofiled slots continue normally if the budget is exhausted.
                if (state->passTrace && state->passTrace->heapAttempts++ < 8)
                {
                    auto descriptor = [MTL4CounterHeapDescriptor new];
                    descriptor.type = MTL4CounterHeapTypeTimestamp;
                    descriptor.count = 2048;
                    slot->counterHeap = [m_impl->device newCounterHeapWithDescriptor:descriptor error:&error];
                }
                m_impl->slots.push_back(slot);
            }
            slot->Reset();
            slot->busy.store(true, std::memory_order_release);
            slot->completion = state;
            state->slot = slot;
            state->queue = m_impl->native;
            if (state->serialSubmissions && state->ticket > 1)
                [state->queue waitForEvent:state->event value:state->ticket - 1];
            [slot->buffer beginCommandBufferWithAllocator:slot->allocator];
        }
        else
        {
            state->legacy = [m_impl->legacy commandBuffer];
            if (state->ticket > 1) [state->legacy encodeWaitForEvent:state->event value:state->ticket - 1];
        }
        m_impl->last = state;
        return new MetalSubmission(std::move(state));
    }
}
MetalSubmission::MetalSubmission(std::shared_ptr<MetalSubmissionState> state) : m_state(std::move(state)) {}
MetalSubmission::~MetalSubmission() = default;
MetalSubmission* MetalSubmission::retain() { m_references.fetch_add(1, std::memory_order_relaxed); return this; }
void MetalSubmission::release() { if (m_references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this; }
bool MetalSubmission::IsNative() const { return m_state->native; }
MTL::Device* MetalSubmission::device() const { return (MTL::Device*)(__bridge void*)m_state->device; }
MTL::CommandBufferStatus MetalSubmission::status() const { return m_state->status.load(std::memory_order_acquire); }
void MetalSubmission::waitUntilCompleted()
{
    if (!m_state->committed.load(std::memory_order_acquire))
        throw std::logic_error("Cannot wait for an uncommitted Metal submission");
    Wait(m_state);
}
std::string MetalSubmission::Error() const { std::lock_guard lock(m_state->mutex); return m_state->error; }
double MetalSubmission::GPUStartTime() const { std::lock_guard lock(m_state->mutex); return m_state->start; }
double MetalSubmission::GPUEndTime() const { std::lock_guard lock(m_state->mutex); return m_state->end; }
uint64_t MetalSubmission::Ticket() const { return m_state->ticket; }
MetalSubmission::CopyStatistics MetalSubmission::GetCopyStatistics() const { return m_state->copies; }
void MetalSubmission::addCompletedHandler(std::function<void()> handler)
{
    {
        std::lock_guard lock(m_state->mutex);
        if (!Finished(status())) { m_state->callbacks.push_back(std::move(handler)); return; }
    }
    handler();
}
void MetalSubmission::waitForDrawable(CA::MetalDrawable* drawable)
{
    if (IsNative()) { m_state->slot->Keep(Obj(drawable)); [m_state->queue waitForDrawable:Obj(drawable)]; }
}
void MetalSubmission::presentDrawable(CA::MetalDrawable* drawable)
{
    if (IsNative()) [m_state->drawables addObject:Obj(drawable)];
    else [m_state->legacy presentDrawable:Obj(drawable)];
}
void MetalSubmission::commit()
{
    if (m_state->committed) return;
    auto state = m_state;
    state->committed = true;
    state->status.store(MTL::CommandBufferStatusCommitted, std::memory_order_release);
    if (IsNative())
    {
        auto slot = state->slot;
        NSArray<id<MTLDrawable>>* drawables = [state->drawables copy];
        [slot->residency commit];
        [slot->buffer useResidencySet:slot->residency];
        [slot->buffer endCommandBuffer];
        MTL4CommitOptions* options = [MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) { CompleteNative(state, feedback); }];
        id<MTL4CommandBuffer> buffers[] = {slot->buffer};
        {
            std::lock_guard lock(state->completionOrder->mutex);
            state->completionOrder->pending.push_back(state);
        }
        [state->queue commit:buffers count:1 options:options];
        // Every encoder retains its explicit same-queue consumer barrier. The
        // per-buffer event pair only duplicated those dependencies; keep it as
        // an opt-in comparison path, not an extra GPU-wide synchronization point.
        if (state->serialSubmissions)
            [state->queue signalEvent:state->event value:state->ticket];
        for (id<MTLDrawable> drawable in drawables) { [state->queue signalDrawable:drawable]; [drawable present]; }
    }
    else
    {
        [state->legacy encodeSignalEvent:state->event value:state->ticket];
        [state->legacy addCompletedHandler:^(id<MTLCommandBuffer> buffer) { Complete(state, buffer.error, buffer.GPUStartTime, buffer.GPUEndTime); }];
        [state->legacy commit];
    }
}

struct MetalEncoder::Impl
{
    std::shared_ptr<MetalSubmissionState> state;
    id encoder;
    bool blit = false;
    size_t renderWidth = 0, renderHeight = 0;
    id<MTLBuffer> uploadSource;
    id<MTLBuffer> uploadTarget;
    size_t uploadEnd = 0;
    id<MTL4ArgumentTable> tables[4];
    uint32_t bufferBindings[4]{}, textureBindings[4]{}, samplerBindings[4]{};
    uint64_t bases[4][31]{};
    size_t traceIndex = std::numeric_limits<size_t>::max();
    void TraceTimestamp(bool end)
    {
        if (traceIndex == std::numeric_limits<size_t>::max()) return;
        const size_t index = traceIndex * 2 + (end ? 1 : 0);
        auto trace = state->passTrace;
        if ([encoder conformsToProtocol:@protocol(MTL4RenderCommandEncoder)])
            [(id<MTL4RenderCommandEncoder>)encoder writeTimestampWithGranularity:trace->granularity
                afterStage:trace->renderStage
                intoHeap:state->slot->counterHeap atIndex:index];
        else
            [(id<MTL4ComputeCommandEncoder>)encoder writeTimestampWithGranularity:trace->granularity
                intoHeap:state->slot->counterHeap atIndex:index];
    }
    void BeginTrace(const char* type, size_t width = 0, size_t height = 0)
    {
        if (!state->passTrace) return;
        if (!state->slot->counterHeap || state->passSamples.size() * 2 + 2 > state->slot->counterHeap.count)
        {
            ++state->skippedPassSamples;
            return;
        }
        traceIndex = state->passSamples.size();
        state->passSamples.push_back({type, width, height});
        TraceTimestamp(false);
    }
    void Keep(id object) { if (state->native) state->slot->Keep(object); }
    id<MTL4ArgumentTable> Table(size_t stage)
    {
        if (!tables[stage])
        {
            auto& available = state->slot->freeArgumentTables;
            if (state->reuseArgumentTables && !available.empty())
            {
                tables[stage] = std::move(available.back());
                available.pop_back();
            }
            else
            {
                auto descriptor = [MTL4ArgumentTableDescriptor new];
                descriptor.maxBufferBindCount = 31;
                descriptor.maxTextureBindCount = 31;
                descriptor.maxSamplerStateBindCount = 16;
                descriptor.initializeBindings = YES;
                NSError* error = nil;
                tables[stage] = [state->device newArgumentTableWithDescriptor:descriptor error:&error];
                if (!tables[stage]) throw std::runtime_error("Metal argument table creation failed");
            }
            Keep(tables[stage]);
            const MTLRenderStages stages[] = {MTLRenderStageVertex, MTLRenderStageObject, MTLRenderStageMesh, MTLRenderStageFragment};
            [(id<MTL4RenderCommandEncoder>)encoder setArgumentTable:tables[stage] atStages:stages[stage]];
        }
        return tables[stage];
    }
    void RecycleTables()
    {
        if (!state->native || !state->reuseArgumentTables) return;
        auto& available = state->slot->freeArgumentTables;
        for (size_t stage = 0; stage < 4; ++stage)
        {
            auto table = tables[stage];
            if (!table || available.size() >= 4) continue;
            // Match initializeBindings=YES for the next encoder, including slots
            // it never sets. Shader resources themselves remain held until GPU end.
            for (auto mask = bufferBindings[stage]; mask; mask &= mask - 1)
                [table setAddress:0 atIndex:std::countr_zero(mask)];
            for (auto mask = textureBindings[stage]; mask; mask &= mask - 1)
                [table setTexture:MTLResourceID{0} atIndex:std::countr_zero(mask)];
            for (auto mask = samplerBindings[stage]; mask; mask &= mask - 1)
                [table setSamplerState:MTLResourceID{0} atIndex:std::countr_zero(mask)];
            available.push_back(table);
            tables[stage] = nil;
        }
    }
    void CopyBarrier()
    {
        uploadSource = nil;
        uploadTarget = nil;
        if (state->native) [(id<MTL4ComputeCommandEncoder>)encoder barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
    }
    void BufferCopyBarrier(id<MTLBuffer> source, id<MTLBuffer> target, size_t offset, size_t length)
    {
        ++state->copies.bufferCopies;
        if (!state->native) return;
        const bool validEnd = length <= std::numeric_limits<size_t>::max() - offset;
        if (validEnd && source == uploadSource && target == uploadTarget && offset >= uploadEnd)
        {
            uploadEnd = offset + length;
            ++state->copies.elidedUploadBarriers;
            return;
        }
        CopyBarrier();
        // Standalone Shared and Private allocations cannot alias. A run of
        // uploads from the same source into increasing, disjoint target ranges
        // has neither read-after-write nor write-after-write dependencies.
        // Heap allocations, buffer chains and all texture copies stay ordered.
        if (state->batchUploads && blit && validEnd && source.storageMode == MTLStorageModeShared &&
            target.storageMode == MTLStorageModePrivate && !source.heap && !target.heap)
        {
            uploadSource = source;
            uploadTarget = target;
            uploadEnd = offset + length;
        }
    }
};
MetalEncoder::MetalEncoder(std::unique_ptr<Impl> impl) : m_impl(std::move(impl)) {}
MetalEncoder::~MetalEncoder() = default;
void MetalEncoder::release() { delete this; }
void MetalEncoder::endEncoding()
{
    m_impl->TraceTimestamp(true);
    [(id<MTL4CommandEncoder>)m_impl->encoder endEncoding];
    m_impl->RecycleTables();
}
void MetalEncoder::setLabel(NS::String* label)
{
    if (m_impl->state->native) [(id<MTL4CommandEncoder>)m_impl->encoder insertDebugSignpost:Obj(label)];
    else [(id<MTLCommandEncoder>)m_impl->encoder setLabel:Obj(label)];
}
MetalEncoder* MetalSubmission::blitCommandEncoder()
{
    auto impl = std::make_unique<MetalEncoder::Impl>(); impl->state = m_state; impl->blit = true;
    if (IsNative())
    {
        impl->encoder = [m_state->slot->buffer computeCommandEncoder];
        [(id<MTL4ComputeCommandEncoder>)impl->encoder barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
        impl->BeginTrace("blit");
    }
    else impl->encoder = [m_state->legacy blitCommandEncoder];
    return new MetalEncoder(std::move(impl));
}
MetalEncoder* MetalSubmission::computeCommandEncoder()
{
    auto impl = std::make_unique<MetalEncoder::Impl>(); impl->state = m_state;
    if (IsNative())
    {
        impl->encoder = [m_state->slot->buffer computeCommandEncoder];
        [(id<MTL4ComputeCommandEncoder>)impl->encoder barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
        impl->BeginTrace("compute");
    }
    else impl->encoder = [m_state->legacy computeCommandEncoder];
    return new MetalEncoder(std::move(impl));
}
MetalEncoder* MetalSubmission::renderCommandEncoder(MTL::RenderPassDescriptor* descriptor)
{
    auto impl = std::make_unique<MetalEncoder::Impl>(); impl->state = m_state;
    MTLRenderPassDescriptor* source = Obj(descriptor);
    // Metal requires scissors to fit the physical pass, which may retain a
    // smaller attachment when guest framebuffers are merged into one encoder.
    impl->renderWidth = source.renderTargetWidth ? source.renderTargetWidth : NSUIntegerMax;
    impl->renderHeight = source.renderTargetHeight ? source.renderTargetHeight : NSUIntegerMax;
    auto includeAttachment = [&](MTLRenderPassAttachmentDescriptor* attachment)
    {
        if (id<MTLTexture> texture = attachment.texture)
        {
            impl->renderWidth = std::min(impl->renderWidth, std::max(size_t(1), texture.width >> attachment.level));
            impl->renderHeight = std::min(impl->renderHeight, std::max(size_t(1), texture.height >> attachment.level));
        }
    };
    for (size_t i = 0; i < 8; ++i) includeAttachment(source.colorAttachments[i]);
    includeAttachment(source.depthAttachment);
    includeAttachment(source.stencilAttachment);
    if (IsNative())
    {
        auto target = [MTL4RenderPassDescriptor new];
        for (size_t i = 0; i < 8; ++i)
        {
            target.colorAttachments[i] = source.colorAttachments[i];
            impl->Keep(source.colorAttachments[i].texture);
            impl->Keep(source.colorAttachments[i].resolveTexture);
        }
        target.depthAttachment = source.depthAttachment;
        target.stencilAttachment = source.stencilAttachment;
        target.visibilityResultBuffer = source.visibilityResultBuffer;
        target.renderTargetArrayLength = source.renderTargetArrayLength;
        target.renderTargetWidth = source.renderTargetWidth;
        target.renderTargetHeight = source.renderTargetHeight;
        target.defaultRasterSampleCount = source.defaultRasterSampleCount;
        target.visibilityResultType = source.visibilityResultType;
        target.imageblockSampleLength = source.imageblockSampleLength;
        target.threadgroupMemoryLength = source.threadgroupMemoryLength;
        target.tileWidth = source.tileWidth;
        target.tileHeight = source.tileHeight;
        target.rasterizationRateMap = source.rasterizationRateMap;
        impl->Keep(source.rasterizationRateMap);
        const NSUInteger sampleCount = [source getSamplePositions:nullptr count:0];
        if (sampleCount)
        {
            std::vector<MTLSamplePosition> positions(sampleCount);
            [source getSamplePositions:positions.data() count:sampleCount];
            [target setSamplePositions:positions.data() count:sampleCount];
        }
        impl->Keep(source.depthAttachment.texture);
        impl->Keep(source.depthAttachment.resolveTexture);
        impl->Keep(source.stencilAttachment.texture);
        impl->Keep(source.stencilAttachment.resolveTexture);
        impl->Keep(source.visibilityResultBuffer);
        impl->encoder = [m_state->slot->buffer renderCommandEncoderWithDescriptor:target];
        [(id<MTL4RenderCommandEncoder>)impl->encoder barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll visibilityOptions:MTL4VisibilityOptionDevice];
        if (m_state->passTrace)
        {
            id<MTLTexture> output = source.depthAttachment.texture;
            for (size_t i = 0; i < 8; ++i)
                if (source.colorAttachments[i].texture) { output = source.colorAttachments[i].texture; break; }
            impl->BeginTrace("render", output.width, output.height);
        }
    }
    else impl->encoder = [m_state->legacy renderCommandEncoderWithDescriptor:source];
    return new MetalEncoder(std::move(impl));
}
#define RENDER ((id<MTL4RenderCommandEncoder>)m_impl->encoder)
void MetalEncoder::setRenderPipelineState(MTL::RenderPipelineState* v) { m_impl->Keep(Obj(v)); [RENDER setRenderPipelineState:Obj(v)]; }
void MetalEncoder::setDepthStencilState(MTL::DepthStencilState* v) { m_impl->Keep(Obj(v)); [RENDER setDepthStencilState:Obj(v)]; }
void MetalEncoder::setCullMode(MTL::CullMode v) { [RENDER setCullMode:(MTLCullMode)v]; }
void MetalEncoder::setFrontFacingWinding(MTL::Winding v) { [RENDER setFrontFacingWinding:(MTLWinding)v]; }
void MetalEncoder::setDepthClipMode(MTL::DepthClipMode v) { [RENDER setDepthClipMode:(MTLDepthClipMode)v]; }
void MetalEncoder::setDepthBias(float a,float b,float c) { [RENDER setDepthBias:a slopeScale:b clamp:c]; }
void MetalEncoder::setBlendColor(float r,float g,float b,float a) { [RENDER setBlendColorRed:r green:g blue:b alpha:a]; }
void MetalEncoder::setViewport(MTL::Viewport v) { [RENDER setViewport:MTLViewport{v.originX,v.originY,v.width,v.height,v.znear,v.zfar}]; }
void MetalEncoder::setScissorRect(MTL::ScissorRect r)
{
    r.x = std::min(r.x, m_impl->renderWidth);
    r.y = std::min(r.y, m_impl->renderHeight);
    r.width = std::min(r.width, m_impl->renderWidth - r.x);
    r.height = std::min(r.height, m_impl->renderHeight - r.y);
    [RENDER setScissorRect:MTLScissorRect{r.x,r.y,r.width,r.height}];
}
void MetalEncoder::setStencilReferenceValues(uint32_t f,uint32_t b) { [RENDER setStencilFrontReferenceValue:f backReferenceValue:b]; }
void MetalEncoder::setVisibilityResultMode(MTL::VisibilityResultMode mode,size_t offset) { [RENDER setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:offset]; }
#define STAGE(Name, Index) \
void MetalEncoder::set##Name##Buffer(MTL::Buffer* b,size_t offset,size_t index) { \
 if (m_impl->state->native) { id<MTLBuffer> buffer=Obj(b);m_impl->Keep(buffer);m_impl->bufferBindings[Index]|=1u<<index;const auto address=buffer.gpuAddress;m_impl->bases[Index][index]=address;[m_impl->Table(Index) setAddress:buffer ? address+offset : 0 atIndex:index]; } \
 else [(id<MTLRenderCommandEncoder>)m_impl->encoder set##Name##Buffer:Obj(b) offset:offset atIndex:index]; } \
void MetalEncoder::set##Name##BufferOffset(size_t offset,size_t index) { \
 if(m_impl->state->native) { m_impl->bufferBindings[Index]|=1u<<index;[m_impl->Table(Index) setAddress:m_impl->bases[Index][index]+offset atIndex:index]; } \
 else [(id<MTLRenderCommandEncoder>)m_impl->encoder set##Name##BufferOffset:offset atIndex:index]; } \
void MetalEncoder::set##Name##Bytes(const void* data,size_t length,size_t index) { \
 if(m_impl->state->native) { auto allocation=m_impl->state->slot->Upload(m_impl->state->device,data,length);set##Name##Buffer((MTL::Buffer*)(__bridge void*)allocation.first,allocation.second,index); } \
 else [(id<MTLRenderCommandEncoder>)m_impl->encoder set##Name##Bytes:data length:length atIndex:index]; } \
void MetalEncoder::set##Name##Texture(MTL::Texture* t,size_t index) { \
 if(m_impl->state->native) { id<MTLTexture> texture=Obj(t);m_impl->Keep(texture);m_impl->textureBindings[Index]|=1u<<index;[m_impl->Table(Index) setTexture:texture.gpuResourceID atIndex:index]; } \
 else [(id<MTLRenderCommandEncoder>)m_impl->encoder set##Name##Texture:Obj(t) atIndex:index]; } \
void MetalEncoder::set##Name##SamplerState(MTL::SamplerState* s,size_t index) { \
 if(m_impl->state->native) { id<MTLSamplerState> sampler=Obj(s);m_impl->Keep(sampler);m_impl->samplerBindings[Index]|=1u<<index;[m_impl->Table(Index) setSamplerState:sampler.gpuResourceID atIndex:index]; } \
 else [(id<MTLRenderCommandEncoder>)m_impl->encoder set##Name##SamplerState:Obj(s) atIndex:index]; }
STAGE(Vertex,0)
STAGE(Object,1)
STAGE(Mesh,2)
STAGE(Fragment,3)
#undef STAGE
void MetalEncoder::drawPrimitives(MTL::PrimitiveType type,size_t start,size_t count,size_t instances,size_t baseInstance)
{ [RENDER drawPrimitives:(MTLPrimitiveType)type vertexStart:start vertexCount:count instanceCount:instances baseInstance:baseInstance]; }
void MetalEncoder::drawIndexedPrimitives(MTL::PrimitiveType type,size_t count,MTL::IndexType format,MTL::Buffer* buffer,size_t offset,size_t instances,intptr_t baseVertex,size_t baseInstance)
{
    id<MTLBuffer> indices=Obj(buffer);m_impl->Keep(indices);
    if(m_impl->state->native)
        [RENDER drawIndexedPrimitives:(MTLPrimitiveType)type indexCount:count indexType:(MTLIndexType)format indexBuffer:indices.gpuAddress+offset indexBufferLength:indices.length-offset instanceCount:instances baseVertex:baseVertex baseInstance:baseInstance];
    else [(id<MTLRenderCommandEncoder>)m_impl->encoder drawIndexedPrimitives:(MTLPrimitiveType)type indexCount:count indexType:(MTLIndexType)format indexBuffer:indices indexBufferOffset:offset instanceCount:instances baseVertex:baseVertex baseInstance:baseInstance];
}
void MetalEncoder::drawMeshThreadgroups(MTL::Size groups,MTL::Size objects,MTL::Size meshes)
{ [RENDER drawMeshThreadgroups:NativeSize(groups) threadsPerObjectThreadgroup:NativeSize(objects) threadsPerMeshThreadgroup:NativeSize(meshes)]; }
void MetalEncoder::memoryBarrier(const MTL::Resource* const* resources,size_t count,MTL::RenderStages after,MTL::RenderStages before)
{
    if(m_impl->state->native) [RENDER barrierAfterEncoderStages:(MTLStages)after beforeEncoderStages:(MTLStages)before visibilityOptions:MTL4VisibilityOptionDevice];
    else ((MTL::RenderCommandEncoder*)(__bridge void*)m_impl->encoder)->memoryBarrier(resources, count, after, before);
}
#undef RENDER
#define BLIT ((id<MTL4ComputeCommandEncoder>)m_impl->encoder)
// Copy selectors are shared with the legacy blit encoder; the native path uses
// the compute encoder and explicit dependencies rather than implicit tracking.
void MetalEncoder::copyFromBuffer(MTL::Buffer* src,size_t so,MTL::Buffer* dst,size_t d,size_t length)
{ m_impl->Keep(Obj(src));m_impl->Keep(Obj(dst));m_impl->BufferCopyBarrier(Obj(src),Obj(dst),d,length);[BLIT copyFromBuffer:Obj(src) sourceOffset:so toBuffer:Obj(dst) destinationOffset:d size:length]; }
void MetalEncoder::copyFromBuffer(MTL::Buffer* src,size_t offset,size_t row,size_t image,MTL::Size size,MTL::Texture* dst,size_t slice,size_t level,MTL::Origin origin,MTL::BlitOption options)
{ m_impl->Keep(Obj(src));m_impl->Keep(Obj(dst));m_impl->CopyBarrier();[BLIT copyFromBuffer:Obj(src) sourceOffset:offset sourceBytesPerRow:row sourceBytesPerImage:image sourceSize:NativeSize(size) toTexture:Obj(dst) destinationSlice:slice destinationLevel:level destinationOrigin:Origin(origin) options:(MTLBlitOption)options]; }
void MetalEncoder::copyFromTexture(MTL::Texture* src,size_t slice,size_t level,MTL::Origin origin,MTL::Size size,MTL::Buffer* dst,size_t offset,size_t row,size_t image,MTL::BlitOption options)
{ m_impl->Keep(Obj(src));m_impl->Keep(Obj(dst));m_impl->CopyBarrier();[BLIT copyFromTexture:Obj(src) sourceSlice:slice sourceLevel:level sourceOrigin:Origin(origin) sourceSize:NativeSize(size) toBuffer:Obj(dst) destinationOffset:offset destinationBytesPerRow:row destinationBytesPerImage:image options:(MTLBlitOption)options]; }
void MetalEncoder::copyFromTexture(MTL::Texture* src,size_t ss,size_t sl,MTL::Origin so,MTL::Size size,MTL::Texture* dst,size_t ds,size_t dl,MTL::Origin d)
{
    id<MTLTexture> source = Obj(src), target = Obj(dst);
    if (NeedsDepthPlaneCopy(source.pixelFormat, target.pixelFormat))
    {
        // A combined depth/stencil texture cannot be blitted to a color texture.
        // Copy only the matching depth plane through GPU-private memory, without
        // float conversion, a CPU readback or modifying the stencil plane.
        size_t bytesPerPixel = source.pixelFormat == MTLPixelFormatDepth16Unorm || source.pixelFormat == MTLPixelFormatR16Unorm ? 2 : 4;
        size_t rowBytes = (size.width * bytesPerPixel + 255) & ~size_t(255);
        size_t imageBytes = rowBytes * size.height;
        id<MTLBuffer> intermediate = [source.device newBufferWithLength:imageBytes * size.depth options:MTLResourceStorageModePrivate];
        if (!intermediate)
            throw std::runtime_error("Unable to allocate Metal depth plane copy buffer");
        auto* buffer = (MTL::Buffer*)(__bridge void*)intermediate;
        auto sourceOptions = source.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 ? MTL::BlitOptionDepthFromDepthStencil : MTL::BlitOptionNone;
        auto targetOptions = target.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 ? MTL::BlitOptionDepthFromDepthStencil : MTL::BlitOptionNone;
        copyFromTexture(src, ss, sl, so, size, buffer, 0, rowBytes, imageBytes, sourceOptions);
        copyFromBuffer(buffer, 0, rowBytes, imageBytes, size, dst, ds, dl, d, targetOptions);
        return;
    }
    m_impl->Keep(source);m_impl->Keep(target);m_impl->CopyBarrier();
    [BLIT copyFromTexture:source sourceSlice:ss sourceLevel:sl sourceOrigin:Origin(so) sourceSize:NativeSize(size) toTexture:target destinationSlice:ds destinationLevel:dl destinationOrigin:Origin(d)];
}
void MetalEncoder::copyFromTexture(MTL::Texture* src,size_t ss,size_t sl,MTL::Texture* dst,size_t ds,size_t dl,size_t slices,size_t levels)
{
    id<MTLTexture> source = Obj(src), target = Obj(dst);
    if (NeedsDepthPlaneCopy(source.pixelFormat, target.pixelFormat))
    {
        for (size_t level = 0; level < levels; ++level)
        {
            MTL::Size size{std::max(size_t(1), source.width >> (sl + level)),
                std::max(size_t(1), source.height >> (sl + level)),
                std::max(size_t(1), source.depth >> (sl + level))};
            for (size_t slice = 0; slice < slices; ++slice)
                copyFromTexture(src, ss + slice, sl + level, {0, 0, 0}, size, dst, ds + slice, dl + level, {0, 0, 0});
        }
        return;
    }
    m_impl->Keep(source);m_impl->Keep(target);m_impl->CopyBarrier();
    [BLIT copyFromTexture:source sourceSlice:ss sourceLevel:sl toTexture:target destinationSlice:ds destinationLevel:dl sliceCount:slices levelCount:levels];
}
#undef BLIT
