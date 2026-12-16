#pragma once

// Internal ObjC++ interface; SDK types stay out of renderer C++ translation units.
#include "Metal4Compiler.h"
#import <Metal/Metal.h>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <vector>
#include <functional>

// Optional request tracing for system compiler failures; no shader sources.
void Metal4CompilerTrace(const char* operation, const std::string& key, bool capture = false);

class Metal4ArchiveCache : public std::enable_shared_from_this<Metal4ArchiveCache>
{
public:
    struct Batch
    {
        id<MTL4Compiler> compiler;
        id<MTL4PipelineDataSetSerializer> serializer;
        uint32_t submitted = 0;
        uint32_t pending = 0;
        uint32_t registered = 0;
        std::vector<id<MTL4CompilerTask>> tasks;
        std::vector<std::string> keys;
        bool sealed = false;
        bool queued = false;
        uint64_t profileID = 0;
    };
    struct Lease
    {
        id<MTL4Compiler> compiler;
        std::shared_ptr<Batch> batch;
        bool tracked = false;
        MTL4PipelineDescriptor* descriptor = nil;
        std::string key;
    };
    Metal4ArchiveCache(id<MTLDevice> device, const Metal4Compiler::CacheOptions& options);
    void LookupAsync(MTL4PipelineDescriptor* descriptor, const std::string& key,
        std::function<void(id<MTLRenderPipelineState>)> completion, uint64_t profileParent = 0);
    Lease Acquire(id<MTL4Compiler> fallback, const std::string& key);
    void Register(const Lease& lease, id<MTL4CompilerTask> task);
    void CompileCapture(const Lease& lease,
        std::function<void(id<MTLRenderPipelineState>, NSError*)> completion);
    void Complete(const Lease& lease, bool success);
    void Flush();
    Metal4Compiler::CacheStatistics Statistics() const;

private:
    struct Loaded
    {
        std::filesystem::path path;
        id<MTL4Archive> archive;
        std::shared_ptr<const std::vector<std::string>> keys;
    };
    struct File
    {
        std::filesystem::path path;
        uint64_t size;
        std::filesystem::file_time_type modified;
    };
    id<MTLDevice> m_device;
    id<MTL4Compiler> m_captureCompiler;
    id<MTL4PipelineDataSetSerializer> m_captureSerializer;
    dispatch_queue_t m_writer;
    dispatch_queue_t m_captureQueue;
    Metal4Compiler::CacheOptions m_options;
    std::filesystem::path m_directory;
    std::string m_prefix;
    mutable std::mutex m_mutex;
    std::condition_variable m_condition;
    std::mutex m_flushMutex;
    std::shared_ptr<Batch> m_active;
    std::vector<Loaded> m_loaded;
    Metal4Compiler::CacheStatistics m_statistics;
    uint32_t m_pending = 0;
    uint32_t m_registering = 0;
    uint32_t m_lookups = 0;
    uint32_t m_batches = 0;
    bool m_enabled = false;
    bool m_flushing = false;
    uint64_t m_idleGeneration = 0;

    std::vector<File> Files(bool& complete) const;
    bool IsOwnFile(const std::filesystem::path& path) const;
    void Error(std::string error);
    void QueueWrite(const std::shared_ptr<Batch>& batch); // m_mutex held
    void ScheduleIdleFlush(); // m_mutex held
    void Write(const std::shared_ptr<Batch>& batch);
};
