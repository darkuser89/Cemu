#pragma once

#include <future>
#include <memory>
#include <string>
#include <string_view>
#include <cstdint>

// Keep SDK Objective-C types out of translation units using the vendored metal-cpp.
class Metal4Compiler
{
public:
    struct LibraryResult
    {
        // Owns one native MTLLibrary reference, including when a future is abandoned.
        std::shared_ptr<void> library;
        std::string error;
    };

    struct PipelineResult
    {
        // Owns one native MTLRenderPipelineState reference.
        std::shared_ptr<void> pipeline;
        std::string error;
    };

    struct FunctionNames
    {
        const char* vertexOrObject = nullptr;
        const char* fragment = nullptr;
        const char* mesh = nullptr;
    };

    struct CacheOptions
    {
        std::string directory;
        std::string namespaceKey;
        uint64_t maxArchiveBytes = 16 * 1024 * 1024;
        uint64_t maxTotalBytes = 128 * 1024 * 1024;
        uint32_t pipelinesPerBatch = 128;
    };
    struct CacheStatistics
    {
        uint64_t archivesLoaded = 0;
        uint64_t archivesWritten = 0;
        uint64_t requestsWithArchives = 0;
        uint64_t archiveHits = 0;
        uint64_t failures = 0;
        uint64_t diskBytes = 0;
        std::string lastError;
    };

    explicit Metal4Compiler(void* device);
    Metal4Compiler(void* device, const CacheOptions& cacheOptions);
    ~Metal4Compiler();
    Metal4Compiler(const Metal4Compiler&) = delete;
    Metal4Compiler& operator=(const Metal4Compiler&) = delete;

    bool IsAvailable() const;
    const std::string& GetError() const;
    // Drains pipeline captures and the utility writer, without detaching threads.
    void FlushCache();
    CacheStatistics GetCacheStatistics() const;
    // Copies source/options before returning. Completion never accesses the renderer.
    std::future<LibraryResult> CompileLibraryAsync(std::string_view source, void* options);
    // Translates the renderer's existing regular/mesh state descriptor. Libraries
    // are retained by the copied Metal 4 function descriptors before returning.
    std::future<PipelineResult> CompileRenderPipelineAsync(void* descriptor,
        void* vertexOrObjectLibrary, void* fragmentLibrary, void* meshLibrary = nullptr);
    // Copies names before returning; native callers need no legacy MTLFunction.
    std::future<PipelineResult> CompileRenderPipelineAsync(void* descriptor,
        void* vertexOrObjectLibrary, void* fragmentLibrary, void* meshLibrary, FunctionNames names);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
