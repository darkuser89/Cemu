#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <fmt/format.h>
#include "Metal4Compiler.h"
#include "MetalCompileProfile.h"

class MetalPerformanceMonitor
{
public:
    // Per frame data
    uint32 m_commandBuffers = 0;
    uint32 m_renderPasses = 0;
    uint32 m_clears = 0;
    uint32 m_manualVertexFetchDraws = 0;
    uint32 m_meshDraws = 0;
    uint32 m_triangleFans = 0;
    uint32 m_draws = 0;

    MetalPerformanceMonitor()
    {
        if (const char* path = std::getenv("CEMUX_METAL_TRACE"))
        {
            m_traceFile = std::fopen(path, "w");
            if (m_traceFile)
            {
                m_gpuFile = std::fopen((std::string(path) + ".gpu.csv").c_str(), "w");
                m_archiveFile = std::fopen((std::string(path) + ".archives.csv").c_str(), "w");
                m_copyFile = std::fopen((std::string(path) + ".copies.csv").c_str(), "w");
                m_drawableFile = std::fopen((std::string(path) + ".drawables.csv").c_str(), "w");
                m_overlayFile = std::fopen((std::string(path) + ".overlays.csv").c_str(), "w");
            }
        }
        if (m_traceFile)
            std::fputs("frame,elapsed_ms,interval_ms,gpu_allocated_bytes,inflight_submissions,submission,command_buffers,render_passes,draws,clears,steady_ns,thread_id\n", m_traceFile);
        if (m_gpuFile)
            std::fputs("submission,gpu_start_s,gpu_end_s,duration_ms,success\n", m_gpuFile);
        if (m_archiveFile)
            std::fputs("frame,loaded,written,lookup_requests,hits,failures,disk_bytes\n", m_archiveFile);
        if (m_copyFile)
            std::fputs("submission,buffer_copies,elided_upload_barriers\n", m_copyFile);
        if (m_drawableFile)
            std::fputs("frame,submission,pending_draws,encoder_type,main_window,native,acquired,cpu_acquire_ms\n", m_drawableFile);
        if (m_overlayFile)
            std::fputs("frame,command_lists,vertices,indices\n", m_overlayFile);
    }
    ~MetalPerformanceMonitor()
    {
        if (m_traceFile)
            std::fclose(m_traceFile);
        if (m_gpuFile)
            std::fclose(m_gpuFile);
        if (m_archiveFile)
            std::fclose(m_archiveFile);
        if (m_copyFile)
            std::fclose(m_copyFile);
        if (m_drawableFile)
            std::fclose(m_drawableFile);
        if (m_overlayFile)
            std::fclose(m_overlayFile);
    }
    MetalPerformanceMonitor(const MetalPerformanceMonitor&) = delete;
    MetalPerformanceMonitor& operator=(const MetalPerformanceMonitor&) = delete;

    bool IsTracing() const { return m_traceFile != nullptr; }
    void RecordOverlay(int lists, int vertices, int indices)
    {
        if (!m_overlayFile) return;
        fmt::print(m_overlayFile, "{},{},{},{}\n", m_frame + 1, lists, vertices, indices);
        std::fflush(m_overlayFile);
    }
    void RecordDrawableAcquire(uint64 ticket, uint32 pendingDraws, uint32 encoderType, bool mainWindow, bool native, bool acquired, double milliseconds)
    {
        if (!m_drawableFile) return;
        fmt::print(m_drawableFile, "{},{},{},{},{},{},{},{:.6f}\n", m_frame + 1, ticket, pendingDraws, encoderType,
            mainWindow ? 1 : 0, native ? 1 : 0, acquired ? 1 : 0, milliseconds);
        std::fflush(m_drawableFile);
    }
    void RecordCopies(uint64 ticket, uint64 copies, uint64 elided)
    {
        if (!m_copyFile) return;
        fmt::print(m_copyFile, "{},{},{}\n", ticket, copies, elided);
        std::fflush(m_copyFile);
    }
    bool ShouldRecordArchiveStatistics() const { return m_archiveFile && m_frame % 30 == 0; }
    void RecordArchiveStatistics(const Metal4Compiler::CacheStatistics& statistics)
    {
        fmt::print(m_archiveFile, "{},{},{},{},{},{},{}\n", m_frame,
            statistics.archivesLoaded, statistics.archivesWritten, statistics.requestsWithArchives,
            statistics.archiveHits, statistics.failures, statistics.diskBytes);
        std::fflush(m_archiveFile);
    }
    void RecordSubmission(uint64 ticket, double start, double end, bool success)
    {
        if (!m_gpuFile)
            return;
        const double duration = start > 0 && end >= start ? (end - start) * 1000 : -1;
        fmt::print(m_gpuFile, "{},{:.9f},{:.9f},{:.6f},{}\n", ticket, start, end, duration, success ? 1 : 0);
        std::fflush(m_gpuFile);
    }
    void RecordFrame(uint64 allocatedBytes, size_t inflight, uint64 submission)
    {
        const auto now = Clock::now();
        const double elapsed = std::chrono::duration<double, std::milli>(now - m_start).count();
        const double interval = std::chrono::duration<double, std::milli>(now - m_previous).count();
        m_previous = now;
        // fmt's default formatting is independent of the application's locale.
        fmt::print(m_traceFile, "{},{:.6f},{:.6f},{},{},{},{},{},{},{},{},{}\n",
            ++m_frame, elapsed, interval, allocatedBytes, inflight,
            submission, m_commandBuffers, m_renderPasses, m_draws, m_clears,
            std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count(),
            MetalCompileProfile::Trace::Thread());
        // Preserve complete records even on process termination without destructors.
        std::fflush(m_traceFile);
    }

    void ResetPerFrameData()
    {
        m_commandBuffers = 0;
        m_renderPasses = 0;
        m_clears = 0;
        m_manualVertexFetchDraws = 0;
        m_meshDraws = 0;
        m_triangleFans = 0;
        m_draws = 0;
    }

private:
    using Clock = std::chrono::steady_clock;
    std::FILE* m_traceFile = nullptr;
    std::FILE* m_gpuFile = nullptr;
    std::FILE* m_archiveFile = nullptr;
    std::FILE* m_copyFile = nullptr;
    std::FILE* m_drawableFile = nullptr;
    std::FILE* m_overlayFile = nullptr;
    Clock::time_point m_start = Clock::now();
    Clock::time_point m_previous = m_start;
    uint64 m_frame = 0;
};
