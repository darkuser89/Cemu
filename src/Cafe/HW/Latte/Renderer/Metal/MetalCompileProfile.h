#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

namespace MetalCompileProfile
{
enum class Kind : uint64_t { ShaderPrepone = 1, ShaderWait, Library, PipelineTotal, PipelineState };
enum Flags : uint64_t { Native = 1, RenderThread = 2, Loading = 4, GameShader = 8 };

// Optional, bounded diagnostic. Recording only writes mapped memory; it never
// opens, formats, flushes or closes a file on a compilation/completion path.
// MAP_SHARED also preserves completed records when the GUI uses _Exit.
class Trace
{
    static constexpr uint64_t Capacity = 8192;
    struct Header
    {
        char magic[8];
        uint64_t version, entrySize, capacity, origin;
        std::atomic<uint64_t> next{0}, dropped{0};
        uint64_t reserved = 0;
    };
    struct Entry
    {
        std::atomic<uint64_t> committed{0};
        uint64_t kind, flags, thread, start, duration, base, aux, stage, detail;
    };
    static_assert(sizeof(Header) == 64 && sizeof(Entry) == 80);
    static constexpr size_t MappingSize = sizeof(Header) + Capacity * sizeof(Entry);
    void* m_mapping = nullptr;
    Header* m_header = nullptr;
    Entry* m_entries = nullptr;

public:
    static uint64_t Now()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static uint64_t Thread()
    {
        static thread_local const uint64_t thread = [] { uint64_t id = 0; pthread_threadid_np(nullptr, &id); return id; }();
        return thread;
    }
    Trace()
    {
        const char* path = std::getenv("CEMUX_METAL_COMPILE_PROFILE");
        if (!path || !*path) return;
        int file = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (file < 0) return;
        if (ftruncate(file, MappingSize) == 0)
        {
            void* mapping = mmap(nullptr, MappingSize, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
            if (mapping != MAP_FAILED) m_mapping = mapping;
        }
        close(file);
        if (!m_mapping) return;
        m_header = std::construct_at(static_cast<Header*>(m_mapping));
        std::memcpy(m_header->magic, "CXM4CP01", 8);
        m_header->version = 1;
        m_header->entrySize = sizeof(Entry);
        m_header->capacity = Capacity;
        m_header->origin = Now();
        m_entries = reinterpret_cast<Entry*>(static_cast<char*>(m_mapping) + sizeof(Header));
        for (size_t i = 0; i < Capacity; ++i) std::construct_at(m_entries + i);
    }
    ~Trace() = delete;
    bool Enabled() const { return m_header != nullptr; }
    void Record(Kind kind, uint64_t flags, uint64_t start, uint64_t duration,
        uint64_t base, uint64_t aux, uint64_t stage, uint64_t detail)
    {
        const uint64_t index = m_header->next.fetch_add(1, std::memory_order_relaxed);
        if (index >= Capacity)
        {
            m_header->dropped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        auto& entry = m_entries[index];
        entry.kind = static_cast<uint64_t>(kind);
        entry.flags = flags;
        entry.thread = Thread();
        entry.start = start - m_header->origin;
        entry.duration = duration;
        entry.base = base;
        entry.aux = aux;
        entry.stage = stage;
        entry.detail = detail;
        entry.committed.store(index + 1, std::memory_order_release);
    }
    static Trace& Get()
    {
        // Compiler workers may outlive other static destructors. Keep this
        // bounded mapping until process exit; the kernel then reclaims it.
        // Static storage also avoids a heap allocation when profiling is off.
        alignas(Trace) static unsigned char storage[sizeof(Trace)];
        static Trace* const trace = ::new (storage) Trace;
        return *trace;
    }
};

class Scope
{
    Trace* m_trace;
    Kind m_kind;
    uint64_t m_flags, m_start = 0, m_base, m_aux, m_stage, m_detail = 0;
public:
    Scope(Kind kind, uint64_t flags, uint64_t base = 0, uint64_t aux = 0, uint64_t stage = 0)
        : m_trace(Trace::Get().Enabled() ? &Trace::Get() : nullptr), m_kind(kind),
          m_flags(flags), m_base(base), m_aux(aux), m_stage(stage)
    {
        if (m_trace) m_start = Trace::Now();
    }
    ~Scope() { Finish(); }
    void Finish()
    {
        if (m_trace) m_trace->Record(m_kind, m_flags, m_start, Trace::Now() - m_start, m_base, m_aux, m_stage, m_detail);
        m_trace = nullptr;
    }
    void SetDetail(uint64_t detail) { m_detail = detail; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};
}
