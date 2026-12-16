#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string_view>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

namespace MetalCompileProfile
{
enum class Kind : uint64_t
{
    ShaderPrepone = 1, ShaderWait, Library, PipelineTotal, PipelineState,
    LibraryRequest, PipelineRequest, ArchiveLookup, PipelineCompile, ArchiveWrite,
    RequestRelation, VertexLibrary, FragmentLibrary, MeshLibrary
};
enum Flags : uint64_t
{
    Native = 1, RenderThread = 2, Loading = 4, GameShader = 8,
    Begin = 16, End = 32, Unsuccessful = 64, Capture = 128, HasIdentity = 256
};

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
        // Request records use durationOrRequest as their unique ID and the
        // final four words as a SHA-256 identity (or relation metadata).
        uint64_t kind, flags, thread, start, durationOrRequest, base, aux, stage, detail;
    };
    static_assert(sizeof(Header) == 64 && sizeof(Entry) == 80);
    static constexpr size_t MappingSize = sizeof(Header) + Capacity * sizeof(Entry);
    void* m_mapping = nullptr;
    Header* m_header = nullptr;
    Entry* m_entries = nullptr;
    std::atomic<uint64_t> m_nextRequest{1};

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
    uint64_t NextRequest() { return Enabled() ? m_nextRequest.fetch_add(1, std::memory_order_relaxed) : 0; }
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
        entry.durationOrRequest = duration;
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

// Paired request events include starts, so a process fault need not erase the
// identity of unfinished work. A dropped end record is not proof of a hang.
// Explicit Finish only: abandoning a C++ owner must not invent API completion.
class Operation
{
    Trace* m_trace = nullptr;
    Kind m_kind{};
    uint64_t m_flags = 0, m_id = 0, m_identity[4]{};
    std::atomic<bool> m_finished{false};

    static bool Identity(std::string_view key, uint64_t (&words)[4])
    {
        if (key.size() != 64) return false;
        uint64_t parsed[4]{};
        for (size_t i = 0; i < key.size(); ++i)
        {
            const char ch = key[i];
            const unsigned digit = ch >= '0' && ch <= '9' ? ch - '0' :
                ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 :
                ch >= 'A' && ch <= 'F' ? ch - 'A' + 10 : 16;
            if (digit == 16) return false;
            parsed[i / 16] = (parsed[i / 16] << 4) | digit;
        }
        std::memcpy(words, parsed, sizeof(parsed));
        return true;
    }
public:
    Operation() = default;
    Operation(const Operation&) = delete;
    Operation& operator=(const Operation&) = delete;
    void Start(Kind kind, std::string_view key = {}, uint64_t flags = Native)
    {
        if (m_id) return; // A diagnostic operation represents exactly one API request.
        auto& trace = Trace::Get();
        if (!trace.Enabled()) return;
        m_trace = &trace;
        m_kind = kind;
        m_id = trace.NextRequest();
        m_flags = flags | (Identity(key, m_identity) ? HasIdentity : 0);
        trace.Record(kind, m_flags | Begin, Trace::Now(), m_id,
            m_identity[0], m_identity[1], m_identity[2], m_identity[3]);
    }
    void Finish(bool success)
    {
        if (m_trace && !m_finished.exchange(true, std::memory_order_relaxed))
            m_trace->Record(m_kind, m_flags | End | (success ? 0 : Unsuccessful), Trace::Now(), m_id,
                m_identity[0], m_identity[1], m_identity[2], m_identity[3]);
    }
    uint64_t ID() const { return m_id; }
    void Relate(uint64_t parent, uint64_t batch = 0, uint64_t count = 0)
    {
        if (m_trace)
            m_trace->Record(Kind::RequestRelation, Native, Trace::Now(), m_id, parent, batch, count, 0);
    }
    void LibraryIdentity(Kind stage, std::string_view key)
    {
        uint64_t words[4]{};
        if (m_trace)
        {
            const bool known = Identity(key, words);
            m_trace->Record(stage, Native | (known ? HasIdentity : 0), Trace::Now(), m_id,
                words[0], words[1], words[2], words[3]);
        }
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
