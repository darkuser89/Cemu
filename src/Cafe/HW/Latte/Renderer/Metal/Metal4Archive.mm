#include "Metal4Archive.h"
#include "MetalCompileProfile.h"
#include <algorithm>
#include <cctype>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#include <array>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <unordered_map>
#include <sys/stat.h>
#include <sys/xattr.h>
#include <CommonCrypto/CommonDigest.h>

namespace fs = std::filesystem;
namespace
{
NSURL* FileURL(const fs::path& path)
{
    return [NSURL fileURLWithPath:[[NSString alloc] initWithUTF8String:path.c_str()]];
}

constexpr const char* keyAttribute = "org.cemux.metal4.pipeline-keys-v1";
struct DirectoryLock
{
    int file = -1;
    DirectoryLock(const fs::path& directory, int mode)
    {
        file = open((directory / ".cemux-m4.lock").c_str(), O_CREAT | O_RDWR, 0600);
        if (file >= 0 && flock(file, mode) != 0) { close(file); file = -1; }
    }
    ~DirectoryLock() { if (file >= 0) { flock(file, LOCK_UN); close(file); } }
    explicit operator bool() const { return file >= 0; }
};
std::shared_ptr<const std::vector<std::string>> DecodeKeys(const std::string& data)
{
    auto keys = std::make_shared<std::vector<std::string>>();
    for (size_t offset = 0; offset < data.size(); offset += 64)
        keys->push_back(data.substr(offset, 64));
    std::sort(keys->begin(), keys->end());
    return keys;
}
bool Checksum(const fs::path& path, uint64_t limit, bool seal, std::string& keys)
{
    constexpr const char* attribute = "org.cemux.metal4.sha256-v2";
    const int file = open(path.c_str(), (seal ? O_RDWR : O_RDONLY) | O_CLOEXEC | O_NOFOLLOW);
    if (file < 0) return false;
    struct stat status{};
    std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> expected{}, digest{};
    bool valid = fstat(file, &status) == 0 && S_ISREG(status.st_mode) &&
        status.st_size > 0 && uint64_t(status.st_size) <= limit;
    if (!seal)
    {
        auto count = fgetxattr(file, keyAttribute, nullptr, 0, 0, 0);
        valid = valid && count > 0 && count <= 512 * 64 && count % 64 == 0;
        if (valid)
        {
            keys.resize(count);
            valid = fgetxattr(file, keyAttribute, keys.data(), keys.size(), 0, 0) == count;
        }
    }
    valid = valid && !keys.empty() && keys.size() <= 512 * 64 && keys.size() % 64 == 0 &&
        std::all_of(keys.begin(), keys.end(), [](unsigned char ch) { return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'); });
    if (!seal)
        valid = valid && fgetxattr(file, attribute, expected.data(), expected.size(), 0, 0) == expected.size();
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    CC_SHA256_Update(&context, keys.data(), CC_LONG(keys.size()));
    unsigned char buffer[16384];
    uint64_t total = 0;
    while (valid)
    {
        auto count = read(file, buffer, sizeof(buffer));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) { valid = count == 0; break; }
        total += count;
        if (total > limit) { valid = false; break; }
        CC_SHA256_Update(&context, buffer, CC_LONG(count));
    }
    CC_SHA256_Final(digest.data(), &context);
    valid = valid && total == uint64_t(status.st_size);
    if (valid)
        valid = seal ? fsetxattr(file, keyAttribute, keys.data(), keys.size(), 0, 0) == 0 &&
            fsetxattr(file, attribute, digest.data(), digest.size(), 0, 0) == 0 : digest == expected;
    close(file);
    return valid;
}
}

Metal4ArchiveCache::Metal4ArchiveCache(id<MTLDevice> device, const Metal4Compiler::CacheOptions& options)
    : m_device(device), m_options(options), m_directory(options.directory)
{
    auto attributes = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
    m_writer = dispatch_queue_create("org.cemux.metal4.archive", attributes);
    m_captureQueue = dispatch_queue_create("org.cemux.metal4.capture",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
    if (options.directory.empty())
        return;
    if (options.namespaceKey.empty() || !std::all_of(options.namespaceKey.begin(), options.namespaceKey.end(),
        [](unsigned char ch) { return std::isalnum(ch) || ch == '-' || ch == '_'; }) ||
        !options.maxArchiveBytes || options.maxArchiveBytes > options.maxTotalBytes)
    {
        Error("Invalid Metal 4 archive configuration");
        return;
    }
    m_options.pipelinesPerBatch = std::clamp(options.pipelinesPerBatch, 1u, 512u);
    // A native archive is tied to the system GPU compiler as well as the GPU.
    const char* system = NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(system, CC_LONG(std::strlen(system)), digest);
    std::string systemKey;
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned i = 0; i < 8; ++i)
    {
        systemKey += hex[digest[i] >> 4];
        systemKey += hex[digest[i] & 15];
    }
    m_prefix = "cemux-m4-v2-" + options.namespaceKey + "-" + systemKey + "-";
    std::error_code ec;
    fs::create_directories(m_directory, ec);
    if (ec)
    {
        Error("Cannot create Metal 4 archive directory: " + ec.message());
        return;
    }
    DirectoryLock directoryLock(m_directory, LOCK_SH);
    if (!directoryLock)
    {
        Error("Unable to lock Metal 4 archive directory for loading");
        return;
    }
    bool complete;
    auto files = Files(complete);
    if (!complete)
    {
        Error("Unable to enumerate Metal 4 archives");
        return;
    }
    for (const auto& file : files)
    {
        m_statistics.diskBytes += file.size;
        if (!IsOwnFile(file.path) || file.size > m_options.maxArchiveBytes || m_loaded.size() == 8)
            continue;
        // The system archive loader can fault on malformed data instead of
        // returning NSError. Only reopen unchanged blobs produced by our writer.
        std::string keys;
        if (!Checksum(file.path, m_options.maxArchiveBytes, false, keys))
        {
            Error("Ignoring unverified or corrupted Metal 4 archive");
            continue;
        }
        NSError* error = nil;
        auto archive = [device newArchiveWithURL:FileURL(file.path) error:&error];
        if (archive)
        {
            m_loaded.push_back({file.path, archive, DecodeKeys(keys)});
            ++m_statistics.archivesLoaded;
        }
        else
            Error(error.localizedDescription.UTF8String ?: "Unable to read Metal 4 archive");
    }
    m_enabled = true;
}

bool Metal4ArchiveCache::IsOwnFile(const fs::path& path) const
{
    const auto name = path.filename().string();
    return name.starts_with(m_prefix) && name.size() == m_prefix.size() + 10 &&
        name[m_prefix.size()] >= '0' && name[m_prefix.size()] <= '7' && path.extension() == ".metalarc";
}

std::vector<Metal4ArchiveCache::File> Metal4ArchiveCache::Files(bool& complete) const
{
    std::vector<File> files;
    std::error_code ec;
    for (fs::directory_iterator it(m_directory, ec), end; !ec && it != end; it.increment(ec))
    {
        const auto& entry = *it;
        auto name = entry.path().filename().string();
        if (!name.starts_with("cemux-m4-v") || entry.path().extension() != ".metalarc" ||
            entry.is_symlink(ec) || !entry.is_regular_file(ec))
            continue;
        auto size = entry.file_size(ec);
        if (ec) break;
        auto modified = entry.last_write_time(ec);
        if (ec) break;
        files.push_back({entry.path(), size, modified});
    }
    std::sort(files.begin(), files.end(), [](const File& a, const File& b) { return a.modified > b.modified; });
    complete = !ec;
    return files;
}

void Metal4ArchiveCache::Error(std::string error)
{
    std::lock_guard lock(m_mutex);
    ++m_statistics.failures;
    m_statistics.lastError = std::move(error);
}

void Metal4ArchiveCache::LookupAsync(MTL4PipelineDescriptor* descriptor, const std::string& key,
    std::function<void(id<MTLRenderPipelineState>)> completion, uint64_t profileParent)
{
    std::vector<Loaded> loaded;
    {
        std::unique_lock lock(m_mutex);
        m_condition.wait(lock, [&] { return !m_flushing; });
        // The native archive factory can fault while probing an absent shader.
        // Only ask archives that actually captured this exact pipeline identity.
        for (const auto& entry : m_loaded)
            if (std::binary_search(entry.keys->begin(), entry.keys->end(), key)) loaded.push_back(entry);
        ++m_lookups;
        if (!loaded.empty()) ++m_statistics.requestsWithArchives;
    }
    std::shared_ptr<MetalCompileProfile::Operation> profile;
    if (MetalCompileProfile::Trace::Get().Enabled())
    {
        profile = std::make_shared<MetalCompileProfile::Operation>();
        profile->Start(MetalCompileProfile::Kind::ArchiveLookup, key);
        profile->Relate(profileParent, 0, loaded.size());
    }
    auto self = shared_from_this();
    auto lookup = ^{
        @autoreleasepool
        {
            id<MTLRenderPipelineState> pipeline = nil;
            for (const auto& entry : loaded)
            {
                NSError* error = nil;
                MTL4PipelineDescriptor* probe = [descriptor copy];
                Metal4CompilerTrace("archive-begin", key);
                pipeline = [entry.archive newRenderPipelineStateWithDescriptor:probe error:&error];
                Metal4CompilerTrace(pipeline ? "archive-end" : "archive-miss", key);
                if (!pipeline && std::getenv("CEMUX_METAL_COMPILER_TRACE"))
                {
                    // A matching index can still be rejected by the native
                    // archive. Keep that reason separate from an index miss.
                    std::string detail = error.localizedDescription.UTF8String ?: "No NSError returned";
                    detail.resize(std::min(detail.size(), size_t(1024)));
                    for (char& ch : detail) if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
                    auto colors = [descriptor isKindOfClass:MTL4RenderPipelineDescriptor.class] ?
                        ((MTL4RenderPipelineDescriptor*)descriptor).colorAttachments :
                        ((MTL4MeshRenderPipelineDescriptor*)descriptor).colorAttachments;
                    for (size_t i = 0; i < 8; ++i)
                        detail += " color" + std::to_string(i) + "=" +
                            std::to_string(colors[i].pixelFormat) + "/" + std::to_string(colors[i].writeMask);
                    Metal4CompilerTrace("archive-error", key + " " + entry.path.filename().string() + " " +
                        (error.domain.UTF8String ?: "") + " " + std::to_string(error.code) + " " + detail);
                }
                if (pipeline) break;
            }
            if (pipeline)
            {
                std::lock_guard lock(self->m_mutex);
                ++self->m_statistics.archiveHits;
            }
            if (profile) profile->Finish(pipeline != nil);
            // A miss starts its native compile before dropping the lookup count,
            // so Flush never observes a gap between the two kinds of work.
            completion(pipeline);
            {
                std::lock_guard lock(self->m_mutex);
                --self->m_lookups;
            }
            self->m_condition.notify_all();
        }
    };
    if (loaded.empty()) lookup();
    else dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), lookup);
}

Metal4ArchiveCache::Lease Metal4ArchiveCache::Acquire(id<MTL4Compiler> fallback, const std::string& key)
{
    std::unique_lock lock(m_mutex);
    m_condition.wait(lock, [&] { return !m_flushing; });
    Lease lease{fallback, {}};
    lease.key = key;
    if (!m_enabled)
        return lease;
    // Archive-only hits have already returned. Compile a miss independently.
    if (m_active && m_active->submitted == m_options.pipelinesPerBatch)
    {
        m_active->sealed = true;
        QueueWrite(m_active);
        m_active.reset();
    }
    // Keep one capture context alive with the cache, including across exports.
    // Never compile into its serializer while an earlier batch is exporting.
    // New work uses the base compiler during that interval rather than waiting.
    if (!m_active && m_batches == 0)
    {
        auto batch = std::make_shared<Batch>();
        batch->profileID = MetalCompileProfile::Trace::Get().NextRequest();
        NSError* error = nil;
        if (!m_captureCompiler)
        {
            auto serializerDescriptor = [MTL4PipelineDataSetSerializerDescriptor new];
            serializerDescriptor.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
            m_captureSerializer = [m_device newPipelineDataSetSerializerWithDescriptor:serializerDescriptor];
            auto descriptor = [MTL4CompilerDescriptor new];
            descriptor.label = @"CemuX bounded pipeline capture";
            descriptor.pipelineDataSetSerializer = m_captureSerializer;
            m_captureCompiler = m_captureSerializer ? [m_device newCompilerWithDescriptor:descriptor error:&error] : nil;
            if (m_captureCompiler) Metal4CompilerTrace("capture-context-create", m_prefix, true);
        }
        batch->serializer = m_captureSerializer;
        batch->compiler = m_captureCompiler;
        if (batch->compiler)
        {
            m_active = std::move(batch);
            ++m_batches;
        }
        else
        {
            ++m_statistics.failures;
            m_statistics.lastError = error.localizedDescription.UTF8String ?: "Unable to create Metal 4 capture compiler";
            m_enabled = false;
        }
    }
    lease.batch = m_active;
    if (lease.batch)
    {
        ++lease.batch->submitted;
        ++lease.batch->pending;
        lease.compiler = lease.batch->compiler;
    }
    ++m_pending;
    ++m_registering;
    ++m_idleGeneration;
    lease.tracked = true;
    return lease;
}

void Metal4ArchiveCache::CompileCapture(const Lease& lease,
    std::function<void(id<MTLRenderPipelineState>, NSError*)> completion)
{
    // The asynchronous system capture path can omit texture fragment binaries
    // or fault during function-key serialization. The synchronous native API
    // captures these correctly. Keep the public future asynchronous, and bound
    // queued captures by the admitted batch rather than blocking its caller.
    Register(lease, nil);
    auto ownedLease = lease;
    dispatch_async(m_captureQueue, ^{
        @autoreleasepool
        {
            NSError* error = nil;
            auto pipeline = [ownedLease.compiler newRenderPipelineStateWithDescriptor:ownedLease.descriptor
                compilerTaskOptions:nil error:&error];
            completion(pipeline, error);
        }
    });
}

void Metal4ArchiveCache::Register(const Lease& lease, id<MTL4CompilerTask> task)
{
    if (!lease.tracked) return;
    std::lock_guard lock(m_mutex);
    --m_registering;
    if (lease.batch)
    {
        ++lease.batch->registered;
        if (task) lease.batch->tasks.push_back(task);
        QueueWrite(lease.batch);
    }
    m_condition.notify_all();
    ScheduleIdleFlush();
}

void Metal4ArchiveCache::Complete(const Lease& lease, bool success)
{
    std::lock_guard lock(m_mutex);
    // Disabled caches return an untracked lease.
    if (lease.tracked)
    {
        --m_pending;
        if (lease.batch)
        {
            if (success) lease.batch->keys.push_back(lease.key);
            --lease.batch->pending;
            QueueWrite(lease.batch);
        }
        m_condition.notify_all();
        ScheduleIdleFlush();
    }
}

void Metal4ArchiveCache::ScheduleIdleFlush()
{
    if (m_pending || m_registering || !m_active || m_flushing)
        return;
    const auto generation = m_idleGeneration;
    std::weak_ptr<Metal4ArchiveCache> weak = weak_from_this();
    std::weak_ptr<Batch> expected = m_active;
    // The host can terminate via _Exit without renderer destructors. Persist a
    // partial batch after a quiet compile interval, on the utility queue.
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), m_writer, ^{
        if (auto self = weak.lock())
        {
            std::lock_guard lock(self->m_mutex);
            if (!self->m_flushing && !self->m_pending && !self->m_registering &&
                self->m_idleGeneration == generation && self->m_active && self->m_active == expected.lock())
            {
                self->m_active->sealed = true;
                self->QueueWrite(self->m_active);
                self->m_active.reset();
            }
        }
    });
}

void Metal4ArchiveCache::QueueWrite(const std::shared_ptr<Batch>& batch)
{
    if (!batch->sealed || batch->pending || batch->registered != batch->submitted || batch->queued)
        return;
    batch->queued = true;
    auto self = shared_from_this();
    auto ownedBatch = batch;
    dispatch_async(m_writer, ^{
        @autoreleasepool
        {
            self->Write(ownedBatch);
            std::lock_guard lock(self->m_mutex);
            --self->m_batches;
        }
    });
}

void Metal4ArchiveCache::Write(const std::shared_ptr<Batch>& batch)
{
    MetalCompileProfile::Operation profile;
    profile.Start(MetalCompileProfile::Kind::ArchiveWrite, {}, MetalCompileProfile::Native | MetalCompileProfile::Capture);
    profile.Relate(batch->profileID, batch->submitted, batch->tasks.size());
    // User callbacks can run before a compiler task finishes its final capture
    // bookkeeping. Wait on the native tasks on this utility queue, never in the
    // callback or renderer, before serializing/flushing the capture.
    for (id<MTL4CompilerTask> task : batch->tasks)
        [task waitUntilCompleted];
    const auto temporary = m_directory / (m_prefix + NSUUID.UUID.UUIDString.UTF8String + ".pending");
    NSError* error = nil;
    std::error_code ec;
    Metal4CompilerTrace("archive-write-begin", std::to_string(batch->submitted), true);
    if (![batch->serializer serializeAsArchiveAndFlushToURL:FileURL(temporary) error:&error])
    {
        Error(error.localizedDescription.UTF8String ?: "Unable to serialize Metal 4 archive");
        // A failed flush leaves the serializer's data set unspecified. Do not
        // append more records to it; native base compilation remains available.
        {
            std::lock_guard lock(m_mutex);
            m_enabled = false;
        }
        fs::remove(temporary, ec);
        profile.Finish(false);
        return;
    }
    Metal4CompilerTrace("archive-write-end", std::to_string(batch->submitted), true);
    // Keep task-owned capture data through serialization, not just its callback.
    batch->tasks.clear();
    auto size = fs::file_size(temporary, ec);
    if (ec || size > m_options.maxArchiveBytes)
    {
        Error(ec ? ec.message() : "Metal 4 capture exceeds archive size limit");
        fs::remove(temporary, ec);
        profile.Finish(false);
        return;
    }
    auto keys = batch->keys;
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::string encodedKeys;
    for (const auto& key : keys) encodedKeys += key;
    if (!Checksum(temporary, m_options.maxArchiveBytes, true, encodedKeys))
    {
        Error("Unable to seal Metal 4 archive checksum");
        fs::remove(temporary, ec);
        profile.Finish(false);
        return;
    }
    // Serialize first, then lock only the quota/atomic replacement transaction.
    DirectoryLock directoryLock(m_directory, LOCK_EX);
    if (!directoryLock)
    {
        Error("Unable to lock Metal 4 archive directory");
        fs::remove(temporary, ec);
        profile.Finish(false);
        return;
    }
    bool complete;
    auto files = Files(complete);
    if (!complete)
    {
        Error("Unable to enforce Metal 4 archive quota");
        fs::remove(temporary, ec);
        profile.Finish(false);
        return;
    }
    fs::path target;
    for (unsigned slot = 0; slot < 8; ++slot)
    {
        auto candidate = m_directory / (m_prefix + std::to_string(slot) + ".metalarc");
        if (!fs::exists(candidate, ec)) { target = candidate; break; }
    }
    if (target.empty())
    {
        // Prefer a redundant archive over losing the only copy of a pipeline.
        // Revalidate disk contents under the directory lock: another compiler
        // may have replaced a slot since this instance loaded it.
        struct Candidate
        {
            fs::path path;
            std::shared_ptr<const std::vector<std::string>> keys;
        };
        std::vector<Candidate> candidates;
        std::unordered_map<std::string, unsigned> copies;
        for (const auto& key : keys) ++copies[key];
        for (auto it = files.rbegin(); it != files.rend(); ++it)
        {
            if (!IsOwnFile(it->path)) continue;
            std::string encoded;
            if (!Checksum(it->path, m_options.maxArchiveBytes, false, encoded))
            {
                target = it->path;
                break;
            }
            auto indexed = DecodeKeys(encoded);
            for (size_t i = 0; i < indexed->size(); ++i)
                if (!i || (*indexed)[i] != (*indexed)[i - 1]) ++copies[(*indexed)[i]];
            candidates.push_back({it->path, std::move(indexed)});
        }
        if (target.empty())
            for (const auto& candidate : candidates)
                if (std::all_of(candidate.keys->begin(), candidate.keys->end(),
                    [&](const std::string& key) { return copies.at(key) > 1; }))
                {
                    target = candidate.path;
                    break;
                }
    }
    if (target.empty())
        for (auto it = files.rbegin(); it != files.rend(); ++it)
            if (IsOwnFile(it->path)) { target = it->path; break; }
    uint64_t total = 0;
    for (const auto& file : files)
        if (file.path != target) total += file.size;
    for (auto it = files.rbegin(); it != files.rend() && total + size > m_options.maxTotalBytes; ++it)
    {
        if (it->path == target) continue;
        if (fs::remove(it->path, ec)) total -= it->size;
    }
    if (!target.empty() && total + size <= m_options.maxTotalBytes)
        fs::rename(temporary, target, ec);
    else
        ec = std::make_error_code(std::errc::no_space_on_device);
    if (ec)
    {
        Error("Unable to replace Metal 4 archive: " + ec.message());
        fs::remove(temporary, ec);
        profile.Finish(false);
        return;
    }
    auto archive = [m_device newArchiveWithURL:FileURL(target) error:&error];
    std::lock_guard lock(m_mutex);
    ++m_statistics.archivesWritten;
    m_statistics.diskBytes = total + size;
    if (archive)
    {
        std::erase_if(m_loaded, [&](const Loaded& loaded) { return loaded.path == target; });
        m_loaded.insert(m_loaded.begin(), {target, archive, DecodeKeys(encodedKeys)});
        if (m_loaded.size() > 8) m_loaded.resize(8);
    }
    else
    {
        ++m_statistics.failures;
        m_statistics.lastError = error.localizedDescription.UTF8String ?: "Unable to reload Metal 4 archive";
    }
    profile.Finish(archive != nil);
}

void Metal4ArchiveCache::Flush()
{
    std::lock_guard serialFlush(m_flushMutex);
    {
        std::unique_lock lock(m_mutex);
        m_condition.wait(lock, [&] { return m_pending == 0 && m_registering == 0 && m_lookups == 0; });
        m_flushing = true;
        if (m_active)
        {
            m_active->sealed = true;
            QueueWrite(m_active);
            m_active.reset();
        }
    }
    dispatch_sync(m_writer, ^{});
    {
        std::lock_guard lock(m_mutex);
        m_flushing = false;
    }
    m_condition.notify_all();
}

Metal4Compiler::CacheStatistics Metal4ArchiveCache::Statistics() const
{
    std::lock_guard lock(m_mutex);
    return m_statistics;
}
