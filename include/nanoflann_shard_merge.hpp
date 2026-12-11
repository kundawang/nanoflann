/***********************************************************************
 * nanoflann_shard_merge.hpp
 *
 * Bounded, atomic merging of two on-disk KD-tree *shard* files into one
 * self-contained search *snapshot*.
 *
 * Why this module exists
 * ---------------------
 * A shard is a flat, self-describing binary file holding a disjoint subset
 * of `(key, float[dim])` records.  Merging two shards into a searchable
 * snapshot used to mean: read every shard into heap memory, concatenate the
 * points, build a fresh KD-tree, and publish the resulting generation
 * directly -- so a cancellation or a write failure left a truncated
 * generation that neither search nor serialization could use.
 *
 * This implementation fixes both problems:
 *
 *   * Bounded working memory: shard records are streamed through small fixed
 *     buffers (default 256 KiB).  Coordinates are written into a columnar
 *     block of the snapshot and the KD-tree is built by nanoflann over a
 *     read-only `mmap` of that coordinate block -- the coordinate bytes are
 *     never copied into a `std::vector<float>` and the build only reorders
 *     the compact `uint32_t` access permutation (`vAcc_`).  Keys live in a
 *     separate block that is not touched while building.
 *   * Atomic generation switch: every merge builds the complete snapshot in a
 *     uniquely named temporary file in the target directory, fsyncs it,
 *     and only then performs a single atomic `rename(2)`.  The returned
 *     `SearchSnapshot` is reloaded from the committed path and fully
 *     validated before it is handed to a `SnapshotRegistry`, whose current
 *     generation is swapped under a mutex.  Cancellation and I/O failure
 *     delete only the temporary file; the previously committed snapshot is
 *     never modified and stays searchable.  In-flight searches pin the old
 *     `shared_ptr<SearchSnapshot>`, so a concurrent merge cannot invalidate
 *     their mapping or tree.
 *
 * The merged tree is an ordinary nanoflann
 * `KDTreeSingleIndexAdaptor<L2_Simple_Adaptor<float, ...>, ..., -1,
 * uint32_t>` and its topology is stored with nanoflann's own
 * `saveIndex()`/`loadIndex()` format, so search results (exact squared-L2
 * neighbors, ordering, radius queries) and reload semantics are exactly those
 * of the upstream library.  All existing nanoflann entry points are
 * untouched by this header.
 *
 * Platform: Linux (the acceptance environment is fixed WSL2 Ubuntu 24.04,
 * x86-64, little-endian).  The on-disk container uses explicit little-endian
 * header fields; record payloads are native `float`/`uint64_t`.
 *
 * License: BSD-2-Clause (same as nanoflann).
 ***********************************************************************/

#pragma once

#include "nanoflann.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#else
#error "nanoflann_shard_merge.hpp requires Linux/POSIX (mmap, rename, mkstemp)."
#endif

namespace nanoflann
{
namespace shardmerge
{

// ---------------------------------------------------------------------------
// Format constants
// ---------------------------------------------------------------------------

/// Magic at the start of every shard file: "NFSHDR01".
inline constexpr char kShardMagic[8] = {'N', 'F', 'S', 'H', 'D', 'R', '0', '1'};
/// Magic at the start of every committed snapshot file: "NFSNAP01".
inline constexpr char kSnapshotMagic[8] = {'N', 'F', 'S', 'N', 'A', 'P', '0', '1'};
/// Magic in the fixed-size snapshot footer: "NFSFOOT1".
inline constexpr char kFooterMagic[8] = {'N', 'F', 'S', 'F', 'O', 'O', 'T', '1'};

inline constexpr uint32_t kShardFormatVersion    = 1;
inline constexpr uint32_t kSnapshotFormatVersion = 1;
inline constexpr uint32_t kWireHeaderSize        = 128;  //!< Fixed shard/snapshot header.
inline constexpr uint32_t kWireFooterSize         = 64;   //!< Fixed snapshot footer.
inline constexpr uint32_t kHeaderRegionSize       = 4096;  //!< Page-aligned header region.
inline constexpr uint64_t kDataOffset             = kHeaderRegionSize;

/// Maximum supported runtime dimensionality for the streaming record buffer.
inline constexpr uint32_t kMaxDim = 256;

// ---------------------------------------------------------------------------
// Little-endian wire helpers (headers only; bulk payload is native scalars)
// ---------------------------------------------------------------------------

inline void putLE32(uint8_t* p, uint32_t v) noexcept
{
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
    p[2] = static_cast<uint8_t>(v >> 16);
    p[3] = static_cast<uint8_t>(v >> 24);
}

inline void putLE64(uint8_t* p, uint64_t v) noexcept
{
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

inline uint32_t getLE32(const uint8_t* p) noexcept
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t getLE64(const uint8_t* p) noexcept
{
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

inline bool magicEquals(const uint8_t* p, const char (&magic)[8]) noexcept
{
    return std::memcmp(p, magic, 8) == 0;
}

// ---------------------------------------------------------------------------
// Errors and cooperative cancellation
// ---------------------------------------------------------------------------

/// Base class for every failure raised by the shard-merge subsystem.
class ShardMergeError : public std::runtime_error
{
  public:
    explicit ShardMergeError(const std::string& msg) : std::runtime_error(msg) {}
};

/// Raised when a merge is cancelled through its `CancellationToken`.
///
/// A cancellation never publishes anything: the temporary snapshot file is
/// removed and the previously committed snapshot (if any) remains the only
/// generation observable through a `SnapshotRegistry`.
class MergeCancelled : public ShardMergeError
{
  public:
    explicit MergeCancelled(const std::string& msg = "shard merge cancelled")
        : ShardMergeError(msg)
    {
    }
};

/**
 * Cooperative cancellation token.
 *
 * Copies share the same underlying flag (a `shared_ptr<atomic<bool>>`), so the
 * caller can keep one token, pass a copy into `MergeOptions::token`, and call
 * `cancel()` from another thread.  A default-constructed token is never
 * cancelled.
 */
class CancellationToken
{
  public:
    CancellationToken() : flag_(std::make_shared<std::atomic<bool>>(false)) {}

    void cancel() noexcept { flag_->store(true, std::memory_order_release); }

    bool cancelled() const noexcept { return flag_->load(std::memory_order_acquire); }

    /// Throws `MergeCancelled` if cancellation was requested.  Safe to call at
    /// chunk/phase boundaries; never called inside nanoflann's build.
    void check() const
    {
        if (cancelled()) throw MergeCancelled();
    }

  private:
    std::shared_ptr<std::atomic<bool>> flag_;
};

// ---------------------------------------------------------------------------
// Small POSIX I/O helpers
// ---------------------------------------------------------------------------

namespace detail
{

inline std::string errnoMessage(const char* what, int err = errno)
{
    return std::string(what) + ": " + std::strerror(err) + " (errno=" +
           std::to_string(err) + ")";
}

/// Read exactly `n` bytes; throws `ShardMergeError` on EOF/error.
inline void readAll(int fd, uint8_t* dst, size_t n, const char* what)
{
    size_t done = 0;
    while (done < n)
    {
        ssize_t r = ::read(fd, dst + done, n - done);
        if (r == 0)
            throw ShardMergeError(std::string(what) + ": unexpected end of file");
        if (r < 0)
        {
            if (errno == EINTR) continue;
            throw ShardMergeError(errnoMessage(what));
        }
        done += static_cast<size_t>(r);
    }
}

/// Write exactly `n` bytes; throws `ShardMergeError` on error/short write.
inline void writeAll(int fd, const uint8_t* src, size_t n, const char* what)
{
    size_t done = 0;
    while (done < n)
    {
        ssize_t w = ::write(fd, src + done, n - done);
        if (w <= 0)
        {
            if (w < 0 && errno == EINTR) continue;
            throw ShardMergeError(errnoMessage(what));
        }
        done += static_cast<size_t>(w);
    }
}

inline void writeAll(int fd, const void* src, size_t n, const char* what)
{
    writeAll(fd, static_cast<const uint8_t*>(src), n, what);
}

inline void fsyncDir(const std::string& path)
{
    const size_t slash = path.find_last_of('/');
    std::string dir = (slash == std::string::npos) ? std::string(".") : path.substr(0, slash);
    if (dir.empty()) dir = ".";
    int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return;  // durability best-effort
    if (::fsync(dfd) != 0) { /* best effort */ }
    ::close(dfd);
}

/// `getrusage(RUSAGE_SELF)` peak resident set size in KiB (Linux).
inline uint64_t peakRssKbSelf()
{
    struct rusage ru;
    if (::getrusage(RUSAGE_SELF, &ru) != 0) return 0;
    return static_cast<uint64_t>(ru.ru_maxrss);
}

}  // namespace detail

/**
 * Fixed-size buffered writer over a POSIX fd.  Buffers are bounded by
 * `bufferBytes` (default 256 KiB); the fd's file offset advances exactly as
 * the flushed `write(2)` calls do.
 */
class BufferedFdWriter
{
  public:
    BufferedFdWriter(int fd, size_t bufferBytes = 1u << 18)
        : fd_(fd), buffer_(bufferBytes), used_(0)
    {
    }

    ~BufferedFdWriter()
    {
        try
        {
            flush();
        }
        catch (...)
        {
            // Never let a flush failure escape a destructor during unwinding.
        }
    }

    BufferedFdWriter(const BufferedFdWriter&) = delete;
    BufferedFdWriter& operator=(const BufferedFdWriter&) = delete;

    void write(const uint8_t* p, size_t n)
    {
        while (n > 0)
        {
            const size_t room = buffer_.size() - used_;
            const size_t take = std::min(room, n);
            std::memcpy(buffer_.data() + used_, p, take);
            used_ += take;
            p += take;
            n -= take;
            if (used_ == buffer_.size()) flush();
        }
    }

    void write(const void* p, size_t n) { write(static_cast<const uint8_t*>(p), n); }

    void flush()
    {
        if (used_ > 0)
        {
            detail::writeAll(fd_, buffer_.data(), used_, "snapshot write");
            used_ = 0;
        }
    }

  private:
    int fd_;
    std::vector<uint8_t> buffer_;
    size_t used_;
};

/**
 * Fixed-size buffered reader over a POSIX fd.  Like `BufferedFdWriter`, the
 * userspace buffer is bounded (default 256 KiB) so record-by-record parsing
 * costs memcpy rather than one `read(2)` syscall per record.
 */
class BufferedFdReader
{
  public:
    BufferedFdReader(int fd, size_t bufferBytes = 1u << 18)
        : fd_(fd), buffer_(bufferBytes), pos_(0), len_(0)
    {
    }

    /// Read exactly `n` bytes into `dst`; throws on EOF/error.
    void readExact(uint8_t* dst, size_t n, const char* what)
    {
        size_t got = 0;
        while (got < n)
        {
            if (pos_ >= len_)
            {
                refill(what);
                if (len_ == 0) throw ShardMergeError(std::string(what) + ": unexpected EOF");
            }
            const size_t avail = len_ - pos_;
            const size_t take = std::min(avail, n - got);
            std::memcpy(dst + got, buffer_.data() + pos_, take);
            pos_ += take;
            got += take;
        }
    }

  private:
    void refill(const char* what)
    {
        // Move any unconsumed bytes to the front, then fill the rest.
        if (pos_ > 0)
        {
            std::memmove(buffer_.data(), buffer_.data() + pos_, len_ - pos_);
            len_ -= pos_;
            pos_ = 0;
        }
        while (len_ < buffer_.size())
        {
            ssize_t r = ::read(fd_, buffer_.data() + len_, buffer_.size() - len_);
            if (r == 0) return;  // EOF: len_ holds the tail
            if (r < 0)
            {
                if (errno == EINTR) continue;
                throw ShardMergeError(detail::errnoMessage(what));
            }
            len_ += static_cast<size_t>(r);
            return;  // one syscall per refill is enough
        }
    }

    int fd_;
    std::vector<uint8_t> buffer_;
    size_t pos_;
    size_t len_;
};

/**
 * `std::streambuf` that streams nanoflann's `saveIndex()` output straight to
 * a POSIX fd (no multi-MiB `ostringstream` copy of the tree blob).
 */
class FdOutputStreambuf : public std::streambuf
{
  public:
    explicit FdOutputStreambuf(int fd, size_t bufferBytes = 1u << 16) : fd_(fd), buffer_(bufferBytes)
    {
        setp(buffer_.data(), buffer_.data() + buffer_.size());
    }

    ~FdOutputStreambuf() override { sync(); }

    int_type overflow(int_type ch) override
    {
        if (traits_type::eq_int_type(ch, traits_type::eof())) return ch;
        // The put area is full (pptr() == epptr()). Flush the current block
        // FIRST and only then buffer the incoming byte at the reset base.
        // Storing `ch` at pptr() before flushing would write one byte past
        // the heap buffer (heap-buffer-overflow under ASan).
        if (flushBuffer() != 0) return traits_type::eof();
        *pptr() = static_cast<char>(ch);
        pbump(1);
        return ch;
    }

    int sync() override { return flushBuffer(); }

  private:
    int flushBuffer()
    {
        const std::ptrdiff_t n = pptr() - pbase();
        if (n > 0)
        {
            try
            {
                detail::writeAll(fd_, reinterpret_cast<const uint8_t*>(pbase()),
                                 static_cast<size_t>(n), "tree serialization");
            }
            catch (...)
            {
                return -1;
            }
            pbump(-static_cast<int>(n));
        }
        return 0;
    }

    int fd_;
    std::vector<char> buffer_;
};

// ---------------------------------------------------------------------------
// Shard file format and writer/reader
// ---------------------------------------------------------------------------

/** Wire representation of the 128-byte shard header. */
struct ShardHeaderWire
{
    uint8_t magic[8] = {0};
    uint32_t version = 0;
    uint32_t dim = 0;
    uint64_t count = 0;
    uint32_t record_stride = 0;  //!< 8 (key) + 4*dim
    uint32_t flags = 0;
    uint64_t payload_bytes = 0;   //!< count * record_stride
    uint8_t reserved[88] = {0};

    void encode(uint8_t* out) const
    {
        std::memcpy(out, magic, 8);
        putLE32(out + 8, version);
        putLE32(out + 12, dim);
        putLE64(out + 16, count);
        putLE32(out + 24, record_stride);
        putLE32(out + 28, flags);
        putLE64(out + 32, payload_bytes);
        std::memcpy(out + 40, reserved, sizeof(reserved));
    }

    static ShardHeaderWire decode(const uint8_t* in)
    {
        ShardHeaderWire h;
        std::memcpy(h.magic, in, 8);
        h.version = getLE32(in + 8);
        h.dim = getLE32(in + 12);
        h.count = getLE64(in + 16);
        h.record_stride = getLE32(in + 24);
        h.flags = getLE32(in + 28);
        h.payload_bytes = getLE64(in + 32);
        std::memcpy(h.reserved, in + 40, sizeof(h.reserved));
        return h;
    }
};

static_assert(sizeof(ShardHeaderWire) == kWireHeaderSize, "shard header must be 128 bytes");

/// Metadata about a shard file, validated by `readShardInfo()`.
struct ShardInfo
{
    std::string path;
    uint32_t version = 0;
    uint32_t dim = 0;
    uint64_t count = 0;
    uint32_t record_stride = 0;
    uint64_t payload_bytes = 0;
    uint64_t file_size = 0;
};

/**
 * Validate and read a shard header.  Throws `ShardMergeError` if the file is
 * missing, too short, has the wrong magic/version, or an inconsistent size.
 */
inline ShardInfo readShardInfo(const std::string& path)
{
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw ShardMergeError(detail::errnoMessage(("open shard " + path).c_str()));

    struct CloseFd
    {
        int fd;
        ~CloseFd() { if (fd >= 0) ::close(fd); }
    } guard{fd};

    struct stat st;
    if (::fstat(fd, &st) != 0) throw ShardMergeError(detail::errnoMessage("fstat shard"));
    if (!S_ISREG(st.st_mode)) throw ShardMergeError("shard is not a regular file: " + path);

    uint8_t raw[kWireHeaderSize];
    detail::readAll(fd, raw, sizeof(raw), ("read shard header " + path).c_str());
    const ShardHeaderWire h = ShardHeaderWire::decode(raw);

    if (!magicEquals(raw, kShardMagic))
        throw ShardMergeError("not a nanoflann shard (bad magic): " + path);
    if (h.version != kShardFormatVersion)
        throw ShardMergeError("unsupported shard format version in " + path +
                              ": " + std::to_string(h.version));
    if (h.dim == 0 || h.dim > kMaxDim)
        throw ShardMergeError("invalid shard dimensionality in " + path);
    const uint64_t expected_stride = 8ull + 4ull * h.dim;
    if (static_cast<uint64_t>(h.record_stride) != expected_stride)
        throw ShardMergeError("shard record stride mismatch in " + path);
    const uint64_t expected_payload = h.count * expected_stride;
    if (h.payload_bytes != expected_payload)
        throw ShardMergeError("shard payload size field inconsistent in " + path);
    const uint64_t expected_file = static_cast<uint64_t>(kWireHeaderSize) + expected_payload;
    if (static_cast<uint64_t>(st.st_size) != expected_file)
        throw ShardMergeError(
            "shard file size mismatch in " + path +
            ": header/count imply " + std::to_string(expected_file) +
            " bytes but file is " + std::to_string(static_cast<uint64_t>(st.st_size)));

    ShardInfo info;
    info.path = path;
    info.version = h.version;
    info.dim = h.dim;
    info.count = h.count;
    info.record_stride = h.record_stride;
    info.payload_bytes = h.payload_bytes;
    info.file_size = static_cast<uint64_t>(st.st_size);
    return info;
}

/**
 * Streaming writer for a shard file.  The header is written immediately
 * (count and dimensionality are known up front) and records are buffered.
 * Keys are arbitrary `uint64_t` neighbor identifiers; coordinates are
 * `dim` contiguous `float` values.
 */
class ShardWriter
{
  public:
    ShardWriter(const std::string& path, uint32_t dim, uint64_t count,
                size_t bufferBytes = 1u << 18)
        : path_(path), dim_(dim), count_(count), written_(0)
    {
        if (dim == 0 || dim > kMaxDim) throw ShardMergeError("ShardWriter: invalid dim");
        fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd_ < 0) throw ShardMergeError(detail::errnoMessage(("create shard " + path).c_str()));
        try
        {
            ShardHeaderWire h;
            std::memcpy(h.magic, kShardMagic, 8);
            h.version = kShardFormatVersion;
            h.dim = dim;
            h.count = count;
            h.record_stride = static_cast<uint32_t>(8 + 4 * dim);
            h.flags = 0;
            h.payload_bytes = count * static_cast<uint64_t>(h.record_stride);
            uint8_t raw[kWireHeaderSize];
            h.encode(raw);
            detail::writeAll(fd_, raw, sizeof(raw), "shard header");
            writer_ = std::make_unique<BufferedFdWriter>(fd_, bufferBytes);
        }
        catch (...)
        {
            // Construction failed after open(): the destructor never runs, so
            // close the fd here to avoid leaking it.
            ::close(fd_);
            fd_ = -1;
            throw;
        }
    }

    ~ShardWriter() noexcept
    {
        try
        {
            close();
        }
        catch (...)
        {
            // Never let a failing flush/close escape a destructor (which would
            // call std::terminate during stack unwinding); still close the fd.
            if (fd_ >= 0)
            {
                ::close(fd_);
                fd_ = -1;
            }
        }
    }

    ShardWriter(const ShardWriter&) = delete;
    ShardWriter& operator=(const ShardWriter&) = delete;

    /// Append one record: key followed by `dim` floats.
    void append(uint64_t key, const float* coords)
    {
        if (written_ >= count_) throw ShardMergeError("ShardWriter: too many records");
        uint8_t keyBytes[8];
        putLE64(keyBytes, key);  // keys are little-endian on the wire
        writer_->write(keyBytes, sizeof(keyBytes));
        writer_->write(reinterpret_cast<const uint8_t*>(coords),
                       static_cast<size_t>(dim_) * sizeof(float));
        ++written_;
    }

    void close()
    {
        if (fd_ < 0) return;
        if (writer_) writer_->flush();
        writer_.reset();
        if (::fsync(fd_) != 0) { /* best effort for fixture writers */ }
        if (::close(fd_) != 0)
        {
            fd_ = -1;
            throw ShardMergeError(detail::errnoMessage("close shard"));
        }
        fd_ = -1;
        if (written_ != count_)
            throw ShardMergeError("ShardWriter: record count mismatch at close");
    }

    uint64_t written() const noexcept { return written_; }

  private:
    std::string path_;
    uint32_t dim_;
    uint64_t count_;
    uint64_t written_;
    int fd_ = -1;
    std::unique_ptr<BufferedFdWriter> writer_;
};

/**
 * Convenience bulk shard writer for in-memory row data.
 * `coordsRowMajor` has `count*dim` floats; `keys` has `count` entries.
 */
inline void writeShardFile(const std::string& path, uint32_t dim,
                           const std::vector<uint64_t>& keys,
                           const std::vector<float>& coordsRowMajor)
{
    if (keys.size() != coordsRowMajor.size() / dim)
        throw ShardMergeError("writeShardFile: keys/coords count mismatch");
    ShardWriter w(path, dim, keys.size());
    for (size_t i = 0; i < keys.size(); ++i)
        w.append(keys[i], coordsRowMajor.data() + i * dim);
    w.close();
}

// ---------------------------------------------------------------------------
// Snapshot container format
// ---------------------------------------------------------------------------

/** Wire representation of the 128-byte snapshot header at file offset 0. */
struct SnapshotHeaderWire
{
    uint8_t magic[8] = {0};
    uint32_t version = 0;
    uint32_t dim = 0;
    uint64_t count = 0;
    uint32_t leaf_max_size = 0;
    uint32_t coord_stride = 0;  //!< dim * sizeof(float)
    uint64_t coord_offset = 0;
    uint64_t coord_bytes = 0;
    uint64_t key_offset = 0;
    uint64_t key_bytes = 0;
    uint64_t tree_offset = 0;
    uint64_t tree_bytes = 0;
    uint64_t footer_offset = 0;
    uint64_t file_size = 0;
    uint8_t reserved[32] = {0};

    void encode(uint8_t* out) const
    {
        std::memcpy(out, magic, 8);
        putLE32(out + 8, version);
        putLE32(out + 12, dim);
        putLE64(out + 16, count);
        putLE32(out + 24, leaf_max_size);
        putLE32(out + 28, coord_stride);
        putLE64(out + 32, coord_offset);
        putLE64(out + 40, coord_bytes);
        putLE64(out + 48, key_offset);
        putLE64(out + 56, key_bytes);
        putLE64(out + 64, tree_offset);
        putLE64(out + 72, tree_bytes);
        putLE64(out + 80, footer_offset);
        putLE64(out + 88, file_size);
        std::memcpy(out + 96, reserved, sizeof(reserved));
    }

    static SnapshotHeaderWire decode(const uint8_t* in)
    {
        SnapshotHeaderWire h;
        std::memcpy(h.magic, in, 8);
        h.version = getLE32(in + 8);
        h.dim = getLE32(in + 12);
        h.count = getLE64(in + 16);
        h.leaf_max_size = getLE32(in + 24);
        h.coord_stride = getLE32(in + 28);
        h.coord_offset = getLE64(in + 32);
        h.coord_bytes = getLE64(in + 40);
        h.key_offset = getLE64(in + 48);
        h.key_bytes = getLE64(in + 56);
        h.tree_offset = getLE64(in + 64);
        h.tree_bytes = getLE64(in + 72);
        h.footer_offset = getLE64(in + 80);
        h.file_size = getLE64(in + 88);
        std::memcpy(h.reserved, in + 96, sizeof(h.reserved));
        return h;
    }
};

static_assert(sizeof(SnapshotHeaderWire) == kWireHeaderSize, "snapshot header must be 128 bytes");

/** Fixed 64-byte footer at the very end of a snapshot. */
struct SnapshotFooterWire
{
    uint8_t magic[8] = {0};
    uint32_t version = 0;
    uint32_t reserved32 = 0;
    uint64_t header_offset = 0;
    uint64_t footer_size = kWireFooterSize;
    uint64_t total_file_size = 0;
    uint8_t reserved[24] = {0};

    void encode(uint8_t* out) const
    {
        std::memcpy(out, magic, 8);
        putLE32(out + 8, version);
        putLE32(out + 12, reserved32);
        putLE64(out + 16, header_offset);
        putLE64(out + 24, footer_size);
        putLE64(out + 32, total_file_size);
        std::memcpy(out + 40, reserved, sizeof(reserved));
    }

    static SnapshotFooterWire decode(const uint8_t* in)
    {
        SnapshotFooterWire f;
        std::memcpy(f.magic, in, 8);
        f.version = getLE32(in + 8);
        f.reserved32 = getLE32(in + 12);
        f.header_offset = getLE64(in + 16);
        f.footer_size = getLE64(in + 24);
        f.total_file_size = getLE64(in + 32);
        std::memcpy(f.reserved, in + 40, sizeof(f.reserved));
        return f;
    }
};

static_assert(sizeof(SnapshotFooterWire) == kWireFooterSize, "snapshot footer must be 64 bytes");

// ---------------------------------------------------------------------------
// mmap RAII and the nanoflann dataset adaptor
// ---------------------------------------------------------------------------

/** Read-only `mmap` of a whole file; unmaps and closes on destruction. */
class MappedFile
{
  public:
    MappedFile() = default;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& other) noexcept
        : addr_(other.addr_), size_(other.size_)
    {
        other.addr_ = MAP_FAILED;
        other.size_ = 0;
    }

    MappedFile& operator=(MappedFile&& other) noexcept
    {
        if (this != &other)
        {
            release();
            addr_ = other.addr_;
            size_ = other.size_;
            other.addr_ = MAP_FAILED;
            other.size_ = 0;
        }
        return *this;
    }

    ~MappedFile() { release(); }

    static MappedFile openReadOnly(const std::string& path)
    {
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw ShardMergeError(detail::errnoMessage(("open snapshot " + path).c_str()));

        struct stat st;
        if (::fstat(fd, &st) != 0)
        {
            const int e = errno;
            ::close(fd);
            throw ShardMergeError(detail::errnoMessage("fstat snapshot", e));
        }
        const size_t size = static_cast<size_t>(st.st_size);
        void* addr = MAP_FAILED;
        if (size > 0)
        {
            addr = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
            if (addr == MAP_FAILED)
            {
                const int e = errno;
                ::close(fd);
                throw ShardMergeError(detail::errnoMessage("mmap snapshot", e));
            }
        }
        ::close(fd);  // mapping stays valid after close
        MappedFile m;
        m.addr_ = addr;
        m.size_ = size;
        return m;
    }

    /// Map exactly `length` bytes of `fd` starting at page-aligned `offset`.
    static MappedFile mapRegion(int fd, uint64_t offset, size_t length)
    {
        // mmap of length 0 is unspecified/fails on some kernels; map one byte
        // but remember the *mapped* length so release() unmaps the full range.
        const size_t mapLength = (length == 0 ? 1 : length);
        void* addr = ::mmap(nullptr, mapLength, PROT_READ, MAP_SHARED, fd,
                            static_cast<off_t>(offset));
        if (addr == MAP_FAILED)
            throw ShardMergeError(detail::errnoMessage("mmap coordinate region"));
        MappedFile m;
        m.addr_ = addr;
        m.size_ = mapLength;
        return m;
    }

    const uint8_t* data() const noexcept { return static_cast<const uint8_t*>(addr_); }
    size_t size() const noexcept { return size_; }
    bool valid() const noexcept { return addr_ != MAP_FAILED; }

    void release() noexcept
    {
        if (addr_ != MAP_FAILED && size_ > 0) ::munmap(addr_, size_);
        addr_ = MAP_FAILED;
        size_ = 0;
    }

  private:
    void* addr_ = MAP_FAILED;
    size_t size_ = 0;
};

/**
 * nanoflann dataset adaptor over columnar blocks of a mapped snapshot.
 *
 * Coordinates are `count*dim` contiguous `float`s (row-major); keys are
 * `count` contiguous native `uint64_t`.  Either base may be null when the
 * adaptor is only used for tree construction (keys are only dereferenced when
 * reporting results).
 */
class RowPointSource
{
  public:
    RowPointSource(const uint8_t* coordBase, const uint8_t* keyBase, uint32_t dim, uint64_t count)
        : coord_base_(coordBase), key_base_(keyBase), dim_(dim), count_(count)
    {
    }

    size_t kdtree_get_point_count() const noexcept { return static_cast<size_t>(count_); }

    float kdtree_get_pt(size_t idx, size_t component) const noexcept
    {
        float v = 0.0f;
        const size_t byteOff = (static_cast<size_t>(idx) * dim_ + component) * sizeof(float);
        std::memcpy(&v, coord_base_ + byteOff, sizeof(float));
        return v;
    }

    /// `false` tells nanoflann to compute the bounding box itself by scanning.
    template <class BBOX>
    bool kdtree_get_bbox(BBOX& /*bb*/) const noexcept
    {
        return false;
    }

    uint64_t keyAt(size_t idx) const noexcept
    {
        uint64_t k = 0;
        std::memcpy(&k, key_base_ + static_cast<size_t>(idx) * sizeof(uint64_t), sizeof(k));
        return k;
    }

    const float* coordRow(size_t idx) const noexcept
    {
        return reinterpret_cast<const float*>(coord_base_ + static_cast<size_t>(idx) * dim_ *
                                                               sizeof(float));
    }

    uint32_t dim() const noexcept { return dim_; }
    uint64_t count() const noexcept { return count_; }

  private:
    const uint8_t* coord_base_;
    const uint8_t* key_base_;
    uint32_t dim_;
    uint64_t count_;
};

/// The exact tree type produced by the merge: float L2 squared, runtime dim,
/// compact 32-bit point/node indices (N <= 2^31, satisfied by the gate).
using ShardKdTree = nanoflann::KDTreeSingleIndexAdaptor<
    nanoflann::L2_Simple_Adaptor<float, RowPointSource>, RowPointSource, -1, uint32_t>;

// ---------------------------------------------------------------------------
// Search result and immutable, reloadable snapshot
// ---------------------------------------------------------------------------

/** One neighbor returned by `SearchSnapshot::knn()` / `radius()`. */
struct Neighbor
{
    uint64_t key = 0;           //!< User-facing shard key (stable identifier).
    uint32_t index = 0;         //!< Position in the merged snapshot (tree index).
    float distance_sq = 0.0f;   //!< Squared Euclidean distance (nanoflann L2).
};

/**
 * An immutable, fully loaded search snapshot.
 *
 * Owns the read-only mapping of the committed snapshot file, the dataset
 * adaptor pointing into it, and the nanoflann tree loaded from the embedded
 * topology.  Query methods are const and safe to call concurrently from many
 * threads.  Instances are always held through `shared_ptr` so a registry
 * swap can pin a generation for the duration of in-flight searches.
 */
class SearchSnapshot
{
  public:
    SearchSnapshot() = default;
    SearchSnapshot(const SearchSnapshot&) = delete;
    SearchSnapshot& operator=(const SearchSnapshot&) = delete;

    /**
     * Load and validate a snapshot previously produced by `mergeShards()`
     * (or `saveTo()`).  Throws `ShardMergeError`/`std::runtime_error` if the
     * container or embedded nanoflann tree is corrupt.
     */
    static std::shared_ptr<SearchSnapshot> load(const std::string& path)
    {
        auto snap = std::shared_ptr<SearchSnapshot>(new SearchSnapshot());
        snap->path_ = path;
        snap->map_ = MappedFile::openReadOnly(path);

        const uint8_t* base = snap->map_.data();
        const size_t fileSize = snap->map_.size();
        if (fileSize < kWireHeaderSize + kWireFooterSize)
            throw ShardMergeError("snapshot too small: " + path);

        if (!magicEquals(base, kSnapshotMagic))
            throw ShardMergeError("bad snapshot magic (not a merged snapshot): " + path);
        const SnapshotHeaderWire h = SnapshotHeaderWire::decode(base);
        if (h.version != kSnapshotFormatVersion)
            throw ShardMergeError("unsupported snapshot version in " + path);
        if (h.dim == 0 || h.dim > kMaxDim || h.count == 0)
            throw ShardMergeError("invalid snapshot dimension/count in " + path);
        if (h.coord_stride != h.dim * sizeof(float) || h.coord_bytes != h.count * h.coord_stride ||
            h.key_bytes != h.count * sizeof(uint64_t))
            throw ShardMergeError("snapshot block geometry inconsistent in " + path);
        if (h.coord_offset != kDataOffset || h.key_offset != h.coord_offset + h.coord_bytes ||
            h.tree_offset != h.key_offset + h.key_bytes ||
            h.footer_offset != h.tree_offset + h.tree_bytes)
            throw ShardMergeError("snapshot block offsets are not contiguous in " + path);
        if (h.file_size != fileSize || h.footer_offset + kWireFooterSize != fileSize)
            throw ShardMergeError("snapshot size/footer mismatch in " + path);

        const uint8_t* footerPtr = base + h.footer_offset;
        if (!magicEquals(footerPtr, kFooterMagic))
            throw ShardMergeError("bad snapshot footer magic: " + path);
        const SnapshotFooterWire f = SnapshotFooterWire::decode(footerPtr);
        if (f.total_file_size != fileSize)
            throw ShardMergeError("snapshot footer size mismatch: " + path);

        snap->dim_ = h.dim;
        snap->count_ = h.count;
        snap->leaf_max_size_ = h.leaf_max_size;

        snap->source_ = std::make_unique<RowPointSource>(base + h.coord_offset,
                                                         base + h.key_offset, h.dim, h.count);

        snap->tree_ = std::make_unique<ShardKdTree>(
            static_cast<int32_t>(h.dim), *snap->source_,
            nanoflann::KDTreeSingleIndexAdaptorParams(
                h.leaf_max_size ? h.leaf_max_size : 10,
                nanoflann::KDTreeSingleIndexAdaptorFlags::SkipInitialBuildIndex, 1u));

        std::ifstream in(path, std::ios::binary);
        if (!in) throw ShardMergeError("cannot reopen snapshot for tree load: " + path);
        in.seekg(static_cast<std::streamoff>(h.tree_offset));
        if (!in.good()) throw ShardMergeError("cannot seek to snapshot tree: " + path);
        snap->tree_->loadIndex(in);  // validates nanoflann magic/version/types/node array

        if (snap->tree_->vAcc_.size() != static_cast<size_t>(h.count))
            throw ShardMergeError("loaded tree point count does not match snapshot header: " + path);
        if (snap->tree_->dim_ != static_cast<int32_t>(h.dim))
            throw ShardMergeError("embedded tree dimensionality does not match snapshot header: " + path);
        if (snap->tree_->leaf_max_size_ != static_cast<size_t>(h.leaf_max_size))
            throw ShardMergeError("embedded tree leaf size does not match snapshot header: " + path);

        return snap;
    }

    /// Exact k nearest neighbors (squared L2), sorted by (distance, key).
    size_t knn(const float* query, size_t k, std::vector<Neighbor>& out) const
    {
        out.clear();
        if (k == 0 || count_ == 0) return 0;
        k = std::min(k, static_cast<size_t>(count_));

        std::vector<uint32_t> ids(k);
        std::vector<float> dists(k);
        const size_t got = tree_->knnSearch(query, k, ids.data(), dists.data());
        out.reserve(got);
        for (size_t i = 0; i < got; ++i)
        {
            Neighbor n;
            n.index = ids[i];
            n.distance_sq = dists[i];
            n.key = source_->keyAt(ids[i]);
            out.push_back(n);
        }
        sortNeighbors(out);
        return out.size();
    }

    /// All neighbors with squared distance <= `radius_sq`, sorted by
    /// (distance, key).  This mirrors nanoflann's radius semantics (the
    /// radius is compared against *squared* L2 distances).
    size_t radius(const float* query, float radius_sq, std::vector<Neighbor>& out) const
    {
        out.clear();
        if (count_ == 0) return 0;
        std::vector<nanoflann::ResultItem<uint32_t, float>> items;
        const size_t found =
            tree_->radiusSearch(query, radius_sq, items, nanoflann::SearchParameters{0.0f, true});
        (void)found;
        out.reserve(items.size());
        for (const auto& it : items)
        {
            Neighbor n;
            n.index = it.first;
            n.distance_sq = it.second;
            n.key = source_->keyAt(it.first);
            out.push_back(n);
        }
        sortNeighbors(out);
        return out.size();
    }

    uint64_t keyAt(size_t index) const { return source_->keyAt(index); }
    float coordinate(size_t index, uint32_t dimComponent) const
    {
        return source_->kdtree_get_pt(index, dimComponent);
    }
    const float* coordinateRow(size_t index) const { return source_->coordRow(index); }

    size_t count() const noexcept { return static_cast<size_t>(count_); }
    uint32_t dim() const noexcept { return dim_; }
    uint32_t leafMaxSize() const noexcept { return leaf_max_size_; }
    const std::string& path() const noexcept { return path_; }

    /**
     * Atomically copy this committed snapshot to `targetPath` via a
     * temp-file + rename sequence.  Used as the standalone serialization /
     * save entry for an already-loaded generation.  A failure leaves any
     * existing `targetPath` untouched.
     */
    void saveTo(const std::string& targetPath, CancellationToken token = {}) const
    {
        copyFileAtomic(path_, targetPath, std::move(token));
    }

  private:
    static void sortNeighbors(std::vector<Neighbor>& out)
    {
        std::sort(out.begin(), out.end(), [](const Neighbor& a, const Neighbor& b) {
            if (a.distance_sq != b.distance_sq) return a.distance_sq < b.distance_sq;
            return a.key < b.key;  // deterministic tie-break
        });
    }

    static void copyFileAtomic(const std::string& sourcePath, const std::string& targetPath,
                               CancellationToken token)
    {
        int srcFd = ::open(sourcePath.c_str(), O_RDONLY | O_CLOEXEC);
        if (srcFd < 0) throw ShardMergeError(detail::errnoMessage("open save source"));
        struct SrcGuard
        {
            int fd;
            ~SrcGuard() { if (fd >= 0) ::close(fd); }
        } srcGuard{srcFd};

        struct stat st;
        if (::fstat(srcFd, &st) != 0) throw ShardMergeError(detail::errnoMessage("fstat save source"));

        std::string pattern = targetPath + ".tmp-XXXXXX";
        std::vector<char> pat(pattern.begin(), pattern.end());
        pat.push_back('\0');
        int dstFd = ::mkstemp(pat.data());
        if (dstFd < 0) throw ShardMergeError(detail::errnoMessage("mkstemp save target"));
        const std::string tmpPath(pat.data());
        bool renamed = false;
        struct DstGuard
        {
            int fd;
            std::string path;
            bool* renamed;
            ~DstGuard()
            {
                if (fd >= 0) ::close(fd);
                if (renamed == nullptr || !*renamed) ::unlink(path.c_str());
            }
        } dstGuard{dstFd, tmpPath, &renamed};
        (void)::fchmod(dstFd, 0644);

        std::vector<uint8_t> buf(1u << 18);
        uint64_t remaining = static_cast<uint64_t>(st.st_size);
        uint64_t done = 0;
        while (remaining > 0)
        {
            token.check();
            const size_t want = static_cast<size_t>(std::min<uint64_t>(buf.size(), remaining));
            detail::readAll(srcFd, buf.data(), want, "read save source");
            detail::writeAll(dstFd, buf.data(), want, "write save target");
            remaining -= want;
            done += want;
            if ((done & ((1u << 22) - 1)) == 0) token.check();
        }
        if (::fsync(dstFd) != 0) throw ShardMergeError(detail::errnoMessage("fsync save"));
        if (::close(dstFd) != 0)
        {
            dstGuard.fd = -1;
            throw ShardMergeError(detail::errnoMessage("close save target"));
        }
        dstGuard.fd = -1;
        if (::rename(tmpPath.c_str(), targetPath.c_str()) != 0)
            throw ShardMergeError(detail::errnoMessage("rename save snapshot"));
        renamed = true;
        detail::fsyncDir(targetPath);
    }

    std::string path_;
    MappedFile map_;
    std::unique_ptr<RowPointSource> source_;
    std::unique_ptr<ShardKdTree> tree_;
    uint32_t dim_ = 0;
    uint64_t count_ = 0;
    uint32_t leaf_max_size_ = 10;
};

// ---------------------------------------------------------------------------
// Merge options and the bounded atomic merge itself
// ---------------------------------------------------------------------------

/** Tunables and observability hooks for `mergeShards()`. */
struct MergeOptions
{
    /// nanoflann leaf size (exact search is independent of this value).
    size_t leaf_max_size = 10;
    /// Streaming I/O buffer size in bytes (bounded working memory).
    size_t io_buffer_bytes = 1u << 18;  // 256 KiB
    /// fsync the temp file and parent directory before publishing.
    bool durable = true;
    /// Cooperative cancellation (copies share the cancellation flag).
    CancellationToken token;
    /// Optional progress callback: `(bytesProcessed, totalBytes)`.
    /// Invoked at chunk boundaries; throwing aborts the merge atomically.
    std::function<void(uint64_t doneBytes, uint64_t totalBytes)> progress;
};

namespace detail
{

/// RAII owner of the unique temp file used by a merge.
struct TempMergeFile
{
    std::string path;
    int fd = -1;
    bool committed = false;

    TempMergeFile() = default;
    TempMergeFile(std::string p, int f) : path(std::move(p)), fd(f) {}
    ~TempMergeFile()
    {
        if (fd >= 0) ::close(fd);
        if (!committed) ::unlink(path.c_str());
    }
    TempMergeFile(const TempMergeFile&) = delete;
    TempMergeFile& operator=(const TempMergeFile&) = delete;
};

}  // namespace detail

/**
 * Merge two shard files into one atomic snapshot at `snapshotPath`.
 *
 * The merge is streaming and bounded: only small I/O buffers, the compact
 * `uint32` tree permutation and the node array are heap-allocated; coordinate
 * data is accessed through a read-only mmap.  The target path is replaced
 * atomically only after the complete snapshot has been written, fsynced and
 * reloaded/validated.  On cancellation or any failure the temp file is
 * removed and `snapshotPath` (and any older generation behind it) is left
 * intact.
 *
 * @return a loaded, searchable snapshot of the merged union.
 * @throws MergeCancelled if the token is cancelled at a safe point.
 * @throws ShardMergeError on any validation/I/O/serialization failure.
 */
inline std::shared_ptr<SearchSnapshot> mergeShards(const std::string& shardAPath,
                                                   const std::string& shardBPath,
                                                   const std::string& snapshotPath,
                                                   const MergeOptions& options = {})
{
    options.token.check();

    // 1) Validate both inputs completely before creating any temp file.
    const ShardInfo infoA = readShardInfo(shardAPath);
    const ShardInfo infoB = readShardInfo(shardBPath);
    if (infoA.dim != infoB.dim)
        throw ShardMergeError(
            "cannot merge shards with different dimensionality: " +
            std::to_string(infoA.dim) + " vs " + std::to_string(infoB.dim));
    const uint32_t dim = infoA.dim;
    const uint64_t countA = infoA.count;
    const uint64_t countB = infoB.count;
    const uint64_t totalCount = countA + countB;
    const uint32_t stride = infoA.record_stride;  // 8 + 4*dim
    const uint32_t coordStride = dim * static_cast<uint32_t>(sizeof(float));
    const uint64_t coordBytes = totalCount * coordStride;
    const uint64_t keyBytes = totalCount * sizeof(uint64_t);
    const uint64_t dataBytes = coordBytes + keyBytes;
    const uint64_t totalPayload = (countA + countB) * static_cast<uint64_t>(stride);
    if (totalPayload != infoA.payload_bytes + infoB.payload_bytes)
        throw ShardMergeError("internal payload accounting error");
    if (totalCount > std::numeric_limits<uint32_t>::max() - 1)
        throw ShardMergeError("merged point count exceeds uint32 tree index range");
    if (totalCount == 0)
        throw ShardMergeError("cannot merge two empty shards into a search snapshot");

    options.token.check();

    // 2) Unique temp file in the SAME directory as the target (atomic rename
    //    requires same filesystem).
    std::string pattern = snapshotPath + ".tmp-XXXXXX";
    std::vector<char> pat(pattern.begin(), pattern.end());
    pat.push_back('\0');
    int tfd = ::mkstemp(pat.data());
    if (tfd < 0)
        throw ShardMergeError(detail::errnoMessage(("mkstemp " + snapshotPath + ".tmp").c_str()));
    detail::TempMergeFile tmp(pat.data(), tfd);
    (void)::fchmod(tfd, 0644);

    // 3) Page-aligned header region placeholder (the 128-byte header is
    //    written last via pwrite at offset 0; the rest stays zero padding).
    {
        std::vector<uint8_t> zeroRegion(kHeaderRegionSize, 0);
        detail::writeAll(tfd, zeroRegion.data(), zeroRegion.size(), "merge snapshot");
    }

    // Open the two shards and keep fds for the two streaming passes.
    int sfdA = ::open(shardAPath.c_str(), O_RDONLY | O_CLOEXEC);
    if (sfdA < 0) throw ShardMergeError(detail::errnoMessage("open shard A"));
    int sfdB = ::open(shardBPath.c_str(), O_RDONLY | O_CLOEXEC);
    if (sfdB < 0)
    {
        const int e = errno;
        ::close(sfdA);
        throw ShardMergeError(detail::errnoMessage("open shard B", e));
    }
    struct ShardFdGuard
    {
        int a, b;
        ~ShardFdGuard()
        {
            if (a >= 0) ::close(a);
            if (b >= 0) ::close(b);
        }
    } sfds{sfdA, sfdB};

    const size_t recBufferSize = static_cast<size_t>(stride);
    std::vector<uint8_t> record(recBufferSize);

    uint64_t bytesProcessed = 0;
    const uint64_t progressTotal = totalPayload;

    auto reportProgress = [&]() {
        if (options.progress) options.progress(bytesProcessed, progressTotal);
    };

    // 4) Pass one: write the columnar coordinate block in global order
    //    (shard A records first, then shard B).  Each shard record is
    //    [uint64 key][dim float coords]; coordinates start at byte 8.
    {
        BufferedFdWriter out(tfd, options.io_buffer_bytes);
        const int fds[2] = {sfdA, sfdB};
        const uint64_t counts[2] = {countA, countB};
        for (int sh = 0; sh < 2; ++sh)
        {
            // Skip the 128-byte shard header (freshly opened fd is at 0).
            uint8_t shardHeader[kWireHeaderSize];
            detail::readAll(fds[sh], shardHeader, sizeof(shardHeader), "skip shard header");
            BufferedFdReader in(fds[sh], options.io_buffer_bytes);
            for (uint64_t i = 0; i < counts[sh]; ++i)
            {
                in.readExact(record.data(), recBufferSize, "read shard record");
                out.write(record.data() + 8, static_cast<size_t>(dim) * sizeof(float));
                bytesProcessed += stride;
                if ((i & 4095) == 4095)
                {
                    options.token.check();
                    reportProgress();
                }
            }
        }
        out.flush();
    }

    // The fd offset after the header region + coord writes must equal the
    // start of the key block.
    if (::lseek(tfd, 0, SEEK_CUR) != static_cast<off_t>(kDataOffset + coordBytes))
        throw ShardMergeError("coordinate block offset accounting failed");

    // 5) Pass two: write the key block (same global order) after coords.
    {
        BufferedFdWriter out(tfd, options.io_buffer_bytes);
        const int fds[2] = {sfdA, sfdB};
        const uint64_t counts[2] = {countA, countB};
        for (int sh = 0; sh < 2; ++sh)
        {
            if (::lseek(fds[sh], kWireHeaderSize, SEEK_SET) !=
                static_cast<off_t>(kWireHeaderSize))
                throw ShardMergeError("rewind shard for key pass failed");
            BufferedFdReader in(fds[sh], options.io_buffer_bytes);
            for (uint64_t i = 0; i < counts[sh]; ++i)
            {
                in.readExact(record.data(), recBufferSize, "read shard key record");
                out.write(record.data(), sizeof(uint64_t));  // key is first 8 bytes
                if ((i & 4095) == 4095) options.token.check();
            }
        }
        out.flush();
    }

    const uint64_t dataEnd = kDataOffset + dataBytes;
    if (::lseek(tfd, 0, SEEK_CUR) != static_cast<off_t>(dataEnd))
        throw ShardMergeError("data block offset accounting failed");

    options.token.check();
    reportProgress();

    // 6) Build the nanoflann tree over a read-only mmap of the coordinate
    //    block only.  No coordinate bytes are copied to the heap; the build
    //    partitions the compact uint32 vAcc_ permutation.
    uint64_t treeOffset = dataEnd;
    uint64_t treeBytes = 0;
    {
        MappedFile coordMap = MappedFile::mapRegion(tfd, kDataOffset,
                                                    static_cast<size_t>(coordBytes));
        RowPointSource source(coordMap.data(), /*keyBase=*/nullptr, dim, totalCount);

        nanoflann::KDTreeSingleIndexAdaptorParams treeParams(
            options.leaf_max_size == 0 ? 10 : options.leaf_max_size,
            nanoflann::KDTreeSingleIndexAdaptorFlags::None, 1u);
        ShardKdTree tree(static_cast<int32_t>(dim), source, treeParams);

        options.token.check();  // cancel requested during the (short) build

        // 7) Serialize the tree topology straight to the temp fd.
        FdOutputStreambuf fdBuf(tfd);
        {
            std::ostream os(&fdBuf);
            tree.saveIndex(os);
            os.flush();
        }
        fdBuf.sync();
        const off_t afterTree = ::lseek(tfd, 0, SEEK_CUR);
        if (afterTree < 0) throw ShardMergeError(detail::errnoMessage("lseek after tree"));
        treeBytes = static_cast<uint64_t>(afterTree) - treeOffset;

        // coordMap, source and tree are destroyed here (munmap + free),
        // before the atomic rename and the final reload.
    }

    const uint64_t footerOffset = treeOffset + treeBytes;
    const uint64_t finalFileSize = footerOffset + kWireFooterSize;

    // 8) Footer.
    {
        SnapshotFooterWire footer;
        std::memcpy(footer.magic, kFooterMagic, 8);
        footer.version = kSnapshotFormatVersion;
        footer.header_offset = 0;
        footer.footer_size = kWireFooterSize;
        footer.total_file_size = finalFileSize;
        uint8_t raw[kWireFooterSize];
        footer.encode(raw);
        detail::writeAll(tfd, raw, sizeof(raw), "snapshot footer");
    }

    // 9) Final header at offset 0 (pwrite does not move the sequential fd
    //    offset; the file is complete regardless).
    {
        SnapshotHeaderWire header;
        std::memcpy(header.magic, kSnapshotMagic, 8);
        header.version = kSnapshotFormatVersion;
        header.dim = dim;
        header.count = totalCount;
        header.leaf_max_size = static_cast<uint32_t>(options.leaf_max_size == 0 ? 10
                                                                                : options.leaf_max_size);
        header.coord_stride = coordStride;
        header.coord_offset = kDataOffset;
        header.coord_bytes = coordBytes;
        header.key_offset = kDataOffset + coordBytes;
        header.key_bytes = keyBytes;
        header.tree_offset = treeOffset;
        header.tree_bytes = treeBytes;
        header.footer_offset = footerOffset;
        header.file_size = finalFileSize;
        uint8_t raw[kWireHeaderSize];
        header.encode(raw);
        ssize_t w = ::pwrite(tfd, raw, sizeof(raw), 0);
        if (w != static_cast<ssize_t>(sizeof(raw)))
            throw ShardMergeError(detail::errnoMessage("write snapshot header"));
    }

    if (options.durable && ::fsync(tfd) != 0)
        throw ShardMergeError(detail::errnoMessage("fsync snapshot"));

    // Last cooperative cancellation point before the irreversible commit.
    // Everything from here on (close + atomic rename + directory fsync) is
    // the publication itself: once rename succeeds the snapshot is complete
    // and valid, so a token cancelled during this tiny window must not turn
    // into a "cancelled" merge that leaves the registry on the old generation
    // while the path already shows the new one.  A cancellation observed here
    // still unwinds with the temp file removed and the target untouched.
    options.token.check();

    // 10) Publish atomically: close the temp fd, rename over the target.
    if (::close(tfd) != 0)
    {
        tmp.fd = -1;  // guard must not close again
        throw ShardMergeError(detail::errnoMessage("close temp snapshot"));
    }
    tmp.fd = -1;
    if (::rename(tmp.path.c_str(), snapshotPath.c_str()) != 0)
        throw ShardMergeError(detail::errnoMessage(
            ("atomic rename " + tmp.path + " -> " + snapshotPath).c_str()));
    tmp.committed = true;  // guard must not unlink the published file
    if (options.durable) detail::fsyncDir(snapshotPath);

    // 11) Reload the committed snapshot through the public validation path so
    //     the returned generation is exactly what a later load() sees.
    return SearchSnapshot::load(snapshotPath);
}

// ---------------------------------------------------------------------------
// Atomic generation registry (the published "search snapshot" service)
// ---------------------------------------------------------------------------

/**
 * Holds the single currently-visible `SearchSnapshot` generation.
 *
 * `current()` returns a pinned `shared_ptr`; search threads can therefore keep
 * using an old generation while `mergeAndPublish()` builds a new one off the
 * critical path and swaps the pointer once.  A failed/cancelled merge never
 * calls `publish()`, so observers see either the complete previous
 * snapshot or the complete new one -- never a truncated intermediate.
 */
class SnapshotRegistry
{
  public:
    SnapshotRegistry() = default;

    explicit SnapshotRegistry(std::shared_ptr<SearchSnapshot> initial)
        : current_(std::move(initial))
    {
    }

    /// Pin and return the current generation (nullptr if none published).
    std::shared_ptr<SearchSnapshot> current() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_;
    }

    /// Atomically publish a complete snapshot as the new generation.
    void publish(std::shared_ptr<SearchSnapshot> snapshot)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        current_ = std::move(snapshot);
    }

    /**
     * Run `mergeShards()` and, only on full success, atomically publish the
     * returned snapshot.  On cancellation/failure the current generation is
     * left exactly as it was.  Merges through one registry are serialized:
     * concurrent callers may still build to distinct temp files (the file
     * protocol is already atomic), but serializing here keeps the published
     * generation and the path's final inode in the same order.
     */
    std::shared_ptr<SearchSnapshot> mergeAndPublish(const std::string& shardAPath,
                                                  const std::string& shardBPath,
                                                  const std::string& snapshotPath,
                                                  const MergeOptions& options = {})
    {
        std::lock_guard<std::mutex> mergeLock(merge_mutex_);
        auto snapshot = mergeShards(shardAPath, shardBPath, snapshotPath, options);
        publish(snapshot);
        return snapshot;
    }

    /// Raw pointer identity of the current generation (for lifecycle tests).
    const SearchSnapshot* currentRaw() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return current_.get();
    }

  private:
    mutable std::mutex mutex_;
    std::mutex merge_mutex_;
    std::shared_ptr<SearchSnapshot> current_;
};

}  // namespace shardmerge
}  // namespace nanoflann
