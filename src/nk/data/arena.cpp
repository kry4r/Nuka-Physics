// Data-owned persistent and scratch device arenas.

#include "nk/data/arena.hpp"

#include <utility>

#include "core/checked_size.hpp"
#include "nk/data/scratch_planner.hpp"
#include "nk/model/model.hpp"

namespace nuka::nk {

namespace {

constexpr uint64_t kAlign = 256;
uint64_t AlignUp(uint64_t v) { return CheckedAlignUp(v, kAlign); }

uint8_t ArenaIndex(FieldArena a) {
    switch (a) {
        case FieldArena::Persistent: return 0;
        case FieldArena::Scratch:    return 1;
    }
    return 0;
}

}  // namespace

std::vector<Arena::Segment> Arena::ComputeSegments(const ModelCapacities& caps,
                                                   uint64_t arena_bytes[kArenaCount]) {
    uint64_t cursor[kArenaCount] = {0, 0};
    std::vector<Segment> segs;
    for (int i = 0; i < kFieldCount; ++i) {
        const FieldId id = static_cast<FieldId>(i);
        const FieldLayout& lay = LayoutOf(id);
        if (lay.owner != FieldOwner::Data) {
            continue;
        }
        const uint8_t ai = ArenaIndex(lay.arena);
        const uint64_t count = caps.ElementCount(id);
        const uint64_t bytes = CheckedProduct({count, lay.elem_size});
        const uint64_t off = AlignUp(cursor[ai]);
        segs.push_back(Segment{id, ai, off, bytes});
        cursor[ai] = CheckedAdd(off, bytes);
    }
    for (int a = 0; a < kArenaCount; ++a) {
        arena_bytes[a] = AlignUp(cursor[a]);
    }
    return segs;
}

std::vector<Arena::Segment> Arena::ComputeSegments(const ModelCapacities& caps,
                                                   const phi::OpCall* calls,
                                                   int call_count,
                                                   bool allow_aliasing,
                                                   uint64_t arena_bytes[kArenaCount]) {
    return PlanScratchSegments(caps, calls, call_count, allow_aliasing, arena_bytes);
}

phi::Status Arena::Allocate(phi::BufferType* bt, const ModelCapacities& caps) {
    return Allocate(bt, caps, nullptr, 0, false);
}

phi::Status Arena::Allocate(phi::BufferType* bt, const ModelCapacities& caps,
                            const phi::OpCall* calls, int call_count,
                            bool allow_aliasing) {
    if (bt == nullptr) {
        return phi::Status::Failed;
    }
    if (caps.Validate() != phi::Status::Ok) return phi::Status::InvalidArgument;
    FreeAll();
    segments_ = ComputeSegments(caps, calls, call_count, allow_aliasing, arena_bytes_);

    phi::Buffer** bufs[kArenaCount] = {&persistent_, &scratch_};
    for (int a = 0; a < kArenaCount; ++a) {
        const uint64_t n = arena_bytes_[a] == 0 ? kAlign : arena_bytes_[a];
        phi::Status status = phi::Status::Ok;
        phi::Buffer* b = phi::BufferAlloc(bt, n, &status);
        if (b == nullptr) {
            FreeAll();
            return status;
        }
        *bufs[a] = b;
    }
    const auto status = ZeroAll();
    if (status != phi::Status::Ok) FreeAll();
    return status;
}

void* Arena::Ptr(FieldId id) const {
    if (persistent_ == nullptr) {
        return nullptr;
    }
    for (const Segment& s : segments_) {
        if (s.field != id) {
            continue;
        }
        phi::Buffer* b = (s.arena == 0) ? persistent_ : scratch_;
        return static_cast<uint8_t*>(phi::BufferBase(b)) + s.offset;
    }
    return nullptr;
}

namespace {

phi::Buffer* BufferOfSegment(uint8_t arena, phi::Buffer* p, phi::Buffer* s) {
    return (arena == 0) ? p : s;
}

}  // namespace

bool Arena::UploadField(FieldId id, const void* src, uint64_t bytes, uint64_t byte_offset) const {
    return UploadFieldStatus(id, src, bytes, byte_offset) == phi::Status::Ok;
}

bool Arena::DownloadField(FieldId id, void* dst, uint64_t bytes, uint64_t byte_offset) const {
    return DownloadFieldStatus(id, dst, bytes, byte_offset) == phi::Status::Ok;
}

phi::Status Arena::UploadFieldStatus(FieldId id, const void* src, uint64_t bytes,
                                     uint64_t byte_offset) const {
    if (!persistent_) return phi::Status::Failed;
    if (!src && bytes != 0u) return phi::Status::InvalidArgument;
    for (const auto& segment : segments_) {
        if (segment.field != id) continue;
        if (byte_offset > segment.bytes || bytes > segment.bytes - byte_offset)
            return phi::Status::InvalidArgument;
        auto* buffer = BufferOfSegment(segment.arena, persistent_, scratch_);
        return phi::BufferUpload(buffer, src, segment.offset + byte_offset, bytes);
    }
    return phi::Status::InvalidArgument;
}

phi::Status Arena::DownloadFieldStatus(FieldId id, void* dst, uint64_t bytes,
                                       uint64_t byte_offset) const {
    if (!persistent_) return phi::Status::Failed;
    if (!dst && bytes != 0u) return phi::Status::InvalidArgument;
    for (const auto& segment : segments_) {
        if (segment.field != id) continue;
        if (byte_offset > segment.bytes || bytes > segment.bytes - byte_offset)
            return phi::Status::InvalidArgument;
        auto* buffer = BufferOfSegment(segment.arena, persistent_, scratch_);
        return phi::BufferDownload(buffer, dst, segment.offset + byte_offset, bytes);
    }
    return phi::Status::InvalidArgument;
}

phi::Status Arena::ZeroAll() {
    phi::Buffer* buffers[kArenaCount] = {persistent_, scratch_};
    for (int i = 0; i < kArenaCount; ++i) {
        if (buffers[i] && arena_bytes_[i] != 0u) {
            const auto status = phi::BufferMemset(buffers[i], 0, 0, arena_bytes_[i]);
            if (status != phi::Status::Ok) return status;
        }
    }
    return phi::Status::Ok;
}

void Arena::FreeAll() {
    if (persistent_ != nullptr) { phi::BufferFree(persistent_); persistent_ = nullptr; }
    if (scratch_    != nullptr) { phi::BufferFree(scratch_);    scratch_    = nullptr; }
    arena_bytes_[0] = arena_bytes_[1] = 0;
    segments_.clear();
}

Arena::~Arena() { FreeAll(); }

Arena::Arena(Arena&& o) noexcept
    : persistent_(o.persistent_), scratch_(o.scratch_),
      segments_(std::move(o.segments_)) {
    arena_bytes_[0] = o.arena_bytes_[0];
    arena_bytes_[1] = o.arena_bytes_[1];
    o.persistent_ = o.scratch_ = nullptr;
    o.arena_bytes_[0] = o.arena_bytes_[1] = 0;
}

Arena& Arena::operator=(Arena&& o) noexcept {
    if (this != &o) {
        FreeAll();
        persistent_ = o.persistent_;
        scratch_    = o.scratch_;
        arena_bytes_[0] = o.arena_bytes_[0];
        arena_bytes_[1] = o.arena_bytes_[1];
        segments_ = std::move(o.segments_);
        o.persistent_ = o.scratch_ = nullptr;
        o.arena_bytes_[0] = o.arena_bytes_[1] = 0;
    }
    return *this;
}

} // namespace nuka::nk
