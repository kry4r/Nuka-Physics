#pragma once
// Data-owned persistent and scratch device arenas with deterministic 256B layout.

#include <cstdint>
#include <vector>

#include "phi/backend.hpp"   // BufferType, Buffer
#include "nk/model/generated/field_ids.hpp"
#include "nk/model/generated/arena_layout.hpp"

namespace nuka::nk {

struct ModelCapacities;  // nk/model/model.hpp

class Arena {
public:
    Arena() = default;
    ~Arena();
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    Arena(Arena&&) noexcept;
    Arena& operator=(Arena&&) noexcept;

    // Allocate the arena buffers from the capacities and lay out + memset(0)
    // every data-owned field. Returns Ok / OutOfMemory / Failed.
    phi::Status Allocate(phi::BufferType* bt, const ModelCapacities& caps);
    phi::Status Allocate(phi::BufferType* bt, const ModelCapacities& caps,
                         const phi::OpCall* calls, int call_count,
                         bool allow_aliasing);

    // Device base pointer of a field's segment (null if the field is not data-
    // owned or Arena is unallocated).
    void* Ptr(FieldId id) const;
    template <class T> T* Ptr(FieldId id) const { return static_cast<T*>(Ptr(id)); }

    // Zero every data-owned field (used by Reset / construction). No-op if
    // unallocated.
    phi::Status ZeroAll();

    // Host->field upload/download via BufferI at a segment-relative byte offset.
    bool UploadField(FieldId id, const void* src, uint64_t bytes,
                     uint64_t byte_offset = 0) const;
    bool DownloadField(FieldId id, void* dst, uint64_t bytes,
                       uint64_t byte_offset = 0) const;
    phi::Status UploadFieldStatus(FieldId id, const void* src, uint64_t bytes,
                                   uint64_t byte_offset = 0) const;
    phi::Status DownloadFieldStatus(FieldId id, void* dst, uint64_t bytes,
                                     uint64_t byte_offset = 0) const;

    // The per-field segment descriptor (one per data-owned field, in FieldId
    // order). Public so the acceptance test can assert determinism.
    struct Segment {
        FieldId  field;
        uint8_t  arena;    // FieldArena as uint8 (Persistent=0/Scratch=1)
        uint64_t offset;   // byte offset within that arena's buffer
        uint64_t bytes;
    };
    const std::vector<Segment>& Segments() const { return segments_; }

    // Computes deterministic segment offsets and totals without allocating.
    static constexpr int kArenaCount = 2;
    static std::vector<Segment> ComputeSegments(const ModelCapacities& caps,
                                                 uint64_t arena_bytes[kArenaCount]);
    static std::vector<Segment> ComputeSegments(const ModelCapacities& caps,
                                                 const phi::OpCall* calls,
                                                 int call_count,
                                                 bool allow_aliasing,
                                                 uint64_t arena_bytes[kArenaCount]);

    phi::Buffer* PersistentBuffer() const { return persistent_; }
    phi::Buffer* ScratchBuffer() const { return scratch_; }
    uint64_t AllocatedBytes(FieldArena arena) const {
        const bool persistent = arena == FieldArena::Persistent;
        if ((persistent ? persistent_ : scratch_) == nullptr) return 0u;
        const uint64_t bytes = arena_bytes_[persistent ? 0 : 1];
        return bytes == 0u ? 256u : bytes;
    }

private:
    void FreeAll();

    phi::Buffer* persistent_ = nullptr;
    phi::Buffer* scratch_    = nullptr;
    uint64_t     arena_bytes_[kArenaCount] = {0, 0};
    std::vector<Segment> segments_;  // FieldId order, data-owned only.
};

} // namespace nuka::nk
