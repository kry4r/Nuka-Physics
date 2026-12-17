#pragma once
// CUDA backend operator dispatch table and static registration helpers.

#include <cuda_runtime.h>

#include "phi/backend.hpp"
#include "phi/op_schema.hpp"

namespace nuka::phi {

using OpFn = Status (*)(const ModelView&, const DataView&, const void* params, cudaStream_t stream);

extern OpFn g_ops[static_cast<int>(NkOp::Count)];

OpFn GetCudaOp(NkOp op);
OpFn SetCudaOp(NkOp op, OpFn fn);

#define NK_OP_REG_CONCAT_INNER(a, b) a##b
#define NK_OP_REG_CONCAT(a, b) NK_OP_REG_CONCAT_INNER(a, b)
#define REGISTER_NK_OP(op, fn)                                            \
    namespace {                                                          \
    [[maybe_unused]] const ::nuka::phi::OpFn                             \
        NK_OP_REG_CONCAT(nk_reg_op_, __COUNTER__) =                      \
        (::nuka::phi::SetCudaOp((op), (fn)), (fn));                     \
    }

}  // namespace nuka::phi
