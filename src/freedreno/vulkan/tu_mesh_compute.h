/*
 * Copyright © 2026 GameNative contributors
 * SPDX-License-Identifier: MIT
 */

/* VK_EXT_mesh_shader through compute dispatches and a vertex stage
 * (TU_MESH_SHADER_COMPUTE, option tu_compute_mesh_shader).
 *
 * The hardware mesh pipeline is not used. Task and mesh shaders are lowered
 * to compute shaders, and the pre-rasterization stage of a mesh pipeline is
 * a generated vertex shader. Every vkCmdDrawMeshTasks*EXT call is recorded
 * into the render pass's draw CS, which is forced to sysmem, as a series of
 * passes separated by a wait for idle and cache maintenance. All the draws
 * of one call (one, drawCount or the draw count) go through the passes
 * together, so recording does not depend on the number of draws.
 *
 * 1. Draw setup. A driver-built compute shader reads the grids of the
 *    draws (a single one written by the CP for direct draws), up to the
 *    draw count, and writes a draw record { x, y, z, prefix } for each,
 *    where prefix is the exclusive prefix sum of x * y * z over the draws.
 *    Without a task shader these are the mesh workgroups; with one they are
 *    the task workgroups, and the shader writes the dispatch arguments of
 *    the task pass.
 *
 * 2. Task pass (task shader only). The task shader runs as one dispatch
 *    over all task workgroups of the call. Workgroup t finds its draw by
 *    binary search in the draw records, writes its payload to
 *    payload + t * payload_stride, its draw index to task_draws + 4 * t and
 *    a launch record { x, y, z, x * y * z } to records + t * 16, all zero
 *    when it launches nothing.
 *
 * 3. Task setup (task shader only). The same scan turns the launch counts
 *    into exclusive prefix sums; their total is the number of mesh
 *    workgroups.
 *
 *    Both setups also prepare the first chunk in the control block: its
 *    base, its CP_EXEC_CS_INDIRECT arguments, its draw arguments and an
 *    execute flag. Work past the memory of the draw sets a sticky overflow
 *    word that is reported when the command buffer is reset or destroyed.
 *
 * 4. Chunks, from a command stream recorded once per call. Each chunk is
 *    called under CP_COND_EXEC on the execute flag, which also skips all
 *    later chunks once it is clear:
 *
 *    Mesh pass: the mesh shader runs as a one-dimensional dispatch of at
 *    most C workgroups. Workgroup i of the chunk based at B is the mesh
 *    workgroup g = B + i of the call. The record that launched g (a task's
 *    launch record, or a draw record without a task shader) is found by
 *    binary search, and g - prefix is split over the grid of that record.
 *    Outputs go to slot i of the output arena:
 *
 *       vertex records     max_vertices   * vtx_stride bytes
 *       primitive records  max_primitives * prim_stride bytes
 *       primitive indices  max_primitives * V * 4 bytes
 *       counts             { vertex count, primitive count }
 *
 *    Draw pass: a non-indexed list draw of C' * P * V vertices, where C' is
 *    the number of workgroups in the chunk, P is max_primitives and V is the
 *    number of vertices per primitive (1, 2 or 3). The generated vertex
 *    shader maps vertex v to slot v / (P * V), primitive v / V % P and
 *    corner v % V. Primitives at or past the primitive count and primitives
 *    with CullPrimitiveEXT set get the position (0, 0, 0, -1), which every
 *    clip test rejects. Per-primitive outputs are written on every corner of
 *    the primitive and read flat; PrimitiveId travels in
 *    TU_MESH_COMPUTE_PRIMITIVE_ID_SLOT.
 *
 *    Advance pass: a one-invocation shader moves the control block to the
 *    next chunk.
 *
 *    Direct draws without a task shader skip the setup: the number of mesh
 *    workgroups is known when recording and the chunks are recorded
 *    directly.
 *
 * Draws run in submission order; primitive order within a call follows the
 * draws and the chunks. Multiview is not supported.
 *
 * Parameters reach the passes in c0..c(TU_MESH_COMPUTE_CONST_VEC4 - 1),
 * which every shader of the path keeps free; the TU_MESH_COMPUTE_* defines
 * below give their dwords.
 *
 * The arena belongs to the command buffer and is reused by all its mesh
 * calls, also when the command buffer is pending more than once
 * (simultaneous use). The device has a single queue that runs command
 * buffers (an emulated second graphics queue submits to it too), so
 * executions never overlap, and every call starts with a wait for idle and
 * rewrites everything it reads in the arena.
 */

#ifndef TU_MESH_COMPUTE_H
#define TU_MESH_COMPUTE_H

#include "tu_common.h"

#include "nir.h"

/* Chunks a call may run. */
#define TU_MESH_COMPUTE_MAX_CHUNKS 128
/* Bytes of mesh outputs one chunk may write. */
#define TU_MESH_COMPUTE_OUTPUT_BUDGET (16 * 1024 * 1024)
/* Bytes of launch records, draw indices and payloads of one call. */
#define TU_MESH_COMPUTE_TASK_BUDGET (8 * 1024 * 1024)
/* Draws one call may run. */
#define TU_MESH_COMPUTE_MAX_DRAWS 65536
/* Task or mesh workgroups one launch counts at most. */
#define TU_MESH_COMPUTE_MAX_LAUNCH (1u << 22)

#define TU_MESH_COMPUTE_PRIMITIVE_ID_SLOT VARYING_SLOT_TEX0

/* Outputs of a vertex shader: 32 varyings, the position and the point
 * size.
 */
#define TU_MESH_COMPUTE_MAX_VS_OUTPUTS 34

/* Const registers kept free for the parameters, in vec4. */
#define TU_MESH_COMPUTE_CONST_VEC4 4

/* Const file layout, in dwords. */
#define TU_MESH_COMPUTE_TASK_RECORDS 0
#define TU_MESH_COMPUTE_TASK_PAYLOAD 2
#define TU_MESH_COMPUTE_TASK_CONTROL 4
#define TU_MESH_COMPUTE_TASK_DRAWS 6
#define TU_MESH_COMPUTE_TASK_DRAW_IDS 8

#define TU_MESH_COMPUTE_MESH_CONTROL 0
#define TU_MESH_COMPUTE_MESH_LAUNCHES 2
#define TU_MESH_COMPUTE_MESH_ARENA 4
#define TU_MESH_COMPUTE_MESH_PAYLOAD 6
#define TU_MESH_COMPUTE_MESH_DRAW_IDS 8

#define TU_MESH_COMPUTE_VS_ARENA 0
/* Test switches of the vertex stage, TU_MESH_COMPUTE_VS_DEGENERATE_CULLED
 * and so on.
 */
#define TU_MESH_COMPUTE_VS_FLAGS 2

/* Primitives that are not drawn become zero-area triangles at a vertex of
 * their workgroup instead of being clipped away.
 */
#define TU_MESH_COMPUTE_VS_DEGENERATE_CULLED (1u << 0)

#define TU_MESH_COMPUTE_SETUP_CONTROL 0
#define TU_MESH_COMPUTE_SETUP_RECORDS 2
#define TU_MESH_COMPUTE_SETUP_GRID 4
#define TU_MESH_COMPUTE_SETUP_COUNT 6
#define TU_MESH_COMPUTE_SETUP_OVERFLOW 8
#define TU_MESH_COMPUTE_SETUP_STRIDE 10
#define TU_MESH_COMPUTE_SETUP_MAX_DRAWS 11
#define TU_MESH_COMPUTE_SETUP_CAPACITY 12

/* Control block, in dwords. */
#define TU_MESH_COMPUTE_CB_MESH_TOTAL 0
#define TU_MESH_COMPUTE_CB_TASK_COUNT 1
#define TU_MESH_COMPUTE_CB_DRAW_COUNT 2
#define TU_MESH_COMPUTE_CB_FLAG 3
#define TU_MESH_COMPUTE_CB_TASK_DISPATCH 4
#define TU_MESH_COMPUTE_CB_DISPATCH 8
#define TU_MESH_COMPUTE_CB_DRAW 12
#define TU_MESH_COMPUTE_CB_BASE 16
#define TU_MESH_COMPUTE_CB_CHUNK 17
#define TU_MESH_COMPUTE_CB_VERTS_PER_WG 18
/* Set by the passes that ran with this control block, for TU_DEBUG=meshdump:
 * the draw setup, the task pass, the task setup, the base + 1 of the last
 * mesh chunk and the number of advances.
 */
#define TU_MESH_COMPUTE_CB_TRACE_DRAWS 19
#define TU_MESH_COMPUTE_CB_TRACE_TASK 20
#define TU_MESH_COMPUTE_CB_TRACE_TASKS 21
#define TU_MESH_COMPUTE_CB_TRACE_MESH 22
#define TU_MESH_COMPUTE_CB_TRACE_ADVANCE 23
/* Arena offsets of the launch records and the payloads. */
#define TU_MESH_COMPUTE_CB_RECORDS_OFFSET 24
#define TU_MESH_COMPUTE_CB_PAYLOAD_OFFSET 25
/* Output slot layout of the call, for TU_DEBUG=meshdump: the arena offset
 * of the outputs, the slot size, the offsets in a slot of the primitive
 * records, the indices and the counts, and the vertex and primitive record
 * strides (low and high 16 bits).
 */
#define TU_MESH_COMPUTE_CB_OUTPUTS_OFFSET 26
#define TU_MESH_COMPUTE_CB_SLOT_SIZE 27
#define TU_MESH_COMPUTE_CB_PRIM_RECORDS 28
#define TU_MESH_COMPUTE_CB_INDICES 29
#define TU_MESH_COMPUTE_CB_COUNTS 30
#define TU_MESH_COMPUTE_CB_STRIDES 31
#define TU_MESH_COMPUTE_CB_DWORDS 32

/* Kinds of driver-built shaders. */
enum tu_mesh_compute_setup {
   /* Draw setup without a task shader. */
   TU_MESH_COMPUTE_SETUP_DRAWS_MESH,
   /* Draw setup with a task shader. */
   TU_MESH_COMPUTE_SETUP_DRAWS_TASK,
   /* Task setup. */
   TU_MESH_COMPUTE_SETUP_TASKS,
   /* Advance to the next chunk. */
   TU_MESH_COMPUTE_SETUP_ADVANCE,
   /* Does nothing; runs the pending draw states before the first pass. */
   TU_MESH_COMPUTE_SETUP_NOP,
   TU_MESH_COMPUTE_SETUP_COUNT_KINDS,
};

/* Role of a shader in the compute mesh path. */
enum tu_mesh_compute_stage {
   TU_MESH_COMPUTE_STAGE_NONE = 0,
   TU_MESH_COMPUTE_STAGE_TASK,
   TU_MESH_COMPUTE_STAGE_MESH,
   TU_MESH_COMPUTE_STAGE_VS,
};

/* Where each mesh output lives in the arena. Offsets are in bytes within a
 * vertex or primitive record, ~0 when the slot is not written.
 */
struct tu_mesh_compute_layout {
   uint16_t max_vertices;
   uint16_t max_primitives;
   uint8_t verts_per_prim;
   uint8_t clip_distance_array_size;
   uint8_t cull_distance_array_size;

   uint32_t vtx_stride;
   uint32_t prim_stride;
   uint32_t vtx_off[VARYING_SLOT_MAX];
   uint32_t prim_off[VARYING_SLOT_MAX];
   /* Components written per slot, for the vertex shader's outputs. */
   uint8_t vtx_comps[VARYING_SLOT_MAX];
   uint8_t prim_comps[VARYING_SLOT_MAX];

   uint32_t prim_records_offset;
   uint32_t indices_offset;
   uint32_t counts_offset;
   uint32_t workgroup_size;

   uint32_t payload_stride;
   bool has_task;
};

void
tu_mesh_compute_layout_init(const nir_shader *mesh, const nir_shader *task,
                            struct tu_mesh_compute_layout *layout);

uint32_t
tu_mesh_compute_chunk_size(const struct tu_mesh_compute_layout *layout);

/* Output slots of the generated vertex shader, which may not exceed what a
 * vertex shader can write (TU_MESH_COMPUTE_MAX_VS_OUTPUTS).
 */
unsigned
tu_mesh_compute_vs_outputs(const struct tu_mesh_compute_layout *layout);

bool
tu_nir_lower_task_compute(nir_shader *task, unsigned payload_stride);

bool
tu_nir_lower_mesh_compute(nir_shader *mesh,
                          const struct tu_mesh_compute_layout *layout);

nir_shader *
tu_mesh_compute_build_vs(const nir_shader_compiler_options *options,
                         const struct tu_mesh_compute_layout *layout);

nir_shader *
tu_mesh_compute_build_setup(const nir_shader_compiler_options *options,
                            enum tu_mesh_compute_setup kind);

bool
tu_nir_lower_fs_for_compute_mesh(nir_shader *fs);

void
tu_mesh_compute_to_compute_stage(nir_shader *nir);

#endif /* TU_MESH_COMPUTE_H */
