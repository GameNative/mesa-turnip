/*
 * Copyright © 2026 GameNative contributors
 * SPDX-License-Identifier: MIT
 */

/* VK_EXT_mesh_shader through compute dispatches and a vertex stage
 * (TU_MESH_SHADER_COMPUTE, option tu_compute_mesh_shader).
 *
 * The hardware mesh pipeline is not used. Task and mesh shaders are lowered
 * to compute shaders, and the pre-rasterization stage of a mesh pipeline is
 * a generated vertex shader. A mesh draw is recorded into the render pass's
 * draw CS, which is forced to sysmem, as a series of passes separated by a
 * wait for idle and cache maintenance:
 *
 * 1. Task pass (task shader only). The task shader runs as a compute
 *    dispatch over the draw's grid, direct or from the indirect buffer.
 *    Task workgroup t (flat index) writes its payload to
 *    payload + t * payload_stride and a launch record { x, y, z, x * y * z }
 *    to records + t * 16, all zero when it launches nothing. Workgroups at
 *    or past the record capacity share a spare slot.
 *
 * 2. Setup pass (task shader or counts on the GPU). A driver-built compute
 *    shader of one invocation reads the grid (and the draw count for
 *    vkCmdDrawMeshTasksIndirectCountEXT) and, with a task shader, turns the
 *    per-task counts into exclusive prefix sums. It writes the control
 *    block: the total number of mesh workgroups N, the mesh grid, and for
 *    each of TU_MESH_COMPUTE_MAX_CHUNKS chunks an execute flag,
 *    CP_EXEC_CS_INDIRECT arguments and draw arguments. Work that does not
 *    fit sets a sticky overflow word that is reported when the command
 *    buffer is reset or destroyed.
 *
 *    Direct draws without a task shader skip it: N is known when recording
 *    and the number of chunks is exact.
 *
 * 3. For each chunk: mesh pass, then draw pass. Chunks after the first run
 *    under CP_COND_EXEC on their flag when the counts live on the GPU.
 *
 *    Mesh pass: the mesh shader runs as a one-dimensional dispatch of at
 *    most C workgroups. Workgroup i of the chunk based at B is the mesh
 *    workgroup g = B + i of the draw. Without a task shader g is split into
 *    the 3D id over the draw's grid. With one, the task t that launched g is
 *    found by binary search in the prefix sums, and g - prefix[t] is split
 *    over the grid that task t launched. Outputs go to slot i of the output
 *    arena:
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
 * Draws run in submission order; primitive order within a draw follows the
 * chunks. Multiview is not supported.
 *
 * Parameters reach the passes in c0..c(TU_MESH_COMPUTE_CONST_VEC4 - 1),
 * which every shader of the path keeps free:
 *
 *    task:   c0.xy records, c0.zw payload, c1.w draw id, c2.x capacity
 *    mesh:   c0.xy control block, c0.z chunk base, c0.w draw id,
 *            c1.xy output arena, c1.zw payload, c2.xy launch records
 *    vertex: c0.xy output arena
 *    setup:  see tu_mesh_compute_build_setup()
 *
 * The arena is per command buffer, so concurrent submissions do not share
 * it, and is reused by every mesh draw of the command buffer.
 */

#ifndef TU_MESH_COMPUTE_H
#define TU_MESH_COMPUTE_H

#include "tu_common.h"

#include "nir.h"

#define TU_MESH_COMPUTE_MAX_CHUNKS 32
/* Bytes of mesh outputs one chunk may write. */
#define TU_MESH_COMPUTE_OUTPUT_BUDGET (16 * 1024 * 1024)
/* Bytes of launch records and payloads of one draw. */
#define TU_MESH_COMPUTE_TASK_BUDGET (8 * 1024 * 1024)

#define TU_MESH_COMPUTE_PRIMITIVE_ID_SLOT VARYING_SLOT_TEX0

/* Const registers kept free for the parameters, in vec4. */
#define TU_MESH_COMPUTE_CONST_VEC4 4

/* Const file layout, in dwords. */
#define TU_MESH_COMPUTE_TASK_RECORDS 0
#define TU_MESH_COMPUTE_TASK_PAYLOAD 2
#define TU_MESH_COMPUTE_TASK_DRAW_ID 7
#define TU_MESH_COMPUTE_TASK_CAPACITY 8

#define TU_MESH_COMPUTE_MESH_CONTROL 0
#define TU_MESH_COMPUTE_MESH_CHUNK_BASE 2
#define TU_MESH_COMPUTE_MESH_DRAW_ID 3
#define TU_MESH_COMPUTE_MESH_ARENA 4
#define TU_MESH_COMPUTE_MESH_PAYLOAD 6
#define TU_MESH_COMPUTE_MESH_PREFIX 8

#define TU_MESH_COMPUTE_VS_ARENA 0

#define TU_MESH_COMPUTE_SETUP_CONTROL 0
#define TU_MESH_COMPUTE_SETUP_RECORDS 2
#define TU_MESH_COMPUTE_SETUP_GRID 4
#define TU_MESH_COMPUTE_SETUP_CHUNK 6
#define TU_MESH_COMPUTE_SETUP_VERTS_PER_WG 7
#define TU_MESH_COMPUTE_SETUP_CAPACITY 8
#define TU_MESH_COMPUTE_SETUP_DRAW_INDEX 9
#define TU_MESH_COMPUTE_SETUP_COUNT 10
#define TU_MESH_COMPUTE_SETUP_OVERFLOW 12

/* Control block written by the setup pass, in dwords. */
#define TU_MESH_COMPUTE_CB_TOTAL 0
#define TU_MESH_COMPUTE_CB_TASK_COUNT 1
#define TU_MESH_COMPUTE_CB_GRID 4
#define TU_MESH_COMPUTE_CB_CHUNK_FLAGS 8
#define TU_MESH_COMPUTE_CB_DISPATCH                                          \
   (TU_MESH_COMPUTE_CB_CHUNK_FLAGS + TU_MESH_COMPUTE_MAX_CHUNKS)
#define TU_MESH_COMPUTE_CB_DRAW                                              \
   (TU_MESH_COMPUTE_CB_DISPATCH + 4 * TU_MESH_COMPUTE_MAX_CHUNKS)
#define TU_MESH_COMPUTE_CB_DWORDS                                            \
   (TU_MESH_COMPUTE_CB_DRAW + 4 * TU_MESH_COMPUTE_MAX_CHUNKS)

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
                            bool has_task);

bool
tu_nir_lower_fs_for_compute_mesh(nir_shader *fs);

void
tu_mesh_compute_to_compute_stage(nir_shader *nir);

#endif /* TU_MESH_COMPUTE_H */
