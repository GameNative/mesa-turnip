/*
 * Copyright © 2026 GameNative contributors
 * SPDX-License-Identifier: MIT
 */

/* VK_EXT_mesh_shader through compute dispatches and a vertex stage
 * (TU_MESH_SHADER_COMPUTE, option tu_compute_mesh_shader).
 *
 * The hardware mesh pipeline is not used. A mesh draw becomes a series of
 * passes recorded into the render pass's draw CS, which is forced to
 * sysmem so that it runs once:
 *
 * 1. Task pass (task shader only). The lowered task shader runs as a
 *    compute dispatch over the draw's grid. Task workgroup t (flat index)
 *    writes its payload to payload + t * payload_stride and a launch record
 *    { x, y, z, x * y * z } to records + t * 16, with all four zero when any
 *    dimension is zero.
 *
 * 2. Setup pass (indirect draws or task shader). A driver-built compute
 *    shader of one workgroup reads the indirect arguments or the launch
 *    records and writes the draw's control block: the total number of mesh
 *    workgroups N, the mesh grid, the exclusive prefix sum of the per-task
 *    counts and, for each chunk k, an execute flag, CP_EXEC_CS_INDIRECT
 *    arguments and CP_DRAW_INDIRECT arguments. Direct draws without a task
 *    shader skip it: N and the chunks are known when recording.
 *
 * 3. For each chunk k: mesh pass, then draw pass, both under CP_COND_EXEC
 *    on the chunk's flag when the counts live on the GPU.
 *
 *    Mesh pass: the lowered mesh shader runs as a one-dimensional compute
 *    dispatch of at most C workgroups. Workgroup i of chunk k is the mesh
 *    workgroup g = k * C + i of the draw. Without a task shader, g is split
 *    into the 3D workgroup id over the draw's grid. With one, the task t
 *    is found by binary search in the prefix sums, and g - prefix[t] is
 *    split over the grid that task t launched. The payload is read from
 *    task t's slot. NumWorkgroups and DrawIndex are remapped the same way.
 *    Outputs go to slot i of the output arena:
 *
 *       vertex records     max_vertices   * vtx_stride bytes
 *       primitive records  max_primitives * prim_stride bytes
 *       primitive indices  max_primitives * V * 4 bytes
 *       counts             { vertex count, primitive count }
 *
 *    Outputs that the mesh shader reads back are read from the arena.
 *
 *    Draw pass: a non-indexed draw of C' * P * V vertices, where C' is the
 *    number of workgroups in the chunk, P is max_primitives and V is the
 *    number of vertices per primitive (1, 2 or 3). The generated vertex
 *    shader maps vertex v to workgroup v / (P * V), primitive v / V % P and
 *    corner v % V. Primitives at or past the primitive count and
 *    primitives with CullPrimitiveEXT set get the position (0, 0, 0, -1),
 *    which every clip test rejects. Other corners load the vertex record
 *    named by the primitive's index and the primitive record. Per-primitive
 *    outputs are written on every corner of the primitive and read flat.
 *    Layer, ViewportIndex and PrimitiveShadingRate become vertex outputs,
 *    PrimitiveId becomes a varying the fragment shader reads.
 *
 * Every pass is separated by a wait for idle and a cache flush, and the
 * compute state is re-emitted before the next compute dispatch. Draws run
 * in submission order; primitive order within a draw follows the chunks.
 *
 * The generated vertex shader is a function of the mesh shader alone, so
 * the pre-rasterization pipeline library holds the task, mesh and vertex
 * shaders, and fragment shaders need no relinking. Fragment shaders of a
 * mesh pipeline read per-primitive inputs flat.
 *
 * Parameters reach the task and mesh shaders in c0..c(TU_MESH_AQE_CONST_VEC4
 * - 1), which are reserved for these stages already, and the vertex shader
 * through the same range reserved for it:
 *
 *    task:   c0.xy records, c0.zw payload, c1.xyz grid, c1.w draw id,
 *            c2.x record capacity
 *    mesh:   c0.xy control block, c0.z chunk base, c0.w draw id,
 *            c1.xy arena, c1.zw payload, c2.xy launch records holding
 *            prefix sums
 *    vertex: c0.xy arena
 *
 * The launch records and payloads have room for a fixed number of task
 * workgroups plus one spare slot. Task workgroups past that share the spare
 * slot and their mesh workgroups are not drawn.
 *
 * The output arena is per command buffer, so concurrent submissions do not
 * share it. Its size bounds C. With counts known when recording the number
 * of chunks is exact. With counts on the GPU at most TU_MESH_COMPUTE_MAX_CHUNKS
 * chunks are recorded, and mesh workgroups past
 * TU_MESH_COMPUTE_MAX_CHUNKS * C are not drawn; this is why the mode is not
 * selected by tu_choose_mesh_shader_mode() yet.
 */

#ifndef TU_MESH_COMPUTE_H
#define TU_MESH_COMPUTE_H

#include "tu_common.h"

#include "nir.h"

#define TU_MESH_COMPUTE_MAX_CHUNKS 16
#define TU_MESH_COMPUTE_ARENA_SIZE (32 * 1024 * 1024)

/* Const file layout, in dwords. */
#define TU_MESH_COMPUTE_TASK_RECORDS 0
#define TU_MESH_COMPUTE_TASK_PAYLOAD 2
#define TU_MESH_COMPUTE_TASK_GRID 4
#define TU_MESH_COMPUTE_TASK_DRAW_ID 7
#define TU_MESH_COMPUTE_TASK_CAPACITY 8

#define TU_MESH_COMPUTE_MESH_CONTROL 0
#define TU_MESH_COMPUTE_MESH_CHUNK_BASE 2
#define TU_MESH_COMPUTE_MESH_DRAW_ID 3
#define TU_MESH_COMPUTE_MESH_ARENA 4
#define TU_MESH_COMPUTE_MESH_PAYLOAD 6
#define TU_MESH_COMPUTE_MESH_PREFIX 8

#define TU_MESH_COMPUTE_VS_ARENA 0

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
tu_mesh_compute_layout_init(const nir_shader *mesh, bool has_task,
                            struct tu_mesh_compute_layout *layout);

uint32_t
tu_mesh_compute_chunk_size(const struct tu_mesh_compute_layout *layout);

bool
tu_nir_lower_task_compute(nir_shader *task);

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

#endif /* TU_MESH_COMPUTE_H */
