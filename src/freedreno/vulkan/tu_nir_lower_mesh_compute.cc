/*
 * Copyright © 2026 GameNative contributors
 * SPDX-License-Identifier: MIT
 */

/* NIR side of the compute mesh path, see tu_mesh_compute.h. All passes run
 * on lowered I/O.
 */

#include "tu_mesh_compute.h"

#include "nir/nir_builder.h"

#define SLOT_BYTES 16
#define UNUSED_OFFSET (~0u)

static nir_def *
const_dword(nir_builder *b, unsigned dword)
{
   return nir_load_const_ir3(b, 1, 32, nir_imm_int(b, 0), .base = dword);
}

static nir_def *
const_ptr(nir_builder *b, unsigned dword)
{
   return nir_pack_64_2x32(b, nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0),
                                                 .base = dword));
}

static nir_def *
load_u32(nir_builder *b, nir_def *base, nir_def *offset, unsigned comps)
{
   return nir_load_global_offset(b, comps, 32, base, offset,
                                 .access = ACCESS_COHERENT,
                                 .align_mul = 4);
}

static void
store_u32(nir_builder *b, nir_def *value, nir_def *base, nir_def *offset,
          unsigned write_mask)
{
   nir_store_global_offset(b, value, base, offset,
                           .write_mask = write_mask,
                           .access = ACCESS_COHERENT,
                           .align_mul = 4);
}

static nir_def *
is_first_invocation(nir_builder *b)
{
   return nir_ieq_imm(b, nir_load_local_invocation_index(b), 0);
}

static unsigned
vertices_per_primitive(const nir_shader *mesh)
{
   switch (mesh->info.mesh.primitive_type) {
   case MESA_PRIM_POINTS:
      return 1;
   case MESA_PRIM_LINES:
      return 2;
   default:
      return 3;
   }
}

static bool
is_mesh_output_access(const nir_intrinsic_instr *intr, bool *per_primitive,
                      bool *store)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_per_vertex_output:
      *per_primitive = false;
      *store = true;
      return true;
   case nir_intrinsic_load_per_vertex_output:
      *per_primitive = false;
      *store = false;
      return true;
   case nir_intrinsic_store_per_primitive_output:
      *per_primitive = true;
      *store = true;
      return true;
   case nir_intrinsic_load_per_primitive_output:
      *per_primitive = true;
      *store = false;
      return true;
   default:
      return false;
   }
}

void
tu_mesh_compute_layout_init(const nir_shader *mesh, const nir_shader *task,
                            struct tu_mesh_compute_layout *l)
{
   memset(l, 0, sizeof(*l));
   for (unsigned i = 0; i < VARYING_SLOT_MAX; i++) {
      l->vtx_off[i] = UNUSED_OFFSET;
      l->prim_off[i] = UNUSED_OFFSET;
   }

   l->max_vertices = mesh->info.mesh.max_vertices_out;
   l->max_primitives = mesh->info.mesh.max_primitives_out;
   l->verts_per_prim = vertices_per_primitive(mesh);
   l->clip_distance_array_size = mesh->info.clip_distance_array_size;
   l->cull_distance_array_size = mesh->info.cull_distance_array_size;
   l->has_task = task != NULL;

   bool vtx_used[VARYING_SLOT_MAX] = {};
   bool prim_used[VARYING_SLOT_MAX] = {};

   nir_foreach_function_impl (impl, mesh) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            bool per_primitive, store;
            if (!is_mesh_output_access(intr, &per_primitive, &store))
               continue;

            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            if (sem.location == VARYING_SLOT_PRIMITIVE_INDICES)
               continue;

            unsigned comps = nir_intrinsic_component(intr) +
                             (store ? util_last_bit(nir_intrinsic_write_mask(intr))
                                    : intr->def.num_components);

            for (unsigned s = 0; s < sem.num_slots; s++) {
               unsigned slot = sem.location + s;
               if (slot >= VARYING_SLOT_MAX)
                  break;
               if (per_primitive) {
                  prim_used[slot] = true;
                  l->prim_comps[slot] = MAX2(l->prim_comps[slot], comps);
               } else {
                  vtx_used[slot] = true;
                  l->vtx_comps[slot] = MAX2(l->vtx_comps[slot], comps);
               }
            }
         }
      }
   }

   /* Slots are assigned in location order, so the slots of an array are
    * contiguous and indirect offsets can step over them.
    */
   for (unsigned slot = 0; slot < VARYING_SLOT_MAX; slot++) {
      if (vtx_used[slot]) {
         l->vtx_off[slot] = l->vtx_stride;
         l->vtx_stride += SLOT_BYTES;
      }
      if (prim_used[slot]) {
         l->prim_off[slot] = l->prim_stride;
         l->prim_stride += SLOT_BYTES;
      }
   }

   l->prim_records_offset = l->max_vertices * l->vtx_stride;
   l->indices_offset = l->prim_records_offset +
                       l->max_primitives * l->prim_stride;
   l->counts_offset = l->indices_offset +
                      l->max_primitives * l->verts_per_prim * 4;
   l->workgroup_size = align(l->counts_offset + 8, 64);

   unsigned payload_size = mesh->info.task_payload_size;
   if (task)
      payload_size = MAX2(payload_size, task->info.task_payload_size);
   l->payload_stride = align(MAX2(payload_size, 4), 16);
}

uint32_t
tu_mesh_compute_chunk_size(const struct tu_mesh_compute_layout *l)
{
   uint32_t chunk = TU_MESH_COMPUTE_OUTPUT_BUDGET / l->workgroup_size;
   return CLAMP(chunk, 1, 65535);
}

/* Converts a stored value to 32-bit components. */
static nir_def *
to_u32(nir_builder *b, nir_def *value, nir_alu_type type)
{
   switch (value->bit_size) {
   case 1:
      return nir_b2i32(b, value);
   case 16:
      return nir_alu_type_get_base_type(type) == nir_type_float
                ? nir_f2f32(b, value)
                : nir_alu_type_get_base_type(type) == nir_type_int
                     ? nir_i2i32(b, value)
                     : nir_u2u32(b, value);
   default:
      return value;
   }
}

static nir_def *
from_u32(nir_builder *b, nir_def *value, unsigned bit_size, nir_alu_type type)
{
   switch (bit_size) {
   case 1:
      return nir_ine_imm(b, value, 0);
   case 16:
      return nir_alu_type_get_base_type(type) == nir_type_float
                ? nir_f2f16(b, value)
                : nir_u2u16(b, value);
   default:
      return value;
   }
}

/* Outputs and the payload live in global memory. */
static bool
lower_barrier_modes(nir_intrinsic_instr *intr)
{
   const nir_variable_mode moved = nir_var_shader_out | nir_var_mem_task_payload;
   nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
   if (!(modes & moved))
      return false;
   nir_intrinsic_set_memory_modes(
      intr, (nir_variable_mode) ((modes & ~moved) | nir_var_mem_global));
   return true;
}

/* Split a linear workgroup index into a 3D id over grid. */
static nir_def *
split_index(nir_builder *b, nir_def *index, nir_def *grid)
{
   nir_def *gx = nir_channel(b, grid, 0);
   nir_def *gy = nir_channel(b, grid, 1);
   nir_def *x = nir_umod(b, index, gx);
   nir_def *yz = nir_udiv(b, index, gx);
   return nir_vec3(b, x, nir_umod(b, yz, gy), nir_udiv(b, yz, gy));
}

/* Task shader. */

static nir_def *
task_index(nir_builder *b)
{
   nir_def *id = nir_load_workgroup_id(b);
   nir_def *grid = nir_load_num_workgroups(b);
   nir_def *gx = nir_channel(b, grid, 0);
   nir_def *gy = nir_channel(b, grid, 1);
   nir_def *t =
      nir_iadd(b, nir_channel(b, id, 0),
               nir_imul(b, gx, nir_iadd(b, nir_channel(b, id, 1),
                                        nir_imul(b, gy, nir_channel(b, id, 2)))));

   /* Workgroups past the capacity share the spare slot at the end, and
    * what they launch is not drawn.
    */
   return nir_umin(b, t, const_dword(b, TU_MESH_COMPUTE_TASK_CAPACITY));
}

static nir_def *
task_payload_offset(nir_builder *b, nir_intrinsic_instr *intr,
                    unsigned payload_stride, unsigned offset_src)
{
   return nir_iadd(b, nir_imul_imm(b, task_index(b), payload_stride),
                   nir_iadd_imm(b, intr->src[offset_src].ssa,
                                nir_intrinsic_base(intr)));
}

static bool
lower_task_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const unsigned payload_stride = *(const unsigned *) data;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_base_workgroup_id:
      nir_def_replace(&intr->def, nir_imm_zero(b, 3, intr->def.bit_size));
      return true;

   case nir_intrinsic_load_draw_id:
      nir_def_replace(&intr->def,
                      const_dword(b, TU_MESH_COMPUTE_TASK_DRAW_ID));
      return true;

   case nir_intrinsic_barrier:
      return lower_barrier_modes(intr);

   case nir_intrinsic_store_task_payload: {
      nir_def *value = intr->src[0].ssa;
      nir_def *base = const_ptr(b, TU_MESH_COMPUTE_TASK_PAYLOAD);
      nir_store_global_offset(b, value, base,
                              task_payload_offset(b, intr, payload_stride, 1),
                              .write_mask = nir_intrinsic_write_mask(intr),
                              .access = ACCESS_COHERENT,
                              .align_mul = nir_intrinsic_align_mul(intr),
                              .align_offset = nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_load_task_payload: {
      nir_def *base = const_ptr(b, TU_MESH_COMPUTE_TASK_PAYLOAD);
      nir_def *value =
         nir_load_global_offset(b, intr->def.num_components,
                                intr->def.bit_size, base,
                                task_payload_offset(b, intr, payload_stride, 0),
                                .access = ACCESS_COHERENT,
                                .align_mul = nir_intrinsic_align_mul(intr),
                                .align_offset = nir_intrinsic_align_offset(intr));
      nir_def_replace(&intr->def, value);
      return true;
   }

   case nir_intrinsic_launch_mesh_workgroups: {
      nir_def *dims = intr->src[0].ssa;
      nir_def *count = nir_imul(b, nir_channel(b, dims, 0),
                                nir_imul(b, nir_channel(b, dims, 1),
                                         nir_channel(b, dims, 2)));
      nir_def *record = nir_vec4(b, nir_channel(b, dims, 0),
                                 nir_channel(b, dims, 1),
                                 nir_channel(b, dims, 2), count);
      record = nir_bcsel(b, nir_ieq_imm(b, count, 0), nir_imm_zero(b, 4, 32),
                         record);

      nir_push_if(b, is_first_invocation(b));
      store_u32(b, record, const_ptr(b, TU_MESH_COMPUTE_TASK_RECORDS),
                nir_imul_imm(b, task_index(b), 16), 0xf);
      nir_pop_if(b, NULL);

      nir_instr_remove(&intr->instr);
      return true;
   }

   default:
      return false;
   }
}

/* Runs after nir_lower_task_shader(), which leaves one launch at the end
 * of the shader and payload accesses with explicit offsets. Run
 * nir_lower_compute_system_values() again afterwards.
 */
bool
tu_nir_lower_task_compute(nir_shader *task, unsigned payload_stride)
{
   /* A workgroup that never reaches the launch launches nothing, and its
    * record must not keep a value from an earlier draw.
    */
   nir_function_impl *impl = nir_shader_get_entrypoint(task);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_push_if(&b, is_first_invocation(&b));
   store_u32(&b, nir_imm_zero(&b, 4, 32),
             const_ptr(&b, TU_MESH_COMPUTE_TASK_RECORDS),
             nir_imul_imm(&b, task_index(&b), 16), 0xf);
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   nir_shader_intrinsics_pass(task, lower_task_intrinsic, nir_metadata_none,
                              &payload_stride);
   return true;
}

/* Mesh shader. */

struct mesh_state {
   const struct tu_mesh_compute_layout *l;
   const nir_instr *hw_workgroup_id;
   nir_def *slot_base;  /* arena address of this workgroup's slot */
   nir_def *workgroup_id;
   nir_def *num_workgroups;
   nir_def *payload_offset;
};

/* Finds the task that launched mesh workgroup g: the last task whose
 * exclusive prefix sum is <= g. The prefix sum replaced the count in the
 * fourth dword of each launch record.
 */
static nir_def *
find_task(nir_builder *b, nir_def *records, nir_def *num_tasks, nir_def *g)
{
   nir_variable *lo = nir_local_variable_create(b->impl, glsl_uint_type(), "lo");
   nir_variable *hi = nir_local_variable_create(b->impl, glsl_uint_type(), "hi");
   nir_store_var(b, lo, nir_imm_int(b, 0), 1);
   nir_store_var(b, hi, num_tasks, 1);

   nir_push_loop(b);
   {
      nir_def *l = nir_load_var(b, lo);
      nir_def *h = nir_load_var(b, hi);
      nir_break_if(b, nir_uge(b, nir_imm_int(b, 1), nir_isub(b, h, l)));

      nir_def *mid = nir_ushr_imm(b, nir_iadd(b, l, h), 1);
      nir_def *prefix = load_u32(b, records,
                                 nir_iadd_imm(b, nir_imul_imm(b, mid, 16), 12), 1);
      nir_def *le = nir_uge(b, g, prefix);
      nir_store_var(b, lo, nir_bcsel(b, le, mid, l), 1);
      nir_store_var(b, hi, nir_bcsel(b, le, h, mid), 1);
   }
   nir_pop_loop(b, NULL);

   return nir_load_var(b, lo);
}

static void
emit_mesh_prologue(nir_builder *b, struct mesh_state *s)
{
   const struct tu_mesh_compute_layout *l = s->l;

   nir_def *hw_id = nir_load_workgroup_id(b);
   s->hw_workgroup_id = nir_def_instr(hw_id);
   nir_def *local = nir_channel(b, hw_id, 0);
   nir_def *g = nir_iadd(b, const_dword(b, TU_MESH_COMPUTE_MESH_CHUNK_BASE),
                         local);
   nir_def *control = const_ptr(b, TU_MESH_COMPUTE_MESH_CONTROL);

   s->slot_base = nir_iadd(b, const_ptr(b, TU_MESH_COMPUTE_MESH_ARENA),
                           nir_u2u64(b, nir_imul_imm(b, local,
                                                     l->workgroup_size)));

   if (l->has_task) {
      nir_def *records = const_ptr(b, TU_MESH_COMPUTE_MESH_PREFIX);
      nir_def *num_tasks =
         load_u32(b, control, nir_imm_int(b, TU_MESH_COMPUTE_CB_TASK_COUNT * 4), 1);
      nir_def *t = find_task(b, records, num_tasks, g);
      nir_def *record = load_u32(b, records, nir_imul_imm(b, t, 16), 4);
      s->num_workgroups = nir_trim_vector(b, record, 3);
      s->workgroup_id = split_index(b, nir_isub(b, g, nir_channel(b, record, 3)),
                                    s->num_workgroups);
      s->payload_offset = nir_imul_imm(b, t, l->payload_stride);
   } else {
      s->num_workgroups =
         load_u32(b, control, nir_imm_int(b, TU_MESH_COMPUTE_CB_GRID * 4), 3);
      s->workgroup_id = split_index(b, g, s->num_workgroups);
      s->payload_offset = nir_imm_int(b, 0);
   }

   /* Nothing is drawn unless SetMeshOutputsEXT runs. */
   nir_push_if(b, is_first_invocation(b));
   store_u32(b, nir_imm_zero(b, 2, 32), s->slot_base,
             nir_imm_int(b, l->counts_offset), 0x3);
   nir_pop_if(b, NULL);
}

static nir_def *
output_offset(nir_builder *b, const struct mesh_state *s,
              nir_intrinsic_instr *intr, bool per_primitive,
              nir_def *index, nir_def *slot_offset)
{
   const struct tu_mesh_compute_layout *l = s->l;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);

   uint32_t record_base = per_primitive ? l->prim_records_offset : 0;
   uint32_t stride = per_primitive ? l->prim_stride : l->vtx_stride;
   uint32_t off = per_primitive ? l->prim_off[sem.location]
                                : l->vtx_off[sem.location];
   assert(off != UNUSED_OFFSET);

   nir_def *offset = nir_iadd_imm(b, nir_imul_imm(b, index, stride),
                                  record_base + off +
                                  nir_intrinsic_component(intr) * 4);
   return nir_iadd(b, offset, nir_imul_imm(b, slot_offset, SLOT_BYTES));
}

static bool
lower_primitive_indices(nir_builder *b, const struct mesh_state *s,
                        nir_intrinsic_instr *intr)
{
   const struct tu_mesh_compute_layout *l = s->l;

   if (intr->intrinsic != nir_intrinsic_store_per_primitive_output) {
      /* Reading the indices back is allowed but unusual; read them from the
       * arena too.
       */
      nir_def *offset = nir_iadd_imm(
         b, nir_imul_imm(b, intr->src[0].ssa, l->verts_per_prim * 4),
         l->indices_offset + nir_intrinsic_component(intr) * 4);
      nir_def *value = load_u32(b, s->slot_base, offset,
                                intr->def.num_components);
      nir_def_replace(&intr->def, from_u32(b, value, intr->def.bit_size,
                                           nir_type_uint));
      return true;
   }

   nir_def *value = nir_u2u32(b, intr->src[0].ssa);
   nir_def *prim = intr->src[1].ssa;
   unsigned component = nir_intrinsic_component(intr);
   unsigned write_mask = nir_intrinsic_write_mask(intr);

   /* An array of vectors (lines, triangles) has one slot per primitive and
    * the offset source steps over primitives.
    */
   prim = nir_iadd(b, prim, intr->src[2].ssa);

   nir_def *offset = nir_iadd_imm(b, nir_imul_imm(b, prim,
                                                  l->verts_per_prim * 4),
                                  l->indices_offset + component * 4);
   store_u32(b, value, s->slot_base, offset, write_mask);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_mesh_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct mesh_state *s = (struct mesh_state *) data;
   const struct tu_mesh_compute_layout *l = s->l;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
      if (&intr->instr == s->hw_workgroup_id)
         return false;
      nir_def_replace(&intr->def, s->workgroup_id);
      return true;

   case nir_intrinsic_load_num_workgroups:
      nir_def_replace(&intr->def, s->num_workgroups);
      return true;

   case nir_intrinsic_load_base_workgroup_id:
      nir_def_replace(&intr->def, nir_imm_zero(b, 3, intr->def.bit_size));
      return true;

   case nir_intrinsic_load_global_invocation_id: {
      nir_def *size = nir_load_workgroup_size(b);
      nir_def *id = nir_iadd(b, nir_imul(b, s->workgroup_id, size),
                             nir_load_local_invocation_id(b));
      nir_def_replace(&intr->def, nir_u2uN(b, id, intr->def.bit_size));
      return true;
   }

   case nir_intrinsic_load_draw_id:
      nir_def_replace(&intr->def,
                      const_dword(b, TU_MESH_COMPUTE_MESH_DRAW_ID));
      return true;

   case nir_intrinsic_load_task_payload: {
      nir_def *offset = nir_iadd(b, s->payload_offset,
                                 nir_iadd_imm(b, intr->src[0].ssa,
                                              nir_intrinsic_base(intr)));
      nir_def *value =
         nir_load_global_offset(b, intr->def.num_components,
                                intr->def.bit_size,
                                const_ptr(b, TU_MESH_COMPUTE_MESH_PAYLOAD),
                                offset,
                                .access = ACCESS_COHERENT,
                                .align_mul = nir_intrinsic_align_mul(intr),
                                .align_offset = nir_intrinsic_align_offset(intr));
      nir_def_replace(&intr->def, value);
      return true;
   }

   case nir_intrinsic_set_vertex_and_primitive_count: {
      nir_def *counts =
         nir_vec2(b, nir_umin(b, intr->src[0].ssa,
                              nir_imm_int(b, l->max_vertices)),
                  nir_umin(b, intr->src[1].ssa,
                           nir_imm_int(b, l->max_primitives)));
      nir_push_if(b, is_first_invocation(b));
      store_u32(b, counts, s->slot_base, nir_imm_int(b, l->counts_offset),
                0x3);
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_barrier:
      return lower_barrier_modes(intr);

   default:
      break;
   }

   bool per_primitive, store;
   if (!is_mesh_output_access(intr, &per_primitive, &store))
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location == VARYING_SLOT_PRIMITIVE_INDICES)
      return lower_primitive_indices(b, s, intr);

   if (store) {
      nir_alu_type type = nir_intrinsic_src_type(intr);
      nir_def *value = to_u32(b, intr->src[0].ssa, type);
      nir_def *offset = output_offset(b, s, intr, per_primitive,
                                      intr->src[1].ssa, intr->src[2].ssa);
      store_u32(b, value, s->slot_base, offset,
                nir_intrinsic_write_mask(intr));
      nir_instr_remove(&intr->instr);
   } else {
      nir_alu_type type = nir_intrinsic_dest_type(intr);
      nir_def *offset = output_offset(b, s, intr, per_primitive,
                                      intr->src[0].ssa, intr->src[1].ssa);
      nir_def *value = load_u32(b, s->slot_base, offset,
                                intr->def.num_components);
      nir_def_replace(&intr->def,
                      from_u32(b, value, intr->def.bit_size, type));
   }
   return true;
}

/* Runs on a mesh shader with lowered I/O after
 * nir_lower_compute_system_values(), so that every workgroup-dependent
 * value comes from load_workgroup_id and load_num_workgroups. Run
 * nir_lower_compute_system_values() again afterwards.
 */
bool
tu_nir_lower_mesh_compute(nir_shader *mesh,
                          const struct tu_mesh_compute_layout *layout)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(mesh);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   struct mesh_state state = { .l = layout };
   emit_mesh_prologue(&b, &state);
   nir_progress(true, impl, nir_metadata_none);

   nir_shader_intrinsics_pass(mesh, lower_mesh_intrinsic, nir_metadata_none,
                              &state);

   mesh->info.outputs_written = 0;
   mesh->info.per_primitive_outputs = 0;
   return true;
}

/* Generated vertex shader. */

static void
store_vs_output(nir_builder *b, nir_def *value, unsigned slot)
{
   nir_io_semantics sem = {};
   sem.location = slot;
   sem.num_slots = 1;

   nir_alu_type type =
      slot == VARYING_SLOT_LAYER || slot == VARYING_SLOT_VIEWPORT ||
            slot == TU_MESH_COMPUTE_PRIMITIVE_ID_SLOT ||
            slot == VARYING_SLOT_PRIMITIVE_SHADING_RATE
         ? nir_type_int32
         : nir_type_float32;

   nir_store_output(b, value, nir_imm_int(b, 0),
                    .base = 0,
                    .write_mask = nir_component_mask(value->num_components),
                    .component = 0,
                    .src_type = type,
                    .io_semantics = sem);
}

nir_shader *
tu_mesh_compute_build_vs(const nir_shader_compiler_options *options,
                         const struct tu_mesh_compute_layout *l)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, options,
                                                  "tu_mesh_compute_vs");
   b.shader->info.io_lowered = true;
   b.shader->info.clip_distance_array_size = l->clip_distance_array_size;
   b.shader->info.cull_distance_array_size = l->cull_distance_array_size;

   const unsigned V = l->verts_per_prim;
   const unsigned PV = l->max_primitives * V;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *wg = nir_udiv_imm(&b, vid, MAX2(PV, 1));
   nir_def *rem = nir_umod_imm(&b, vid, MAX2(PV, 1));
   nir_def *prim = nir_udiv_imm(&b, rem, V);
   nir_def *corner = nir_umod_imm(&b, rem, V);

   nir_def *slot = nir_iadd(&b, const_ptr(&b, TU_MESH_COMPUTE_VS_ARENA),
                            nir_u2u64(&b, nir_imul_imm(&b, wg,
                                                       l->workgroup_size)));
   nir_def *counts = load_u32(&b, slot, nir_imm_int(&b, l->counts_offset), 2);
   nir_def *valid = nir_ult(&b, prim, nir_channel(&b, counts, 1));

   nir_def *prim_base = nir_iadd_imm(&b, nir_imul_imm(&b, prim, l->prim_stride),
                                     l->prim_records_offset);
   if (l->prim_off[VARYING_SLOT_CULL_PRIMITIVE] != UNUSED_OFFSET) {
      nir_def *cull = load_u32(&b, slot,
                               nir_iadd_imm(&b, prim_base,
                                            l->prim_off[VARYING_SLOT_CULL_PRIMITIVE]),
                               1);
      valid = nir_iand(&b, valid, nir_ieq_imm(&b, cull, 0));
   }

   /* Primitives that are not drawn read vertex 0, so that no load leaves
    * the slot.
    */
   nir_def *index = load_u32(&b, slot,
                             nir_iadd_imm(&b, nir_imul_imm(&b, rem, 4),
                                          l->indices_offset),
                             1);
   index = nir_umin(&b, index, nir_imm_int(&b, MAX2(l->max_vertices, 1) - 1));
   index = nir_bcsel(&b, valid, index, nir_imm_int(&b, 0));
   prim_base = nir_bcsel(&b, valid, prim_base,
                         nir_imm_int(&b, l->prim_records_offset));
   nir_def *vtx_base = nir_imul_imm(&b, index, l->vtx_stride);

   for (unsigned s = 0; s < VARYING_SLOT_MAX; s++) {
      if (l->vtx_off[s] == UNUSED_OFFSET || l->vtx_comps[s] == 0)
         continue;

      nir_def *value = load_u32(&b, slot,
                                nir_iadd_imm(&b, vtx_base, l->vtx_off[s]),
                                l->vtx_comps[s]);
      if (s == VARYING_SLOT_POS) {
         value = nir_bcsel(&b, valid, value,
                           nir_imm_vec4(&b, 0.0, 0.0, 0.0, -1.0));
      }
      store_vs_output(&b, value, s);
   }

   if (l->vtx_off[VARYING_SLOT_POS] == UNUSED_OFFSET) {
      store_vs_output(&b, nir_imm_vec4(&b, 0.0, 0.0, 0.0, -1.0),
                      VARYING_SLOT_POS);
   }

   for (unsigned s = 0; s < VARYING_SLOT_MAX; s++) {
      if (l->prim_off[s] == UNUSED_OFFSET || l->prim_comps[s] == 0 ||
          s == VARYING_SLOT_CULL_PRIMITIVE)
         continue;

      nir_def *value = load_u32(&b, slot,
                                nir_iadd_imm(&b, prim_base, l->prim_off[s]),
                                l->prim_comps[s]);
      store_vs_output(&b, value,
                      s == VARYING_SLOT_PRIMITIVE_ID
                         ? TU_MESH_COMPUTE_PRIMITIVE_ID_SLOT
                         : s);
   }

   nir_shader_gather_info(b.shader, b.impl);
   nir_recompute_io_bases(b.shader, nir_var_shader_out);
   return b.shader;
}

/* Setup shader: one invocation. Reads the grid (the draw's or the task
 * dispatch's) and the draw count, and with a task shader turns the launch
 * counts into exclusive prefix sums. Writes the control block. Consts, in
 * dwords:
 *
 *    TU_MESH_COMPUTE_SETUP_CONTROL       control block
 *    TU_MESH_COMPUTE_SETUP_RECORDS       launch records
 *    TU_MESH_COMPUTE_SETUP_GRID          address of the grid
 *    TU_MESH_COMPUTE_SETUP_CHUNK         mesh workgroups per chunk
 *    TU_MESH_COMPUTE_SETUP_VERTS_PER_WG  vertices drawn per mesh workgroup
 *    TU_MESH_COMPUTE_SETUP_CAPACITY      launch record capacity
 *    TU_MESH_COMPUTE_SETUP_DRAW_INDEX    index of the draw
 *    TU_MESH_COMPUTE_SETUP_COUNT         address of the draw count, or 0
 *    TU_MESH_COMPUTE_SETUP_OVERFLOW      address of the overflow word
 */
nir_shader *
tu_mesh_compute_build_setup(const nir_shader_compiler_options *options,
                            bool has_task)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                  "tu_mesh_compute_setup");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *control = const_ptr(&b, TU_MESH_COMPUTE_SETUP_CONTROL);
   nir_def *records = const_ptr(&b, TU_MESH_COMPUTE_SETUP_RECORDS);
   nir_def *chunk = const_dword(&b, TU_MESH_COMPUTE_SETUP_CHUNK);
   nir_def *verts_per_wg = const_dword(&b, TU_MESH_COMPUTE_SETUP_VERTS_PER_WG);
   nir_def *count_ptr = const_ptr(&b, TU_MESH_COMPUTE_SETUP_COUNT);

   /* Draws at or past the draw count draw nothing. */
   nir_variable *active_var =
      nir_local_variable_create(b.impl, glsl_bool_type(), "active");
   nir_store_var(&b, active_var, nir_imm_true(&b), 1);
   nir_push_if(&b, nir_ine_imm(&b, count_ptr, 0));
   {
      nir_def *count = load_u32(&b, count_ptr, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, active_var,
                    nir_ult(&b, const_dword(&b, TU_MESH_COMPUTE_SETUP_DRAW_INDEX),
                            count), 1);
   }
   nir_pop_if(&b, NULL);
   nir_def *active = nir_load_var(&b, active_var);

   nir_def *grid = load_u32(&b, const_ptr(&b, TU_MESH_COMPUTE_SETUP_GRID),
                            nir_imm_int(&b, 0), 3);
   grid = nir_bcsel(&b, active, grid, nir_imm_zero(&b, 3, 32));

   nir_def *grid_count = nir_imul(&b, nir_channel(&b, grid, 0),
                                  nir_imul(&b, nir_channel(&b, grid, 1),
                                           nir_channel(&b, grid, 2)));
   nir_def *total;
   nir_def *num_tasks = nir_imm_int(&b, 0);
   nir_def *overflow = nir_imm_false(&b);

   if (has_task) {
      nir_def *capacity = const_dword(&b, TU_MESH_COMPUTE_SETUP_CAPACITY);
      num_tasks = nir_umin(&b, grid_count, capacity);
      overflow = nir_ult(&b, capacity, grid_count);

      nir_variable *sum = nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
      nir_variable *i = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, sum, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, i, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      {
         nir_def *t = nir_load_var(&b, i);
         nir_break_if(&b, nir_uge(&b, t, num_tasks));

         nir_def *offset = nir_iadd_imm(&b, nir_imul_imm(&b, t, 16), 12);
         nir_def *count = load_u32(&b, records, offset, 1);
         nir_def *s = nir_load_var(&b, sum);
         store_u32(&b, s, records, offset, 0x1);

         /* Saturates below 2^31; the overflow check catches it. */
         nir_store_var(&b, sum,
                       nir_umin(&b, nir_iadd(&b, s, count),
                                nir_imm_int(&b, 0x7fffffff)), 1);
         nir_store_var(&b, i, nir_iadd_imm(&b, t, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      total = nir_load_var(&b, sum);
   } else {
      total = grid_count;
   }

   nir_def *limit = nir_imul_imm(&b, chunk, TU_MESH_COMPUTE_MAX_CHUNKS);
   overflow = nir_ior(&b, overflow, nir_ult(&b, limit, total));
   nir_push_if(&b, overflow);
   {
      store_u32(&b, nir_imm_int(&b, 1),
                const_ptr(&b, TU_MESH_COMPUTE_SETUP_OVERFLOW),
                nir_imm_int(&b, 0), 0x1);
   }
   nir_pop_if(&b, NULL);
   total = nir_umin(&b, total, limit);

   store_u32(&b, nir_vec2(&b, total, num_tasks), control,
             nir_imm_int(&b, TU_MESH_COMPUTE_CB_TOTAL * 4), 0x3);
   store_u32(&b, grid, control, nir_imm_int(&b, TU_MESH_COMPUTE_CB_GRID * 4),
             0x7);

   for (unsigned k = 0; k < TU_MESH_COMPUTE_MAX_CHUNKS; k++) {
      nir_def *base = nir_imul_imm(&b, chunk, k);
      nir_def *left = nir_bcsel(&b, nir_ult(&b, base, total),
                                nir_isub(&b, total, base), nir_imm_int(&b, 0));
      nir_def *count = nir_umin(&b, left, chunk);

      store_u32(&b, nir_b2i32(&b, nir_ine_imm(&b, count, 0)), control,
                nir_imm_int(&b, (TU_MESH_COMPUTE_CB_CHUNK_FLAGS + k) * 4), 0x1);
      store_u32(&b, nir_vec4(&b, count, nir_imm_int(&b, 1), nir_imm_int(&b, 1),
                             nir_imm_int(&b, 0)),
                control,
                nir_imm_int(&b, (TU_MESH_COMPUTE_CB_DISPATCH + 4 * k) * 4), 0xf);
      store_u32(&b, nir_vec4(&b, nir_imul(&b, count, verts_per_wg),
                             nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0)),
                control,
                nir_imm_int(&b, (TU_MESH_COMPUTE_CB_DRAW + 4 * k) * 4), 0xf);
   }

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Fragment shaders of a compute mesh pipeline read per-primitive inputs
 * from flat varyings written on every corner by the generated vertex
 * shader, and PrimitiveId from TU_MESH_COMPUTE_PRIMITIVE_ID_SLOT instead of
 * the hardware primitive counter. Runs on lowered I/O.
 */
static bool
lower_fs_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   unsigned offset_src;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_primitive_input:
      offset_src = 0;
      break;
   case nir_intrinsic_load_interpolated_input:
      offset_src = 1;
      break;
   default:
      return false;
   }

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   bool primitive_id = sem.location == VARYING_SLOT_PRIMITIVE_ID;
   if (intr->intrinsic != nir_intrinsic_load_per_primitive_input &&
       !primitive_id)
      return false;

   if (primitive_id)
      sem.location = TU_MESH_COMPUTE_PRIMITIVE_ID_SLOT;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value =
      nir_load_input(b, intr->def.num_components, intr->def.bit_size,
                     intr->src[offset_src].ssa,
                     .base = nir_intrinsic_base(intr),
                     .component = nir_intrinsic_component(intr),
                     .dest_type = nir_intrinsic_dest_type(intr),
                     .io_semantics = sem);
   nir_def_replace(&intr->def, value);
   return true;
}

bool
tu_nir_lower_fs_for_compute_mesh(nir_shader *fs)
{
   nir_foreach_shader_in_variable (var, fs) {
      if (var->data.per_primitive) {
         var->data.per_primitive = false;
         var->data.interpolation = INTERP_MODE_FLAT;
      }
      if (var->data.location == VARYING_SLOT_PRIMITIVE_ID)
         var->data.location = TU_MESH_COMPUTE_PRIMITIVE_ID_SLOT;
   }

   bool progress = nir_shader_intrinsics_pass(fs, lower_fs_input,
                                              nir_metadata_control_flow,
                                              NULL);
   if (progress)
      nir_recompute_io_bases(fs, nir_var_shader_in);

   fs->info.per_primitive_inputs = 0;
   return progress;
}

/* Turns a lowered task or mesh shader into a compute shader. */
void
tu_mesh_compute_to_compute_stage(nir_shader *nir)
{
   nir_foreach_variable_with_modes_safe (var, nir,
                                         nir_var_shader_in |
                                         nir_var_shader_out |
                                         nir_var_mem_task_payload) {
      exec_node_remove(&var->node);
   }

   nir->info.stage = MESA_SHADER_COMPUTE;
   nir->info.outputs_written = 0;
   nir->info.outputs_read = 0;
   nir->info.per_primitive_outputs = 0;
   nir->info.per_view_outputs = 0;
   memset(&nir->info.mesh, 0, sizeof(nir->info.mesh));
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
}
