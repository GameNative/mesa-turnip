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

/* ir3 writes every component of a global store whatever its write mask, so
 * each contiguous run of written components becomes a store of its own.
 */
static void
store_global(nir_builder *b, nir_def *value, nir_def *base, nir_def *offset,
             unsigned write_mask, unsigned align_mul, unsigned align_offset)
{
   const unsigned comp_bytes = value->bit_size / 8;
   write_mask &= nir_component_mask(value->num_components);
   while (write_mask) {
      int first, count;
      u_bit_scan_consecutive_range(&write_mask, &first, &count);
      nir_store_global_offset(b, nir_channels(b, value,
                                              BITFIELD_RANGE(first, count)),
                              base, nir_iadd_imm(b, offset, first * comp_bytes),
                              .write_mask = nir_component_mask(count),
                              .access = ACCESS_COHERENT,
                              .align_mul = align_mul,
                              .align_offset = (align_offset + first * comp_bytes) %
                                              align_mul);
   }
}

static void
store_u32(nir_builder *b, nir_def *value, nir_def *base, nir_def *offset,
          unsigned write_mask)
{
   store_global(b, value, base, offset, write_mask, 4, 0);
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

unsigned
tu_mesh_compute_vs_outputs(const struct tu_mesh_compute_layout *l)
{
   BITSET_DECLARE(slots, VARYING_SLOT_MAX) = {};
   BITSET_SET(slots, VARYING_SLOT_POS);
   for (unsigned s = 0; s < VARYING_SLOT_MAX; s++) {
      if (l->vtx_off[s] != UNUSED_OFFSET && l->vtx_comps[s])
         BITSET_SET(slots, s);
      if (l->prim_off[s] != UNUSED_OFFSET && l->prim_comps[s] &&
          s != VARYING_SLOT_CULL_PRIMITIVE) {
         BITSET_SET(slots, s == VARYING_SLOT_PRIMITIVE_ID
                              ? TU_MESH_COMPUTE_PRIMITIVE_ID_SLOT : s);
      }
   }
   return BITSET_COUNT(slots);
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

/* Finds the last of the n records whose exclusive prefix sum (fourth
 * dword) is <= g. Records with a zero count share their prefix with the
 * next one, so the record found always has work.
 */
static nir_def *
find_record(nir_builder *b, nir_def *records, nir_def *n, nir_def *g)
{
   nir_variable *lo = nir_local_variable_create(b->impl, glsl_uint_type(), "lo");
   nir_variable *hi = nir_local_variable_create(b->impl, glsl_uint_type(), "hi");
   nir_store_var(b, lo, nir_imm_int(b, 0), 1);
   nir_store_var(b, hi, n, 1);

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

/* Workgroup values of a task or mesh workgroup, found from its flat index
 * in the call.
 */
struct launch_state {
   const nir_instr *hw_workgroup_id;
   nir_def *index;
   nir_def *workgroup_id;
   nir_def *num_workgroups;
   nir_def *draw_id;
   nir_def *payload_offset;
};

/* Task shader. */

struct task_state {
   struct launch_state launch;
   unsigned payload_stride;
};

/* The task pass is dispatched as { min(T, 65535), ceil(T / 65535), 1 }
 * workgroups for T task workgroups.
 */
static nir_def *
emit_task_prologue(nir_builder *b, struct task_state *s)
{
   struct launch_state *ls = &s->launch;

   nir_def *hw_id = nir_load_workgroup_id(b);
   ls->hw_workgroup_id = nir_def_instr(hw_id);
   nir_def *t = nir_iadd(b, nir_channel(b, hw_id, 0),
                         nir_imul_imm(b, nir_channel(b, hw_id, 1), 65535));

   nir_def *control = const_ptr(b, TU_MESH_COMPUTE_TASK_CONTROL);
   nir_def *draws = const_ptr(b, TU_MESH_COMPUTE_TASK_DRAWS);
   nir_def *num_draws =
      load_u32(b, control, nir_imm_int(b, TU_MESH_COMPUTE_CB_DRAW_COUNT * 4), 1);
   nir_def *num_tasks =
      load_u32(b, control, nir_imm_int(b, TU_MESH_COMPUTE_CB_TASK_COUNT * 4), 1);

   nir_def *d = find_record(b, draws, num_draws, t);
   nir_def *record = load_u32(b, draws, nir_imul_imm(b, d, 16), 4);

   ls->index = t;
   ls->num_workgroups = nir_trim_vector(b, record, 3);
   ls->workgroup_id = split_index(b, nir_isub(b, t, nir_channel(b, record, 3)),
                                  ls->num_workgroups);
   ls->draw_id = d;
   ls->payload_offset = nir_imul_imm(b, t, s->payload_stride);

   return nir_ult(b, t, num_tasks);
}

static nir_def *
lower_launch_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                       const struct launch_state *ls)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
      if (&intr->instr == ls->hw_workgroup_id)
         return NULL;
      return ls->workgroup_id;

   case nir_intrinsic_load_num_workgroups:
      return ls->num_workgroups;

   case nir_intrinsic_load_base_workgroup_id:
      return nir_imm_zero(b, 3, intr->def.bit_size);

   case nir_intrinsic_load_global_invocation_id: {
      nir_def *size = nir_load_workgroup_size(b);
      nir_def *id = nir_iadd(b, nir_imul(b, ls->workgroup_id, size),
                             nir_load_local_invocation_id(b));
      return nir_u2uN(b, id, intr->def.bit_size);
   }

   case nir_intrinsic_load_draw_id:
      return ls->draw_id;

   default:
      return NULL;
   }
}

static nir_def *
payload_offset(nir_builder *b, const struct launch_state *ls,
               nir_intrinsic_instr *intr, unsigned offset_src)
{
   return nir_iadd(b, ls->payload_offset,
                   nir_iadd_imm(b, intr->src[offset_src].ssa,
                                nir_intrinsic_base(intr)));
}

static nir_def *
load_payload(nir_builder *b, nir_def *base, const struct launch_state *ls,
             nir_intrinsic_instr *intr)
{
   return nir_load_global_offset(b, intr->def.num_components,
                                 intr->def.bit_size, base,
                                 payload_offset(b, ls, intr, 0),
                                 .access = ACCESS_COHERENT,
                                 .align_mul = nir_intrinsic_align_mul(intr),
                                 .align_offset = nir_intrinsic_align_offset(intr));
}

static bool
lower_task_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct task_state *s = (const struct task_state *) data;
   const struct launch_state *ls = &s->launch;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *value = lower_launch_intrinsic(b, intr, ls);
   if (value) {
      nir_def_replace(&intr->def, value);
      return true;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_barrier:
      return lower_barrier_modes(intr);

   case nir_intrinsic_store_task_payload: {
      store_global(b, intr->src[0].ssa,
                   const_ptr(b, TU_MESH_COMPUTE_TASK_PAYLOAD),
                   payload_offset(b, ls, intr, 1),
                   nir_intrinsic_write_mask(intr),
                   nir_intrinsic_align_mul(intr),
                   nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_load_task_payload:
      nir_def_replace(&intr->def,
                      load_payload(b, const_ptr(b, TU_MESH_COMPUTE_TASK_PAYLOAD),
                                   ls, intr));
      return true;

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
                nir_imul_imm(b, ls->index, 16), 0xf);
      nir_pop_if(b, NULL);

      nir_instr_remove(&intr->instr);
      return true;
   }

   default:
      return false;
   }
}

/* Runs after nir_lower_task_shader(), which leaves one launch at the end
 * of the shader and payload accesses with explicit offsets, and after
 * nir_lower_compute_system_values(). Run nir_lower_compute_system_values()
 * again afterwards.
 */
bool
tu_nir_lower_task_compute(nir_shader *task, unsigned payload_stride)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(task);

   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   struct task_state state = { .payload_stride = payload_stride };
   nir_def *active = emit_task_prologue(&b, &state);

   /* Workgroups past the task count of the call do nothing; the count is
    * the same for the whole workgroup.
    */
   nir_push_if(&b, active);
   {
      /* A workgroup that never reaches the launch launches nothing, and its
       * record must not keep a value from an earlier call.
       */
      nir_push_if(&b, is_first_invocation(&b));
      store_u32(&b, nir_imm_zero(&b, 4, 32),
                const_ptr(&b, TU_MESH_COMPUTE_TASK_RECORDS),
                nir_imul_imm(&b, state.launch.index, 16), 0xf);
      store_u32(&b, state.launch.draw_id,
                const_ptr(&b, TU_MESH_COMPUTE_TASK_DRAW_IDS),
                nir_imul_imm(&b, state.launch.index, 4), 0x1);
      nir_push_if(&b, nir_ieq_imm(&b, state.launch.index, 0));
      store_u32(&b, nir_imm_int(&b, 1),
                const_ptr(&b, TU_MESH_COMPUTE_TASK_CONTROL),
                nir_imm_int(&b, TU_MESH_COMPUTE_CB_TRACE_TASK * 4), 0x1);
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);

      b.cursor = nir_cf_reinsert(&body, b.cursor);
   }
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   nir_shader_intrinsics_pass(task, lower_task_intrinsic, nir_metadata_none,
                              &state);
   return true;
}

/* Mesh shader. */

struct mesh_state {
   struct launch_state launch;
   const struct tu_mesh_compute_layout *l;
   nir_def *slot_base;  /* arena address of this workgroup's slot */
};

static void
emit_mesh_prologue(nir_builder *b, struct mesh_state *s)
{
   const struct tu_mesh_compute_layout *l = s->l;
   struct launch_state *ls = &s->launch;

   nir_def *hw_id = nir_load_workgroup_id(b);
   ls->hw_workgroup_id = nir_def_instr(hw_id);
   nir_def *local = nir_channel(b, hw_id, 0);
   nir_def *control = const_ptr(b, TU_MESH_COMPUTE_MESH_CONTROL);
   nir_def *g = nir_iadd(b, load_u32(b, control,
                                     nir_imm_int(b, TU_MESH_COMPUTE_CB_BASE * 4), 1),
                         local);

   s->slot_base = nir_iadd(b, const_ptr(b, TU_MESH_COMPUTE_MESH_ARENA),
                           nir_u2u64(b, nir_imul_imm(b, local,
                                                     l->workgroup_size)));

   /* Launch records of the tasks, or the draw records without a task
    * shader.
    */
   nir_def *records = const_ptr(b, TU_MESH_COMPUTE_MESH_LAUNCHES);
   nir_def *n = load_u32(b, control,
                         nir_imm_int(b, (l->has_task ? TU_MESH_COMPUTE_CB_TASK_COUNT
                                                     : TU_MESH_COMPUTE_CB_DRAW_COUNT) * 4),
                         1);
   nir_def *r = find_record(b, records, n, g);
   nir_def *record = load_u32(b, records, nir_imul_imm(b, r, 16), 4);

   ls->index = r;
   ls->num_workgroups = nir_trim_vector(b, record, 3);
   ls->workgroup_id = split_index(b, nir_isub(b, g, nir_channel(b, record, 3)),
                                  ls->num_workgroups);
   if (l->has_task) {
      ls->draw_id = load_u32(b, const_ptr(b, TU_MESH_COMPUTE_MESH_DRAW_IDS),
                             nir_imul_imm(b, r, 4), 1);
      ls->payload_offset = nir_imul_imm(b, r, l->payload_stride);
   } else {
      ls->draw_id = r;
      ls->payload_offset = nir_imm_int(b, 0);
   }

   /* Nothing is drawn unless SetMeshOutputsEXT runs. */
   nir_push_if(b, is_first_invocation(b));
   store_u32(b, nir_imm_zero(b, 2, 32), s->slot_base,
             nir_imm_int(b, l->counts_offset), 0x3);
   nir_push_if(b, nir_ieq_imm(b, local, 0));
   store_u32(b, nir_iadd_imm(b, g, 1), control,
             nir_imm_int(b, TU_MESH_COMPUTE_CB_TRACE_MESH * 4), 0x1);
   nir_pop_if(b, NULL);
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

   nir_def *value = lower_launch_intrinsic(b, intr, &s->launch);
   if (value) {
      nir_def_replace(&intr->def, value);
      return true;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_load_task_payload:
      nir_def_replace(&intr->def,
                      load_payload(b, const_ptr(b, TU_MESH_COMPUTE_MESH_PAYLOAD),
                                   &s->launch, intr));
      return true;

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

   struct mesh_state state = {};
   state.l = layout;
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
   nir_def *flags = nir_load_const_ir3(&b, 1, 32, nir_imm_int(&b, 0),
                                       .base = TU_MESH_COMPUTE_VS_FLAGS);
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
         nir_def *degenerate =
            nir_iand(&b, nir_ine_imm(&b, nir_channel(&b, counts, 0), 0),
                     nir_test_mask(&b, flags,
                                   TU_MESH_COMPUTE_VS_DEGENERATE_CULLED));
         value = nir_bcsel(&b, nir_ior(&b, valid, degenerate), value,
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

/* Driver-built shaders of the call setup. */

/* One workgroup that fits in one subgroup at every wave size, so that
 * subgroup scans cover it whole.
 */
#define SETUP_LANES 32

static nir_def *
control_dword(nir_builder *b, nir_def *control, unsigned dword)
{
   return load_u32(b, control, nir_imm_int(b, dword * 4), 1);
}

static void
store_control(nir_builder *b, nir_def *control, unsigned dword, nir_def *value)
{
   store_u32(b, value, control, nir_imm_int(b, dword * 4),
             nir_component_mask(value->num_components));
}

/* Points the control block at the chunk of mesh workgroups starting at
 * base, out of total.
 */
static void
store_chunk(nir_builder *b, nir_def *control, nir_def *base, nir_def *total)
{
   nir_def *chunk = control_dword(b, control, TU_MESH_COMPUTE_CB_CHUNK);
   nir_def *verts_per_wg = control_dword(b, control, TU_MESH_COMPUTE_CB_VERTS_PER_WG);
   nir_def *count = nir_bcsel(b, nir_ult(b, base, total),
                              nir_umin(b, nir_isub(b, total, base), chunk),
                              nir_imm_int(b, 0));
   nir_def *one = nir_imm_int(b, 1);
   nir_def *zero = nir_imm_int(b, 0);

   store_control(b, control, TU_MESH_COMPUTE_CB_DISPATCH,
                 nir_vec4(b, count, one, one, zero));
   store_control(b, control, TU_MESH_COMPUTE_CB_DRAW,
                 nir_vec4(b, nir_imul(b, count, verts_per_wg), one, zero, zero));
   store_control(b, control, TU_MESH_COMPUTE_CB_BASE, base);
   store_control(b, control, TU_MESH_COMPUTE_CB_FLAG,
                 nir_b2i32(b, nir_ine_imm(b, count, 0)));
}

static void
set_overflow(nir_builder *b, nir_def *cond)
{
   nir_push_if(b, cond);
   store_u32(b, nir_imm_int(b, 1), const_ptr(b, TU_MESH_COMPUTE_SETUP_OVERFLOW),
             nir_imm_int(b, 0), 0x1);
   nir_pop_if(b, NULL);
}

/* Stores the mesh workgroup total, capped to what the chunks of a call
 * hold, and points the control block at the first chunk.
 */
static void
store_mesh_total(nir_builder *b, nir_def *control, nir_def *total)
{
   nir_def *limit = nir_imul_imm(b, control_dword(b, control, TU_MESH_COMPUTE_CB_CHUNK),
                                 TU_MESH_COMPUTE_MAX_CHUNKS);
   set_overflow(b, nir_ult(b, limit, total));
   total = nir_umin(b, total, limit);
   store_control(b, control, TU_MESH_COMPUTE_CB_MESH_TOTAL, total);
   store_chunk(b, control, nir_imm_int(b, 0), total);
}

static nir_def *
launch_count(nir_builder *b, nir_def *grid)
{
   nir_def *count = nir_imul(b, nir_u2u64(b, nir_channel(b, grid, 0)),
                             nir_imul(b, nir_u2u64(b, nir_channel(b, grid, 1)),
                                      nir_u2u64(b, nir_channel(b, grid, 2))));
   return nir_u2u32(b, nir_umin(b, count,
                                nir_imm_int64(b, TU_MESH_COMPUTE_MAX_LAUNCH)));
}

/* Turns the counts of n records into exclusive prefix sums, SETUP_LANES at
 * a time, and returns the total. The sums saturate below 2^31, past what
 * the chunks of a call hold. With draws, each record is first written from
 * the grid of draw i at grid + i * stride.
 */
static nir_def *
scan_records(nir_builder *b, nir_def *records, nir_def *n, bool draws)
{
   /* Scans run in subgroup invocation order. */
   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_variable *base_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "base");
   nir_variable *carry_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "carry");
   nir_store_var(b, base_var, nir_imm_int(b, 0), 1);
   nir_store_var(b, carry_var, nir_imm_int(b, 0), 1);

   nir_push_loop(b);
   {
      nir_def *base = nir_load_var(b, base_var);
      nir_break_if(b, nir_uge(b, base, n));

      nir_def *i = nir_iadd(b, base, lane);
      nir_def *in = nir_ult(b, i, n);
      nir_def *offset = nir_imul_imm(b, i, 16);

      /* Values of the lanes past n, defined before the if. */
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *zero_grid = nir_imm_zero(b, 3, 32);

      nir_push_if(b, in);
      nir_def *grid = NULL, *loaded;
      if (draws) {
         nir_def *stride = const_dword(b, TU_MESH_COMPUTE_SETUP_STRIDE);
         grid = load_u32(b, const_ptr(b, TU_MESH_COMPUTE_SETUP_GRID),
                         nir_imul(b, i, stride), 3);
         loaded = launch_count(b, grid);
      } else {
         loaded = load_u32(b, records, nir_iadd_imm(b, offset, 12), 1);
      }
      nir_pop_if(b, NULL);
      nir_def *count = nir_if_phi(b, loaded, zero);
      if (draws)
         grid = nir_if_phi(b, grid, zero_grid);

      nir_def *carry = nir_load_var(b, carry_var);
      nir_def *prefix =
         nir_umin(b, nir_iadd(b, carry,
                              nir_exclusive_scan(b, count, .reduction_op = nir_op_iadd)),
                  nir_imm_int(b, 0x7fffffff));

      nir_push_if(b, in);
      if (draws) {
         store_u32(b, nir_vec4(b, nir_channel(b, grid, 0), nir_channel(b, grid, 1),
                               nir_channel(b, grid, 2), prefix),
                   records, offset, 0xf);
      } else {
         store_u32(b, prefix, records, nir_iadd_imm(b, offset, 12), 0x1);
      }
      nir_pop_if(b, NULL);

      nir_store_var(b, carry_var,
                    nir_umin(b, nir_iadd(b, carry,
                                         nir_reduce(b, count, .reduction_op = nir_op_iadd)),
                             nir_imm_int(b, 0x7fffffff)), 1);
      nir_store_var(b, base_var, nir_iadd_imm(b, base, SETUP_LANES), 1);
   }
   nir_pop_loop(b, NULL);

   return nir_load_var(b, carry_var);
}

/* Consts, in dwords:
 *
 *    TU_MESH_COMPUTE_SETUP_CONTROL    control block
 *    TU_MESH_COMPUTE_SETUP_RECORDS    draw records, or launch records for
 *                                     the task setup
 *    TU_MESH_COMPUTE_SETUP_GRID       grid of the first draw
 *    TU_MESH_COMPUTE_SETUP_STRIDE     bytes between grids
 *    TU_MESH_COMPUTE_SETUP_MAX_DRAWS  draws of the call
 *    TU_MESH_COMPUTE_SETUP_COUNT      address of the draw count, or 0
 *    TU_MESH_COMPUTE_SETUP_CAPACITY   task workgroups the arena holds
 *    TU_MESH_COMPUTE_SETUP_OVERFLOW   address of the overflow word
 *
 * The advance shader only reads the control block.
 */
nir_shader *
tu_mesh_compute_build_setup(const nir_shader_compiler_options *options,
                            enum tu_mesh_compute_setup kind)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                  "tu_mesh_compute_setup");
   const unsigned lanes = kind == TU_MESH_COMPUTE_SETUP_ADVANCE ||
                          kind == TU_MESH_COMPUTE_SETUP_NOP ? 1 : SETUP_LANES;
   b.shader->info.workgroup_size[0] = lanes;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *control = const_ptr(&b, TU_MESH_COMPUTE_SETUP_CONTROL);
   nir_def *records = const_ptr(&b, TU_MESH_COMPUTE_SETUP_RECORDS);

   switch (kind) {
   case TU_MESH_COMPUTE_SETUP_DRAWS_MESH:
   case TU_MESH_COMPUTE_SETUP_DRAWS_TASK: {
      nir_def *max_draws = const_dword(&b, TU_MESH_COMPUTE_SETUP_MAX_DRAWS);
      nir_def *count_ptr = const_ptr(&b, TU_MESH_COMPUTE_SETUP_COUNT);

      nir_push_if(&b, nir_ine_imm(&b, count_ptr, 0));
      nir_def *count = load_u32(&b, count_ptr, nir_imm_int(&b, 0), 1);
      nir_pop_if(&b, NULL);
      count = nir_if_phi(&b, count, max_draws);
      nir_def *n = nir_umin(&b, count, max_draws);

      nir_def *total = scan_records(&b, records, n, true);

      nir_push_if(&b, is_first_invocation(&b));
      store_control(&b, control, TU_MESH_COMPUTE_CB_TRACE_DRAWS, nir_imm_int(&b, 1));
      set_overflow(&b, nir_ult(&b, max_draws, count));
      store_control(&b, control, TU_MESH_COMPUTE_CB_DRAW_COUNT, n);
      if (kind == TU_MESH_COMPUTE_SETUP_DRAWS_TASK) {
         nir_def *capacity = const_dword(&b, TU_MESH_COMPUTE_SETUP_CAPACITY);
         set_overflow(&b, nir_ult(&b, capacity, total));
         nir_def *tasks = nir_umin(&b, total, capacity);
         store_control(&b, control, TU_MESH_COMPUTE_CB_TASK_COUNT, tasks);
         store_control(&b, control, TU_MESH_COMPUTE_CB_TASK_DISPATCH,
                       nir_vec4(&b, nir_umin(&b, tasks, nir_imm_int(&b, 65535)),
                                nir_udiv_imm(&b, nir_iadd_imm(&b, tasks, 65534), 65535),
                                nir_imm_int(&b, 1), nir_imm_int(&b, 0)));
      } else {
         store_mesh_total(&b, control, total);
      }
      nir_pop_if(&b, NULL);
      break;
   }

   case TU_MESH_COMPUTE_SETUP_TASKS: {
      nir_def *n = control_dword(&b, control, TU_MESH_COMPUTE_CB_TASK_COUNT);
      nir_def *total = scan_records(&b, records, n, false);

      nir_push_if(&b, is_first_invocation(&b));
      store_control(&b, control, TU_MESH_COMPUTE_CB_TRACE_TASKS, nir_imm_int(&b, 1));
      store_mesh_total(&b, control, total);
      nir_pop_if(&b, NULL);
      break;
   }

   case TU_MESH_COMPUTE_SETUP_NOP:
      break;

   case TU_MESH_COMPUTE_SETUP_ADVANCE: {
      nir_def *base = nir_iadd(&b, control_dword(&b, control, TU_MESH_COMPUTE_CB_BASE),
                               control_dword(&b, control, TU_MESH_COMPUTE_CB_CHUNK));
      store_chunk(&b, control, base,
                  control_dword(&b, control, TU_MESH_COMPUTE_CB_MESH_TOTAL));
      store_control(&b, control, TU_MESH_COMPUTE_CB_TRACE_ADVANCE,
                    nir_iadd_imm(&b, control_dword(&b, control,
                                                   TU_MESH_COMPUTE_CB_TRACE_ADVANCE), 1));
      break;
   }

   default:
      UNREACHABLE("bad setup kind");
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
