/*
 * Copyright © 2026 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

/* Lowering of task and mesh shaders for the native A8XX mesh pipeline.
 *
 * The AQE launches task and mesh workgroups in chunks and passes the chunk
 * parameters and the buffer addresses in the const file:
 *
 * mesh: c0.x chunk index, c0.y workgroups per chunk, c0.zw task payload,
 *       c1.xy varyings, c1.zw per-primitive varyings, c2.xy index records,
 *       c2.zw primitive counts, c3.xy visibility, c3.z task id,
 *       c3.w..c4.y workgroup count, c8.x draw id, c8.y view index
 * task: c0.x chunk index, c0.y workgroups per chunk, c0.zw launch records,
 *       c1.xy task payload, c1.zw..c2.x workgroup count, c8.x draw id
 *
 * Mesh outputs are written to the AQE buffers and mirrored in shared memory
 * so that the shader can read them back.
 */

#include "tu_shader.h"

#include "ir3/ir3_nir.h"
#include "nir/nir_builder.h"

#define AQE_CHUNK_IDX           0
#define AQE_PER_CHUNK           1

#define AQE_MESH_PAYLOAD        2
#define AQE_MESH_VARYINGS       4
#define AQE_MESH_PRIM_VARYINGS  6
#define AQE_MESH_INDEX          8
#define AQE_MESH_PRIM_COUNT     10
#define AQE_MESH_VIS            12
#define AQE_MESH_TASK_ID        14
#define AQE_MESH_NUM_WG         15

#define AQE_TASK_LAUNCH         2
#define AQE_TASK_PAYLOAD        4
#define AQE_TASK_NUM_WG         6

#define AQE_DRAW_ID             32
#define AQE_VIEW_INDEX          33

static nir_def *
aqe_const(nir_builder *b, unsigned base)
{
   return nir_load_const_ir3(b, 1, 32, nir_imm_int(b, 0), .base = base);
}

static nir_def *
aqe_ptr(nir_builder *b, unsigned base)
{
   return nir_pack_64_2x32(b, nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0),
                                                 .base = base));
}

static nir_def *
aqe_workgroup_offset(nir_builder *b, unsigned stride)
{
   return nir_imul_imm(b, nir_channel(b, nir_load_workgroup_id(b), 0), stride);
}

static nir_def *
aqe_global_workgroup_index(nir_builder *b, nir_def *local_index)
{
   return nir_iadd(b, nir_imul(b, aqe_const(b, AQE_CHUNK_IDX),
                               aqe_const(b, AQE_PER_CHUNK)),
                   local_index);
}

static nir_def *
aqe_udiv(nir_builder *b, nir_def *n, nir_def *d)
{
   nir_def *q = nir_f2u32(b, nir_fmul(b, nir_u2f32(b, n),
                                      nir_frcp(b, nir_u2f32(b, d))));
   q = nir_bcsel(b, nir_ult(b, n, nir_imul(b, q, d)), nir_iadd_imm(b, q, -1), q);
   nir_def *q1 = nir_iadd_imm(b, q, 1);
   return nir_bcsel(b, nir_uge(b, n, nir_imul(b, q1, d)), q1, q);
}

/* Split a linear workgroup index into a 3D id using the workgroup counts at
 * num_wg_base.
 */
static nir_def *
aqe_workgroup_id(nir_builder *b, nir_def *local_index, unsigned num_wg_base)
{
   nir_def *g = aqe_global_workgroup_index(b, local_index);
   nir_def *nx = aqe_const(b, num_wg_base);
   nir_def *ny = aqe_const(b, num_wg_base + 1);
   nir_def *q1 = aqe_udiv(b, g, nx);
   nir_def *q2 = aqe_udiv(b, q1, ny);
   return nir_vec3(b, nir_isub(b, g, nir_imul(b, q1, nx)),
                   nir_isub(b, q1, nir_imul(b, q2, ny)), q2);
}

static nir_def *
aqe_num_workgroups(nir_builder *b, unsigned base)
{
   return nir_vec3(b, aqe_const(b, base), aqe_const(b, base + 1),
                   aqe_const(b, base + 2));
}

static nir_def *
local_invocation_index_is_zero(nir_builder *b)
{
   return nir_ieq_imm(b, nir_load_local_invocation_index(b), 0);
}

static unsigned
task_payload_stride(const nir_shader *nir)
{
   return align(MAX2(nir->info.task_payload_size, 1), 4);
}

static gl_access_qualifier
add_access(nir_intrinsic_instr *intr, gl_access_qualifier access)
{
   return (gl_access_qualifier)(nir_intrinsic_access(intr) | access);
}

static bool
lower_task_prepare_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                             void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_num_workgroups)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, aqe_num_workgroups(b, AQE_TASK_NUM_WG));
   return true;
}

bool
tu_nir_prepare_task_aqe(nir_shader *nir)
{
   const nir_lower_compute_system_values_options options = {
      .lower_workgroup_id_to_index = true,
   };
   bool progress = nir_lower_compute_system_values(nir, &options);
   progress |= nir_shader_intrinsics_pass(nir, lower_task_prepare_intrinsic,
                                          nir_metadata_control_flow, NULL);
   return progress;
}

bool
tu_nir_prepare_mesh_aqe(nir_shader *nir)
{
   const nir_lower_compute_system_values_options options = {
      .lower_workgroup_id_to_index = true,
   };
   return nir_lower_compute_system_values(nir, &options);
}

static bool
lower_task_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const unsigned payload_stride = *(const unsigned *)data;

   switch (intr->intrinsic) {
   case nir_intrinsic_barrier: {
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & (nir_var_shader_out | nir_var_mem_task_payload)))
         return false;
      modes = (nir_variable_mode)
         ((modes & ~(nir_var_shader_out | nir_var_mem_task_payload)) |
          nir_var_mem_global);
      nir_intrinsic_set_memory_modes(intr, modes);
      return true;
   }

   case nir_intrinsic_load_draw_id:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, aqe_const(b, AQE_DRAW_ID));
      return true;

   case nir_intrinsic_load_num_workgroups:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, aqe_num_workgroups(b, AQE_TASK_NUM_WG));
      return true;

   case nir_intrinsic_load_workgroup_index: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *wid = nir_channel(b, nir_load_workgroup_id(b), 0);
      nir_def_replace(&intr->def, aqe_global_workgroup_index(b, wid));
      return true;
   }

   case nir_intrinsic_load_workgroup_id: {
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *id = aqe_workgroup_id(b, nir_channel(b, &intr->def, 0),
                                     AQE_TASK_NUM_WG);
      nir_def_rewrite_uses_after(&intr->def, id);
      return true;
   }

   case nir_intrinsic_store_task_payload: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *offset =
         nir_iadd_imm(b, nir_iadd(b, aqe_workgroup_offset(b, payload_stride),
                                  intr->src[1].ssa),
                      nir_intrinsic_base(intr));
      nir_store_global_offset(b, intr->src[0].ssa, aqe_ptr(b, AQE_TASK_PAYLOAD),
                              offset,
                              .write_mask = nir_intrinsic_write_mask(intr),
                              .access = add_access(intr, ACCESS_VOLATILE),
                              .align_mul = nir_intrinsic_align_mul(intr),
                              .align_offset = nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_load_task_payload: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *offset =
         nir_iadd_imm(b, nir_iadd(b, aqe_workgroup_offset(b, payload_stride),
                                  intr->src[0].ssa),
                      nir_intrinsic_base(intr));
      nir_def *load =
         nir_load_global_offset(b, intr->def.num_components,
                                intr->def.bit_size,
                                aqe_ptr(b, AQE_TASK_PAYLOAD), offset,
                                .access = add_access(intr, ACCESS_VOLATILE),
                                .align_mul = nir_intrinsic_align_mul(intr),
                                .align_offset = nir_intrinsic_align_offset(intr));
      nir_def_replace(&intr->def, load);
      return true;
   }

   case nir_intrinsic_launch_mesh_workgroups: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *dims = intr->src[0].ssa;
      nir_push_if(b, local_invocation_index_is_zero(b));
      {
         nir_def *wid = nir_channel(b, nir_load_workgroup_id(b), 0);
         nir_def *offset = nir_imul_imm(b, wid, 24);
         nir_def *x = nir_channel(b, dims, 0);
         nir_def *y = nir_channel(b, dims, 1);
         nir_def *z = nir_channel(b, dims, 2);
         nir_def *total = nir_imul(b, nir_imul(b, x, y), z);
         nir_def *rec =
            nir_vec3(b, total,
                     nir_ior(b, nir_iand_imm(b, nir_iadd_imm(b, x, -1), 0xffff),
                             nir_ishl_imm(b, nir_iand_imm(b, nir_iadd_imm(b, y, -1),
                                                          0xffff), 16)),
                     nir_iadd_imm(b, z, -1));
         rec = nir_bcsel(b, nir_ieq_imm(b, total, 0), nir_imm_ivec3(b, 0, 0, 0),
                         rec);
         nir_store_global_offset(b, rec, aqe_ptr(b, AQE_TASK_LAUNCH), offset,
                                 .write_mask = 0x7, .access = ACCESS_VOLATILE,
                                 .align_mul = 4);
         nir_store_global_offset(b, aqe_workgroup_id(b, wid, AQE_TASK_NUM_WG),
                                 aqe_ptr(b, AQE_TASK_LAUNCH),
                                 nir_iadd_imm(b, offset, 12),
                                 .write_mask = 0x7, .access = ACCESS_VOLATILE,
                                 .align_mul = 4);
      }
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   }

   default:
      return false;
   }
}

bool
tu_nir_lower_task_aqe(nir_shader *nir)
{
   unsigned payload_stride = task_payload_stride(nir);
   return nir_shader_intrinsics_pass(nir, lower_task_intrinsic,
                                     nir_metadata_none, &payload_stride);
}

/* Mesh lowering */

static uint8_t
comp_mask(unsigned comps)
{
   return comps >= 32 ? 0xff : (uint8_t)((1u << comps) - 1);
}

static bool
is_per_primitive(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_load_per_primitive_output ||
          intr->intrinsic == nir_intrinsic_store_per_primitive_output;
}

static bool
is_mesh_output(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_load_per_vertex_output ||
          intr->intrinsic == nir_intrinsic_store_per_vertex_output ||
          is_per_primitive(intr);
}

static bool
is_store(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_per_vertex_output ||
          intr->intrinsic == nir_intrinsic_store_per_primitive_output;
}

struct mesh_scan {
   bool vtx_used[64];
   bool prim_used[64];
   uint8_t vtx_comps[64];
   uint8_t prim_comps[64];
   uint16_t key[64];
   bool writes_layer, writes_viewport, writes_cull, writes_primid;
};

static void
scan_mesh_outputs(nir_shader *nir, struct mesh_scan *scan)
{
   uint64_t interp_varyings = nir->info.perspective_varyings |
                              nir->info.linear_varyings;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!is_mesh_output(intr))
               continue;

            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            unsigned loc = sem.location;
            unsigned n = sem.num_slots;

            if (loc == VARYING_SLOT_PRIMITIVE_INDICES)
               continue;

            bool prim = is_per_primitive(intr);
            if (prim) {
               if (loc == VARYING_SLOT_LAYER) {
                  scan->writes_layer = true;
                  continue;
               }
               if (loc == VARYING_SLOT_VIEWPORT) {
                  scan->writes_viewport = true;
                  continue;
               }
               if (loc == VARYING_SLOT_CULL_PRIMITIVE) {
                  scan->writes_cull = true;
                  continue;
               }
               if (loc == VARYING_SLOT_PRIMITIVE_ID)
                  scan->writes_primid = true;
               for (unsigned s = loc; s < MIN2(loc + n, 64); s++)
                  scan->prim_used[s] = true;
            } else {
               if (is_store(intr) && loc >= VARYING_SLOT_CLIP_DIST0 &&
                   loc <= VARYING_SLOT_CULL_DIST1)
                  n = (n + 3) >> 2;
               for (unsigned s = loc; s < MIN2(loc + n, 64); s++)
                  scan->vtx_used[s] = true;
            }

            if (!is_store(intr))
               continue;

            uint8_t *comps = prim ? scan->prim_comps : scan->vtx_comps;
            unsigned w = util_last_bit(nir_intrinsic_write_mask(intr) <<
                                       nir_intrinsic_component(intr));
            comps[loc] = MAX2(comps[loc], w);
            for (unsigned s = loc + 1; s < MIN2(loc + n, 64); s++)
               comps[s] = 4;

            if (!prim) {
               nir_alu_type type = nir_intrinsic_src_type(intr);
               for (unsigned s = loc; s < MIN2(loc + n, 64); s++) {
                  scan->key[s] = (type & 0xff) |
                                 (((interp_varyings >> s) & 1) << 8);
               }
            }
         }
      }
   }
}

static void
assign_vec4(struct tu_mesh_layout *l, unsigned slot, unsigned *regs,
            unsigned *size)
{
   l->vtx_off[slot] = *size;
   l->vtx_reg[slot] = (*regs)++;
   l->vtx_comp[slot] = 0;
   *size += 16;
}

static void
compute_mesh_layout(nir_shader *nir, struct tu_mesh_layout *l, bool no_fs,
                    uint32_t fs_per_vertex_var_mask)
{
   struct mesh_scan scan = {};
   scan_mesh_outputs(nir, &scan);

   memset(l, 0, sizeof(*l));
   memset(l->vtx_reg, TU_MESH_LAYOUT_NONE_8, sizeof(l->vtx_reg));
   memset(l->vtx_comp, TU_MESH_LAYOUT_NONE_8, sizeof(l->vtx_comp));
   memset(l->vtx_off, 0xff, sizeof(l->vtx_off));
   memset(l->prim_off, 0xff, sizeof(l->prim_off));

   const shader_info *info = &nir->info;
   bool has_view_mask = info->view_mask != 0;

   l->layer_reg = TU_MESH_LAYOUT_NONE_8;
   l->viewport_reg = TU_MESH_LAYOUT_NONE_8;
   l->writes_layer = scan.writes_layer;
   l->writes_viewport = scan.writes_viewport;
   l->writes_cull_primitive = scan.writes_cull;
   l->writes_shading_rate =
      !!(info->per_primitive_outputs & VARYING_BIT_PRIMITIVE_SHADING_RATE);
   l->writes_primitive_id = scan.writes_primid;
   l->layer_from_view = has_view_mask && !scan.writes_layer;
   l->reads_draw_id =
      BITSET_TEST(info->system_values_read, SYSTEM_VALUE_DRAW_ID);
   l->reads_num_workgroups =
      BITSET_TEST(info->system_values_read, SYSTEM_VALUE_NUM_WORKGROUPS);

   unsigned clip = info->clip_distance_array_size;
   unsigned cull = info->cull_distance_array_size;
   l->clip_mask = (1u << clip) - 1;
   l->cull_mask = ((1u << cull) - 1) << clip;
   if (!l->clip_mask && !l->cull_mask) {
      l->clip_mask = comp_mask(scan.vtx_comps[VARYING_SLOT_CLIP_DIST0]) |
                     (comp_mask(scan.vtx_comps[VARYING_SLOT_CLIP_DIST1]) << 4);
   }

   unsigned shared_base = align(info->shared_size, 64);
   l->idx_base = shared_base;
   l->idx_shared_base = shared_base;
   l->max_vertices = info->mesh.max_vertices_out;
   l->max_primitives = info->mesh.max_primitives_out;

   switch (info->mesh.primitive_type) {
   case MESA_PRIM_POINTS:
      l->idx_stride = 8;
      l->verts_per_prim = 1;
      break;
   case MESA_PRIM_LINES:
      l->idx_stride = 6;
      l->verts_per_prim = 2;
      break;
   default:
      l->idx_stride = 8;
      l->verts_per_prim = 3;
      break;
   }

   l->vtx_base = align(shared_base + l->idx_stride * l->max_primitives, 64);

   /* Per-primitive attributes: full vec4 generic varyings first. */
   unsigned prim_size = 0;
   for (unsigned slot = VARYING_SLOT_VAR0; slot < 64; slot++) {
      if (scan.prim_used[slot] && scan.prim_comps[slot] == 4) {
         l->prim_off[slot] = prim_size;
         prim_size += 16;
         l->num_prim_attrs++;
      }
   }
   for (unsigned slot = 0; slot < 64; slot++) {
      if (scan.prim_used[slot] &&
          l->prim_off[slot] == TU_MESH_LAYOUT_NONE_16) {
         l->prim_off[slot] = prim_size;
         l->num_prim_attrs++;
         prim_size += scan.prim_comps[slot] ? 4 * scan.prim_comps[slot] : 16;
      }
   }

   /* Per-vertex attributes. */
   unsigned regs = 0;
   unsigned vtx_size = 0;

   if (fs_per_vertex_var_mask) {
      for (unsigned pass = 0; pass < 2; pass++) {
         for (unsigned i = 0; i < 32; i++) {
            unsigned slot = VARYING_SLOT_VAR0 + i;
            bool in_mask = fs_per_vertex_var_mask & BITFIELD_BIT(i);
            if (!scan.vtx_used[slot] || in_mask != (pass == 0))
               continue;
            assign_vec4(l, slot, &regs, &vtx_size);
         }
      }
   } else {
      uint16_t reg_key[32];
      uint8_t reg_used[32] = {};
      memset(reg_key, 0xff, sizeof(reg_key));

      for (unsigned comps = 3; comps >= 1; comps--) {
         for (unsigned i = 0; i < 32; i++) {
            unsigned slot = VARYING_SLOT_VAR0 + i;
            if (!scan.vtx_used[slot] || scan.vtx_comps[slot] != comps)
               continue;

            unsigned r;
            for (r = 0; r < regs; r++) {
               if (reg_key[r] == scan.key[slot] && reg_used[r] <= 4 - comps)
                  break;
            }
            if (r == regs) {
               r = regs++;
               reg_key[r] = scan.key[slot];
            }

            l->vtx_reg[slot] = r;
            l->vtx_comp[slot] = reg_used[r];
            l->vtx_off[slot] = 16 * r + 4 * reg_used[r];
            reg_used[r] += comps;
         }
      }

      vtx_size = 16 * regs;
      for (unsigned i = 0; i < 32; i++) {
         unsigned slot = VARYING_SLOT_VAR0 + i;
         if (scan.vtx_used[slot] &&
             (scan.vtx_comps[slot] == 0 || scan.vtx_comps[slot] == 4))
            assign_vec4(l, slot, &regs, &vtx_size);
      }
   }

   for (unsigned slot = 1; slot < VARYING_SLOT_VAR0; slot++) {
      if (slot == VARYING_SLOT_PSIZ || !scan.vtx_used[slot])
         continue;
      assign_vec4(l, slot, &regs, &vtx_size);
   }

   l->num_vtx_regs_no_pos_psiz = regs;

   if (no_fs && scan.writes_primid) {
      unsigned extra = (l->num_prim_attrs + 1) & ~1;
      regs += extra;
      vtx_size += 16 * extra;
      l->primid_extra_regs = extra;
      prim_size = align(prim_size, 16);
   }

   if (scan.vtx_used[VARYING_SLOT_POS]) {
      l->vtx_reg[VARYING_SLOT_POS] = regs++;
      l->vtx_off[VARYING_SLOT_POS] = vtx_size;
      l->vtx_comp[VARYING_SLOT_POS] = 0;
      vtx_size += 16;
   }

   if (scan.vtx_used[VARYING_SLOT_PSIZ]) {
      l->vtx_reg[VARYING_SLOT_PSIZ] = regs++;
      l->vtx_off[VARYING_SLOT_PSIZ] = vtx_size;
      l->vtx_comp[VARYING_SLOT_PSIZ] = 0;
      vtx_size += 4;
   }

   if (scan.writes_layer || has_view_mask)
      l->layer_reg = regs;
   if (scan.writes_viewport)
      l->viewport_reg = regs;
   l->num_vtx_regs = regs;

   memcpy(l->vtx_comps, scan.vtx_comps, sizeof(l->vtx_comps));
   memcpy(l->prim_comps, scan.prim_comps, sizeof(l->prim_comps));

   unsigned mp = l->max_primitives;
   l->vtx_stride = vtx_size;
   l->prim_base = align(l->vtx_base + vtx_size * l->max_vertices, 64);
   l->prim_stride = prim_size;
   l->layer_base = align(l->prim_base + prim_size * mp, 4);
   l->viewport_base =
      l->layer_base + ((scan.writes_layer || has_view_mask) ? 4 * mp : 0);
   l->cull_base = l->viewport_base + (scan.writes_viewport ? 4 * mp : 0);
   l->shading_rate_base = l->cull_base + (scan.writes_cull ? 4 * mp : 0);
   l->counts_base = align(l->shading_rate_base +
                          (l->writes_shading_rate ? 4 * mp : 0), 8);
   l->shared_size = align(l->counts_base + 8, 64);

   nir->info.shared_size = MAX2(nir->info.shared_size, l->shared_size);
}

struct mesh_lower_state {
   struct tu_mesh_layout *layout;
   unsigned payload_stride;
   bool has_view_mask;
};

static nir_def *
prim_record_offset(nir_builder *b, const struct tu_mesh_layout *l,
                   nir_def *prim)
{
   return nir_iadd(b, aqe_workgroup_offset(b, l->idx_stride * l->max_primitives),
                   nir_imul_imm(b, prim, l->idx_stride));
}

static nir_def *
prim_metadata_offset(nir_builder *b, const struct tu_mesh_layout *l,
                     nir_def *prim)
{
   unsigned off = l->verts_per_prim == 1 ? 6 : 2 * l->verts_per_prim;
   return nir_iadd_imm(b, prim_record_offset(b, l, prim), off);
}

static void
emit_metadata_init(nir_builder *b, const struct tu_mesh_layout *l,
                   nir_def *count)
{
   nir_variable *i_var =
      nir_local_variable_create(b->impl, glsl_uint_type(),
                                "aqe_metadata_primitive");
   nir_store_var(b, i_var, nir_imm_int(b, 0), 0x1);

   nir_push_loop(b);
   {
      nir_def *i = nir_load_var(b, i_var);
      nir_break_if(b, nir_uge(b, i, count));
      nir_store_global_offset(b, nir_imm_intN_t(b, 0, 16),
                              aqe_ptr(b, AQE_MESH_INDEX),
                              prim_metadata_offset(b, l, i),
                              .write_mask = 0x1, .access = ACCESS_VOLATILE,
                              .align_mul = 2);
      nir_store_var(b, i_var, nir_iadd_imm(b, i, 1), 0x1);
   }
   nir_pop_loop(b, NULL);
}

static void
emit_counts(nir_builder *b, const struct tu_mesh_layout *l,
            nir_def *vertex_count, nir_def *primitive_count)
{
   emit_metadata_init(b, l, primitive_count);

   nir_def *offset = aqe_workgroup_offset(b, 4);
   nir_store_global_offset(b, primitive_count, aqe_ptr(b, AQE_MESH_PRIM_COUNT),
                           offset, .write_mask = 0x1, .align_mul = 4);
   nir_store_global_offset(b, vertex_count, aqe_ptr(b, AQE_MESH_PRIM_COUNT),
                           nir_iadd(b, offset,
                                    nir_imul_imm(b, aqe_const(b, AQE_PER_CHUNK), 4)),
                           .write_mask = 0x1, .align_mul = 4);
}

static unsigned
workgroup_size(const nir_shader *nir)
{
   return nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
          nir->info.workgroup_size[2];
}

static nir_def *
load_metadata(nir_builder *b, const struct tu_mesh_layout *l, nir_def *prim)
{
   return nir_load_global_offset(b, 1, 16, aqe_ptr(b, AQE_MESH_INDEX),
                                 prim_metadata_offset(b, l, prim),
                                 .access = ACCESS_VOLATILE, .align_mul = 2);
}

static void
store_metadata(nir_builder *b, const struct tu_mesh_layout *l, nir_def *prim,
               nir_def *value)
{
   nir_store_global_offset(b, value, aqe_ptr(b, AQE_MESH_INDEX),
                           prim_metadata_offset(b, l, prim),
                           .write_mask = 0x1, .access = ACCESS_VOLATILE,
                           .align_mul = 2);
}

static void
lower_primitive_indices(nir_builder *b, const struct mesh_lower_state *state,
                        nir_intrinsic_instr *intr, nir_def *prim)
{
   const struct tu_mesh_layout *l = state->layout;

   if (!is_store(intr)) {
      nir_def *offset = nir_iadd_imm(b, nir_imul_imm(b, prim, l->idx_stride),
                                     l->idx_shared_base);
      nir_def *rec = nir_load_shared(b, l->verts_per_prim == 2 ? 3 : 4, 16,
                                     offset, .align_mul = 2);
      nir_def *indices =
         nir_u2uN(b, nir_trim_vector(b, rec, intr->def.num_components),
                  intr->def.bit_size);
      nir_def_replace(&intr->def, indices);
      return;
   }

   nir_def *v = intr->src[0].ssa;
   nir_def *i0 = nir_u2u16(b, nir_channel(b, v, 0));
   nir_def *zero = nir_imm_intN_t(b, 0, 16);
   nir_def *i1 = l->verts_per_prim >= 2 ? nir_u2u16(b, nir_channel(b, v, 1)) : zero;
   nir_def *i2 = l->verts_per_prim == 3 ? nir_u2u16(b, nir_channel(b, v, 2)) : zero;

   nir_def *meta = load_metadata(b, l, prim);
   if (state->has_view_mask) {
      meta = nir_ior(b, meta,
                     nir_u2u16(b, nir_ishl_imm(b, aqe_const(b, AQE_VIEW_INDEX), 8)));
   }

   nir_def *rec;
   switch (l->verts_per_prim) {
   case 1:
      rec = nir_vec4(b, i0, i0, i0, meta);
      break;
   case 2:
      rec = nir_vec3(b, i0, i1, meta);
      break;
   default:
      rec = nir_vec4(b, i0, i1, i2, meta);
      break;
   }

   bool volatile_rec = l->writes_layer || l->layer_from_view ||
                       l->writes_viewport || l->writes_shading_rate;
   nir_store_global_offset(b, rec, aqe_ptr(b, AQE_MESH_INDEX),
                           prim_record_offset(b, l, prim),
                           .write_mask = BITFIELD_MASK(rec->num_components),
                           .access = volatile_rec ? ACCESS_VOLATILE : (gl_access_qualifier)0,
                           .align_mul = 2);
   nir_store_shared(b, rec,
                    nir_iadd_imm(b, nir_imul_imm(b, prim, l->idx_stride),
                                 l->idx_shared_base),
                    .write_mask = BITFIELD_MASK(rec->num_components),
                    .align_mul = 2);
   nir_instr_remove(&intr->instr);
}

static void
lower_prim_builtin(nir_builder *b, const struct tu_mesh_layout *l,
                   nir_intrinsic_instr *intr, nir_def *prim, unsigned loc)
{
   unsigned base;
   switch (loc) {
   case VARYING_SLOT_LAYER:
      base = l->layer_base;
      break;
   case VARYING_SLOT_VIEWPORT:
      base = l->viewport_base;
      break;
   default:
      base = l->shading_rate_base;
      break;
   }

   nir_def *addr = nir_iadd_imm(b, nir_imul_imm(b, prim, 4), base);

   if (!is_store(intr)) {
      nir_def_replace(&intr->def,
                      nir_load_shared(b, intr->def.num_components,
                                      intr->def.bit_size, addr, .align_mul = 4));
      return;
   }

   nir_def *v = intr->src[0].ssa;
   nir_store_shared(b, v, addr, .write_mask = nir_intrinsic_write_mask(intr),
                    .align_mul = 4);

   nir_def *x = nir_channel(b, v, 0);
   nir_def *meta = load_metadata(b, l, prim);
   switch (loc) {
   case VARYING_SLOT_LAYER:
      meta = nir_ior(b, meta, nir_u2u16(b, nir_ishl_imm(b, x, 8)));
      break;
   case VARYING_SLOT_VIEWPORT:
      meta = nir_ior(b, meta, nir_u2u16(b, x));
      break;
   default:
      meta = nir_ior(b, nir_iand_imm(b, meta, 0xff0f),
                     nir_u2u16(b, nir_ishl_imm(b, nir_iand_imm(b, x, 0xf), 4)));
      break;
   }
   store_metadata(b, l, prim, meta);
   nir_instr_remove(&intr->instr);
}

static void
lower_cull_primitive(nir_builder *b, const struct tu_mesh_layout *l,
                     nir_intrinsic_instr *intr, nir_def *prim)
{
   nir_def *addr = nir_iadd_imm(b, nir_imul_imm(b, prim, 4), l->cull_base);

   if (!is_store(intr)) {
      nir_def *load = nir_load_shared(b, 1, 32, addr, .align_mul = 4);
      if (intr->def.bit_size == 1)
         load = nir_ine_imm(b, load, 0);
      nir_def_replace(&intr->def, load);
      return;
   }

   nir_def *v = nir_channel(b, intr->src[0].ssa, 0);
   if (v->bit_size == 1)
      v = nir_b2i32(b, v);

   nir_store_shared(b, v, addr, .write_mask = 0x1, .access = ACCESS_VOLATILE,
                    .align_mul = 4);

   nir_push_if(b, nir_ine_imm(b, v, 0));
   {
      nir_def *offset =
         nir_iadd(b, aqe_workgroup_offset(b, 32),
                  nir_imul_imm(b, nir_ushr_imm(b, prim, 5), 4));
      nir_def *ptr = nir_iadd(b, aqe_ptr(b, AQE_MESH_VIS), nir_u2u64(b, offset));
      nir_def *mask = nir_inot(b, nir_ishl(b, nir_imm_int(b, 1),
                                           nir_iand_imm(b, prim, 31)));
      nir_global_atomic(b, 32, ptr, mask, .atomic_op = nir_atomic_op_iand);
   }
   nir_pop_if(b, NULL);
   nir_instr_remove(&intr->instr);
}

static void
lower_generic_output(nir_builder *b, const struct tu_mesh_layout *l,
                     nir_intrinsic_instr *intr, nir_def *index, unsigned loc)
{
   bool prim = is_per_primitive(intr);
   unsigned slot_off = prim ? l->prim_off[loc] : l->vtx_off[loc];
   unsigned stride = prim ? l->prim_stride : l->vtx_stride;
   unsigned shared_base = prim ? l->prim_base : l->vtx_base;
   unsigned count = prim ? l->max_primitives : l->max_vertices;
   unsigned comp_off = slot_off + 4 * nir_intrinsic_component(intr);

   nir_def *slot_offset =
      nir_imul_imm(b, nir_get_io_offset_src(intr)->ssa, 16);
   nir_def *elem = nir_iadd(b, nir_imul_imm(b, index, stride), slot_offset);

   nir_def *shared_addr = nir_iadd_imm(b, elem, shared_base + comp_off);

   if (!is_store(intr)) {
      nir_def_replace(&intr->def,
                      nir_load_shared(b, intr->def.num_components,
                                      intr->def.bit_size, shared_addr,
                                      .align_mul = 4));
      return;
   }

   nir_def *v = intr->src[0].ssa;
   unsigned wrmask = nir_intrinsic_write_mask(intr);
   nir_store_shared(b, v, shared_addr, .write_mask = wrmask, .align_mul = 4);

   nir_def *global_off =
      nir_iadd_imm(b, nir_iadd(b, elem, aqe_workgroup_offset(b, stride * count)),
                   comp_off);
   nir_store_global_offset(b, v,
                           aqe_ptr(b, prim ? AQE_MESH_PRIM_VARYINGS : AQE_MESH_VARYINGS),
                           global_off, .write_mask = wrmask, .align_mul = 4);
   nir_instr_remove(&intr->instr);
}

static bool
lower_mesh_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct mesh_lower_state *state = (struct mesh_lower_state *)data;
   struct tu_mesh_layout *l = state->layout;

   switch (intr->intrinsic) {
   case nir_intrinsic_barrier: {
      nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      if (!(modes & nir_var_shader_out))
         return false;
      modes = (nir_variable_mode)((modes & ~nir_var_shader_out) |
                                  nir_var_mem_shared);
      nir_intrinsic_set_memory_modes(intr, modes);
      return true;
   }

   case nir_intrinsic_load_draw_id:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, aqe_const(b, AQE_DRAW_ID));
      return true;

   case nir_intrinsic_load_num_workgroups:
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, aqe_num_workgroups(b, AQE_MESH_NUM_WG));
      return true;

   case nir_intrinsic_load_workgroup_index: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *wid = nir_channel(b, nir_load_workgroup_id(b), 0);
      nir_def_replace(&intr->def, aqe_global_workgroup_index(b, wid));
      return true;
   }

   case nir_intrinsic_load_workgroup_id: {
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *id = aqe_workgroup_id(b, nir_channel(b, &intr->def, 0),
                                     AQE_MESH_NUM_WG);
      nir_def_rewrite_uses_after(&intr->def, id);
      return true;
   }

   case nir_intrinsic_load_task_payload: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *offset =
         nir_iadd_imm(b, nir_iadd(b, nir_imul_imm(b, aqe_const(b, AQE_MESH_TASK_ID),
                                                  state->payload_stride),
                                  intr->src[0].ssa),
                      nir_intrinsic_base(intr));
      nir_def *load =
         nir_load_global_offset(b, intr->def.num_components,
                                intr->def.bit_size,
                                aqe_ptr(b, AQE_MESH_PAYLOAD), offset,
                                .access = add_access(intr, ACCESS_VOLATILE),
                                .align_mul = nir_intrinsic_align_mul(intr),
                                .align_offset = nir_intrinsic_align_offset(intr));
      nir_def_replace(&intr->def, load);
      return true;
   }

   case nir_intrinsic_set_vertex_and_primitive_count: {
      nir_def *vc = intr->src[0].ssa;
      nir_def *pc = intr->src[1].ssa;
      if (nir_src_is_const(intr->src[0]) && nir_src_is_const(intr->src[1])) {
         l->vertex_count = nir_src_as_uint(intr->src[0]);
         l->primitive_count = nir_src_as_uint(intr->src[1]);
         nir_instr_remove(&intr->instr);
         return true;
      }

      l->dynamic_counts = true;
      b->cursor = nir_before_instr(&intr->instr);
      nir_if *nif = NULL;
      if (workgroup_size(b->shader) >= 2)
         nif = nir_push_if(b, local_invocation_index_is_zero(b));
      emit_counts(b, l, vc, pc);
      if (nif)
         nir_pop_if(b, nif);
      l->counts_emitted = true;
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_load_per_vertex_output:
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_load_per_primitive_output:
   case nir_intrinsic_store_per_primitive_output: {
      b->cursor = nir_before_instr(&intr->instr);
      unsigned loc = nir_intrinsic_io_semantics(intr).location;
      nir_def *index = nir_get_io_arrayed_index_src(intr)->ssa;

      if (loc == VARYING_SLOT_PRIMITIVE_INDICES) {
         lower_primitive_indices(b, state, intr, index);
      } else if (is_per_primitive(intr) &&
                 (loc == VARYING_SLOT_LAYER || loc == VARYING_SLOT_VIEWPORT ||
                  loc == VARYING_SLOT_PRIMITIVE_SHADING_RATE)) {
         lower_prim_builtin(b, l, intr, index, loc);
      } else if (is_per_primitive(intr) && loc == VARYING_SLOT_CULL_PRIMITIVE) {
         lower_cull_primitive(b, l, intr, index);
      } else {
         lower_generic_output(b, l, intr, index, loc);
      }
      return true;
   }

   default:
      return false;
   }
}

static bool
lower_view_index(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_view_index)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, aqe_const(b, AQE_VIEW_INDEX));
   return true;
}

bool
tu_nir_lower_mesh_aqe(nir_shader *nir, struct tu_mesh_layout *layout,
                      bool no_fs, uint32_t fs_per_vertex_var_mask)
{
   compute_mesh_layout(nir, layout, no_fs, fs_per_vertex_var_mask);

   if (nir->info.view_mask) {
      nir_shader_intrinsics_pass(nir, lower_view_index,
                                 nir_metadata_control_flow, NULL);
   }

   struct mesh_lower_state state = {
      .layout = layout,
      .payload_stride = task_payload_stride(nir),
      .has_view_mask = nir->info.view_mask != 0,
   };
   nir_shader_intrinsics_pass(nir, lower_mesh_intrinsic, nir_metadata_none,
                              &state);

   if (!layout->counts_emitted) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_builder b = nir_builder_at(nir_before_impl(impl));

      nir_if *nif = NULL;
      if (workgroup_size(nir) >= 2)
         nif = nir_push_if(&b, local_invocation_index_is_zero(&b));

      if (layout->writes_cull_primitive) {
         nir_def *ones = nir_imm_ivec4(&b, ~0, ~0, ~0, ~0);
         nir_def *offset = aqe_workgroup_offset(&b, 32);
         nir_store_global_offset(&b, ones, aqe_ptr(&b, AQE_MESH_VIS), offset,
                                 .write_mask = 0xf, .access = ACCESS_VOLATILE,
                                 .align_mul = 4);
         nir_store_global_offset(&b, ones, aqe_ptr(&b, AQE_MESH_VIS),
                                 nir_iadd_imm(&b, offset, 16),
                                 .write_mask = 0xf, .access = ACCESS_VOLATILE,
                                 .align_mul = 4);
      }

      emit_counts(&b, layout, nir_imm_int(&b, layout->vertex_count),
                  nir_imm_int(&b, layout->primitive_count));

      if (nif)
         nir_pop_if(&b, nif);

      nir_progress(true, impl, nir_metadata_none);
   }

   return true;
}

/* Gather what the fragment shader needs from the mesh shader's output layout:
 * gl_Layer and gl_ViewportIndex reads make the mesh shader treat them as
 * per-primitive outputs, and generic varyings read per-vertex get their own
 * vec4 in the layout.
 */
void
tu_nir_mesh_aqe_link_fs(nir_shader *mesh, const nir_shader *fs,
                        uint32_t *fs_per_vertex_var_mask)
{
   uint64_t per_prim = 0;
   uint32_t per_vertex_vars = 0;

   nir_foreach_function_impl(impl, fs) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_has_io_semantics(intr))
               continue;

            unsigned loc = nir_intrinsic_io_semantics(intr).location;
            if (loc == VARYING_SLOT_LAYER || loc == VARYING_SLOT_VIEWPORT)
               per_prim |= BITFIELD64_BIT(loc);

            if ((intr->intrinsic == nir_intrinsic_load_per_vertex_input ||
                 intr->intrinsic == nir_intrinsic_load_input_vertex) &&
                (loc & 0x60) == 0x20)
               per_vertex_vars |= BITFIELD_BIT(loc & 0x1f);
         }
      }
   }

   mesh->info.per_primitive_outputs |= per_prim;
   *fs_per_vertex_var_mask = per_vertex_vars;
}

static uint8_t
mesh_prim_start(const struct tu_mesh_layout *l)
{
   if (l->writes_primitive_id)
      return 4 * (l->num_prim_attrs + l->num_vtx_regs_no_pos_psiz);

   if (!l->num_prim_attrs)
      return 0;

   unsigned start = 4 * l->num_vtx_regs;
   if (start + 4 + l->prim_stride / 4 <= 0x80)
      start += 4;
   return start;
}

void
tu_mesh_aqe_fs_key(const struct tu_mesh_layout *l, struct ir3_shader_key *key)
{
   key->mesh_inlocs = true;
   memset(&key->mesh, 0, sizeof(key->mesh));

   unsigned prim_start = mesh_prim_start(l);
   key->mesh.prim_start = prim_start;

   if (l->writes_layer || l->writes_viewport)
      key->mesh.layer_reg = l->num_vtx_regs;

   for (unsigned i = 0; i < 32; i++) {
      unsigned slot = VARYING_SLOT_VAR0 + i;
      if (l->vtx_off[slot] != TU_MESH_LAYOUT_NONE_16) {
         key->mesh.var[i] = 4 * l->vtx_reg[slot] + l->vtx_comp[slot] + 1;
      } else if (l->prim_off[slot] != TU_MESH_LAYOUT_NONE_16) {
         key->mesh.var[i] = prim_start + l->prim_off[slot] / 4 + 1;
      }
   }

   for (unsigned i = 0; i < 4; i++) {
      unsigned slot = VARYING_SLOT_CLIP_DIST0 + i;
      if (l->vtx_off[slot] != TU_MESH_LAYOUT_NONE_16)
         key->mesh.clip_cull[i] = 4 * l->vtx_reg[slot] + l->vtx_comp[slot] + 1;
   }

   if (l->writes_primitive_id) {
      key->mesh.primitive_id =
         prim_start + l->prim_off[VARYING_SLOT_PRIMITIVE_ID] / 4 + 1;
   }

   /* The barycentric coordinate goes after the vertex registers, the
    * gl_Layer/gl_ViewportIndex register that follows them and the
    * per-primitive varyings.
    */
   unsigned bary_coord = 4 * (l->num_vtx_regs + 1);
   if (l->num_prim_attrs)
      bary_coord = MAX2(bary_coord, align(prim_start + l->prim_stride / 4, 4));
   if (bary_coord + 4 <= 0x80)
      key->mesh.bary_coord = bary_coord + 1;
}
