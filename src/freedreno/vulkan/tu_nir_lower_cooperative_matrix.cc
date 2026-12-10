/*
 * Copyright © 2023 Bas Nieuwenhuizen
 * Copyright © 2024 Collabora, Ltd.
 * Copyright © 2026 GameNative
 * SPDX-License-Identifier: MIT
 *
 * Based on panvk_nir_lower_cooperative_matrix.c.
 */

#include "tu_shader.h"

#include "nir_builder.h"
#include "util/hash_table.h"

/* Cooperative matrices are only exposed with a fixed subgroup size of 64,
 * see tu_has_cooperative_matrix(). Every matrix is split
 * into 8x8 tiles, so each invocation holds exactly one element of a tile:
 * element (r, c) lives in invocation 8 * r + c, for every matrix use.
 */
#define TU_CMAT_SUBGROUP_SIZE 64
#define TU_CMAT_TILE_DIM 8

/* With no other shared memory in the shader, the multiply stages the A and
 * B tiles of each subgroup through shared memory instead of shuffling them.
 * 128 dwords per subgroup, 16 subgroups for the largest workgroup.
 */
#define TU_CMAT_SCRATCH_DWORDS_PER_SUBGROUP (2 * TU_CMAT_SUBGROUP_SIZE)
#define TU_CMAT_SCRATCH_DWORDS 2048

struct lower_cmat_ctx {
   struct hash_table *type_mapping;
   nir_shader *shader;
   bool use_scratch;
   nir_variable *scratch;
};

static unsigned
get_cmat_length(struct glsl_cmat_description desc)
{
   return MAX2((desc.rows * desc.cols) / TU_CMAT_SUBGROUP_SIZE, 1);
}

static const struct glsl_type *
remap_matrix_type(struct lower_cmat_ctx *ctx, const struct glsl_type *orig)
{
   struct hash_entry *entry = _mesa_hash_table_search(ctx->type_mapping, orig);
   if (entry)
      return (const struct glsl_type *) entry->data;

   const struct glsl_type *new_type = orig;
   const struct glsl_type *leaf = glsl_without_array(orig);

   if (glsl_type_is_cmat(leaf)) {
      struct glsl_cmat_description desc = *glsl_get_cmat_description(leaf);
      new_type = glsl_type_wrap_in_arrays(
         glsl_vector_type((enum glsl_base_type) desc.element_type,
                          get_cmat_length(desc)),
         orig);
   }

   _mesa_hash_table_insert(ctx->type_mapping, orig, (void *) new_type);
   return new_type;
}

static bool
remap_type_in_place(struct lower_cmat_ctx *ctx, const struct glsl_type **type)
{
   const struct glsl_type *new_type = remap_matrix_type(ctx, *type);
   if (new_type == *type)
      return false;

   *type = new_type;
   return true;
}

static struct glsl_cmat_description
cmat_src_desc(nir_src src)
{
   return *glsl_get_cmat_description(nir_src_as_deref(src)->type);
}

static nir_def *
load_cmat_src(nir_builder *b, nir_src src)
{
   nir_deref_instr *deref = nir_src_as_deref(src);
   struct glsl_cmat_description desc = *glsl_get_cmat_description(deref->type);

   return nir_build_load_deref(
      b, get_cmat_length(desc),
      glsl_base_type_bit_size((enum glsl_base_type) desc.element_type),
      &deref->def, (enum gl_access_qualifier) 0);
}

static void
store_cmat_src(nir_builder *b, nir_src dst, nir_def *val)
{
   nir_store_deref(b, nir_src_as_deref(dst), val, ~0);
}

static bool
lower_cmat_load_store(nir_builder *b, nir_intrinsic_instr *intr)
{
   const bool is_load = intr->intrinsic == nir_intrinsic_cmat_load;
   const struct glsl_cmat_description desc =
      cmat_src_desc(intr->src[!is_load]);
   const enum glsl_base_type elem_type =
      (enum glsl_base_type) desc.element_type;
   const bool row_major =
      nir_intrinsic_matrix_layout(intr) == GLSL_MATRIX_LAYOUT_ROW_MAJOR;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[is_load]);

   nir_def *lane = nir_load_subgroup_invocation(b);

   const unsigned elem_size_B = glsl_base_type_bit_size(elem_type) / 8;
   const unsigned ptr_stride = glsl_get_bit_size(deref->type) / 8 *
                               glsl_get_vector_elements(deref->type);
   deref = nir_build_deref_cast(b, &deref->def, deref->modes, deref->type,
                                ptr_stride);
   const unsigned idx_bits = deref->def.bit_size;

   nir_def *col = nir_umod_imm(b, lane, desc.cols);
   nir_def *row = nir_udiv_imm(b, lane, desc.cols);
   nir_def *major = row_major ? row : col;
   nir_def *minor = row_major ? col : row;

   nir_def *stride = nir_u2uN(b, intr->src[2].ssa, idx_bits);
   major = nir_imul(b, nir_u2uN(b, major, idx_bits), stride);
   minor = nir_u2uN(b, minor, idx_bits);

   nir_deref_instr *e = nir_build_deref_ptr_as_array(b, deref, major);
   e = nir_build_deref_cast(b, &e->def, deref->modes,
                            glsl_scalar_type(elem_type), elem_size_B);
   e = nir_build_deref_ptr_as_array(b, e, minor);

   if (is_load)
      store_cmat_src(b, intr->src[0], nir_load_deref(b, e));
   else
      nir_store_deref(b, e, load_cmat_src(b, intr->src[!is_load]), ~0);

   nir_instr_remove(&intr->instr);
   return true;
}

static nir_deref_instr *
cmat_scratch_deref(nir_builder *b, struct lower_cmat_ctx *ctx, nir_def *index)
{
   if (!ctx->scratch) {
      ctx->scratch = nir_variable_create(
         ctx->shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), TU_CMAT_SCRATCH_DWORDS, 4),
         "tu_cmat_scratch");
   }

   return nir_build_deref_array(b, nir_build_deref_var(b, ctx->scratch),
                                index);
}

static void
store_cmat_scratch(nir_builder *b, struct lower_cmat_ctx *ctx, nir_def *index,
                   nir_def *val)
{
   nir_store_deref(b, cmat_scratch_deref(b, ctx, index), nir_u2u32(b, val),
                   0x1);
}

static nir_def *
load_cmat_scratch(nir_builder *b, struct lower_cmat_ctx *ctx, nir_def *index,
                  unsigned bit_size)
{
   return nir_u2uN(b, nir_load_deref(b, cmat_scratch_deref(b, ctx, index)),
                   bit_size);
}

static void
cmat_subgroup_barrier(nir_builder *b)
{
   nir_barrier(b, .execution_scope = SCOPE_SUBGROUP,
               .memory_scope = SCOPE_SUBGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
}

/* D = A * B + C on 8x8 tiles with one element per invocation. Invocation
 * 8 * r + c accumulates A[r][k] * B[k][c] over k, fetching A[r][k] from
 * invocation 8 * r + k and B[k][c] from invocation 8 * k + c.
 */
static bool
lower_cmat_muladd(nir_builder *b, nir_intrinsic_instr *intr,
                  struct lower_cmat_ctx *ctx)
{
   const struct glsl_cmat_description a_desc = cmat_src_desc(intr->src[1]);
   const struct glsl_cmat_description c_desc = cmat_src_desc(intr->src[3]);
   const enum glsl_base_type c_type = (enum glsl_base_type) c_desc.element_type;
   const unsigned ab_bits =
      glsl_base_type_bit_size((enum glsl_base_type) a_desc.element_type);
   const unsigned acc_bits = glsl_base_type_bit_size(c_type);
   const bool is_float = glsl_base_type_is_float(c_type);
   const unsigned signed_mask = nir_intrinsic_cmat_signed_mask(intr);
   const bool saturate = nir_intrinsic_saturate(intr);

   nir_def *a = load_cmat_src(b, intr->src[1]);
   nir_def *b_mat = load_cmat_src(b, intr->src[2]);
   nir_def *acc = load_cmat_src(b, intr->src[3]);

   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *row_base = nir_iand_imm(b, lane, ~(TU_CMAT_TILE_DIM - 1));
   nir_def *col = nir_iand_imm(b, lane, TU_CMAT_TILE_DIM - 1);

   nir_def *scratch_base = NULL;
   if (ctx->use_scratch) {
      scratch_base = nir_imul_imm(b, nir_load_subgroup_id(b),
                                  TU_CMAT_SCRATCH_DWORDS_PER_SUBGROUP);
      store_cmat_scratch(b, ctx, nir_iadd(b, scratch_base, lane), a);
      store_cmat_scratch(b, ctx,
                         nir_iadd(b, nir_iadd_imm(b, scratch_base,
                                                  TU_CMAT_SUBGROUP_SIZE),
                                  lane),
                         b_mat);
      cmat_subgroup_barrier(b);
   }

   for (unsigned k = 0; k < TU_CMAT_TILE_DIM; k++) {
      nir_def *a_lane = nir_iadd_imm(b, row_base, k);
      nir_def *b_lane = nir_iadd_imm(b, col, k * TU_CMAT_TILE_DIM);

      nir_def *a_k, *b_k;
      if (ctx->use_scratch) {
         a_k = load_cmat_scratch(b, ctx, nir_iadd(b, scratch_base, a_lane),
                                 ab_bits);
         b_k = load_cmat_scratch(
            b, ctx,
            nir_iadd(b, nir_iadd_imm(b, scratch_base, TU_CMAT_SUBGROUP_SIZE),
                     b_lane),
            ab_bits);
      } else {
         a_k = nir_shuffle(b, a, a_lane);
         b_k = nir_shuffle(b, b_mat, b_lane);
      }

      if (is_float) {
         nir_def *prod = nir_fmul(b, nir_f2fN(b, a_k, acc_bits),
                                  nir_f2fN(b, b_k, acc_bits));
         acc = nir_fadd(b, acc, prod);
      } else {
         a_k = (signed_mask & NIR_CMAT_A_SIGNED) ? nir_i2iN(b, a_k, acc_bits)
                                                 : nir_u2uN(b, a_k, acc_bits);
         b_k = (signed_mask & NIR_CMAT_B_SIGNED) ? nir_i2iN(b, b_k, acc_bits)
                                                 : nir_u2uN(b, b_k, acc_bits);
         nir_def *prod = nir_imul(b, a_k, b_k);
         if (!saturate)
            acc = nir_iadd(b, acc, prod);
         else if (signed_mask & NIR_CMAT_C_SIGNED)
            acc = nir_iadd_sat(b, acc, prod);
         else
            acc = nir_uadd_sat(b, acc, prod);
      }
   }

   if (ctx->use_scratch)
      cmat_subgroup_barrier(b);

   store_cmat_src(b, intr->src[0], acc);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
lower_cmat_instr(nir_builder *b, nir_instr *instr, struct lower_cmat_ctx *ctx)
{
   /* Processed in reverse, so the intrinsics below still see the original
    * cmat-typed derefs when reading the description.
    */
   if (instr->type == nir_instr_type_deref) {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      return remap_type_in_place(ctx, &deref->type);
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_construct: {
      nir_def *r = nir_replicate(b, intr->src[1].ssa,
                                 get_cmat_length(cmat_src_desc(intr->src[0])));
      store_cmat_src(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_length: {
      const unsigned length = get_cmat_length(nir_intrinsic_cmat_desc(intr));
      nir_def_replace(&intr->def, nir_imm_int(b, length));
      return true;
   }

   case nir_intrinsic_cmat_extract: {
      nir_def *mat = load_cmat_src(b, intr->src[0]);
      nir_def *elem = nir_vector_extract(b, mat, intr->src[1].ssa);
      nir_def_replace(&intr->def, elem);
      return true;
   }

   case nir_intrinsic_cmat_insert: {
      nir_def *mat = load_cmat_src(b, intr->src[2]);
      nir_def *r = nir_vector_insert(b, mat, intr->src[1].ssa,
                                     intr->src[3].ssa);
      store_cmat_src(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_copy:
      nir_build_copy_deref(b, intr->src[0].ssa, intr->src[1].ssa);
      nir_instr_remove(instr);
      return true;

   case nir_intrinsic_cmat_load:
   case nir_intrinsic_cmat_store:
      return lower_cmat_load_store(b, intr);

   case nir_intrinsic_cmat_muladd:
      return lower_cmat_muladd(b, intr, ctx);

   case nir_intrinsic_cmat_unary_op:
   case nir_intrinsic_cmat_binary_op:
   case nir_intrinsic_cmat_scalar_op: {
      nir_def *a = load_cmat_src(b, intr->src[1]);
      b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);

      nir_def *r;
      if (intr->intrinsic == nir_intrinsic_cmat_unary_op) {
         r = nir_build_alu1(b, nir_intrinsic_alu_op(intr), a);
      } else {
         nir_def *y = intr->intrinsic == nir_intrinsic_cmat_binary_op
                         ? load_cmat_src(b, intr->src[2])
                         : intr->src[2].ssa;
         r = nir_build_alu2(b, nir_intrinsic_alu_op(intr), a, y);
      }

      b->fp_math_ctrl = nir_fp_fast_math;
      store_cmat_src(b, intr->src[0], r);
      nir_instr_remove(instr);
      return true;
   }

   case nir_intrinsic_cmat_bitcast:
      store_cmat_src(b, intr->src[0], load_cmat_src(b, intr->src[1]));
      nir_instr_remove(instr);
      return true;

   case nir_intrinsic_cmat_convert: {
      struct glsl_cmat_description dst = cmat_src_desc(intr->src[0]);
      struct glsl_cmat_description src = cmat_src_desc(intr->src[1]);
      nir_def *ret = load_cmat_src(b, intr->src[1]);

      if (dst.element_type != src.element_type) {
         b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
         nir_op op = nir_type_conversion_op(
            nir_get_nir_type_for_glsl_base_type(
               (enum glsl_base_type) src.element_type),
            nir_get_nir_type_for_glsl_base_type(
               (enum glsl_base_type) dst.element_type),
            nir_rounding_mode_undef);
         ret = nir_build_alu1(b, op, ret);
         b->fp_math_ctrl = nir_fp_fast_math;
      }

      store_cmat_src(b, intr->src[0], ret);
      nir_instr_remove(instr);
      return true;
   }

   default:
      return false;
   }
}

static bool
lower_cmat_impl(nir_function_impl *impl, struct lower_cmat_ctx *ctx)
{
   bool progress = false;

   nir_foreach_function_temp_variable(var, impl) {
      if (remap_type_in_place(ctx, &var->type))
         progress = true;
   }

   nir_builder b = nir_builder_create(impl);
   nir_foreach_block_reverse_safe(block, impl) {
      nir_foreach_instr_reverse_safe(instr, block) {
         if (lower_cmat_instr(&b, instr, ctx))
            progress = true;
      }
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool
shader_has_shared_variables(nir_shader *nir)
{
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared)
      return true;
   return false;
}

bool
tu_nir_lower_cooperative_matrix(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE ||
       !nir->info.cs.has_cooperative_matrix)
      return false;

   const struct nir_lower_coopmat_args args = {
      .m_gran = TU_CMAT_TILE_DIM,
      .n_gran = TU_CMAT_TILE_DIM,
      .k_gran = TU_CMAT_TILE_DIM,
   };
   bool progress =
      nir_lower_cooperative_matrix_flexible_dimensions(nir, &args);

   if (progress) {
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables,
               (nir_variable_mode) (nir_var_function_temp |
                                    nir_var_shader_temp),
               NULL);
   }

   struct lower_cmat_ctx ctx = {
      .type_mapping = _mesa_pointer_hash_table_create(NULL),
      .shader = nir,
      .use_scratch = !shader_has_shared_variables(nir),
      .scratch = NULL,
   };

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_temp) {
      if (remap_type_in_place(&ctx, &var->type))
         progress = true;
   }

   nir_foreach_function_impl(impl, nir) {
      if (lower_cmat_impl(impl, &ctx))
         progress = true;
   }

   _mesa_hash_table_destroy(ctx.type_mapping, NULL);
   return progress;
}
