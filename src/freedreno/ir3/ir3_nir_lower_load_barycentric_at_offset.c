/*
 * Copyright © 2019 Google, Inc.
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "ir3_nir.h"

/**
 * This pass lowers load_barycentric_at_offset to dsx.3d/dsy.3d and alu
 * instructions.
 */

/* Whether the offset is computed from load_sample_pos_from_id through ALU
 * instructions only, i.e. comes from interpolateAtSample().
 */
static bool
offset_is_from_sample_pos(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);

   if (instr->type == nir_instr_type_intrinsic)
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_sample_pos_from_id;

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      if (offset_is_from_sample_pos(alu->src[i].src.ssa))
         return true;
   }

   return false;
}

#define chan(var, c) nir_channel(b, var, c)

static nir_def *
offset_barycentric(nir_builder *b, nir_def *ij, nir_def *off,
                   enum glsl_interp_mode interp_mode)
{
   if (interp_mode != INTERP_MODE_SMOOTH) {
      /* Offset our pixel center ij by the offset argument (units of pixels)
       * times the derivatives of ij in screen space.
       */
      nir_def *new_ij = ij;
      new_ij = nir_fmad(b, chan(off, 0), nir_ddx(b, ij), new_ij);
      new_ij = nir_fmad(b, chan(off, 1), nir_ddy(b, ij), new_ij);

      return new_ij;
   } else {
      nir_def *center_w = nir_frcp(b, nir_load_persp_center_rhw_ir3(b, 32));

      /* scaled ij -- ij comes in multiplied by by 1/center_w so multiply that
       * back out, plus add center_w as the 3rd component for taking the
       * derivatives.
       *
       * We actually suspect that we should be using rhw here instead of center_w,
       * but no tests seem to distinguish between the two.
       */
      nir_def *sij =
         nir_vec3(b, nir_fmul(b, chan(ij, 0), center_w), nir_fmul(b, chan(ij, 1), center_w), center_w);

      /* Get the offset value from pixel center for ij, and also for w. */
      nir_def *pos = sij;
      pos = nir_fmad(b, chan(off, 0), nir_ddx(b, sij), pos);
      pos = nir_fmad(b, chan(off, 1), nir_ddy(b, sij), pos);

      /* convert back into screen space, dividing by the offset 1/w */
      return nir_fmul(b, nir_trim_vector(b, pos, 2),
                      nir_frcp(b, chan(pos, 2)));
   }
}

static nir_def *
ir3_nir_lower_load_barycentric_at_offset_instr(nir_builder *b, nir_instr *instr,
                                               void *data)
{
   const struct ir3_compiler *compiler = data;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   enum glsl_interp_mode interp_mode = nir_intrinsic_interp_mode(intr);

   nir_def *off = intr->src[0].ssa;
   /* note: at_offset is defined to be relative to the center of the pixel */
   nir_def *ij = nir_load_barycentric_pixel(b, 32, .interp_mode = interp_mode);

   /* On a6xx/a7xx, a sample-derived offset gets a select against the pixel
    * center ij, keyed on the offset being exactly (0, 0).
    */
   nir_def *at_center = NULL;
   if (compiler->gen <= 7 && offset_is_from_sample_pos(off))
      at_center = nir_ball_fequal2(b, off, nir_imm_vec2(b, 0.0, 0.0));

   /* Need helper invocations for our ddx/ddys to work. */
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT)
      b->shader->info.fs.needs_coarse_quad_helper_invocations = true;

   nir_def *new_ij = offset_barycentric(b, ij, off, interp_mode);
   if (!at_center)
      return new_ij;

   return nir_select_barycentric_at_center_ir3(b, at_center, new_ij, ij);
}

static bool
ir3_nir_lower_load_barycentric_at_offset_filter(const nir_instr *instr,
                                                const void *data)
{
   return (instr->type == nir_instr_type_intrinsic &&
           nir_instr_as_intrinsic(instr)->intrinsic ==
              nir_intrinsic_load_barycentric_at_offset);
}

bool
ir3_nir_lower_load_barycentric_at_offset(nir_shader *shader,
                                         const struct ir3_compiler *compiler)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_lower_instructions(
      shader, ir3_nir_lower_load_barycentric_at_offset_filter,
      ir3_nir_lower_load_barycentric_at_offset_instr, (void *)compiler);
}

/**
 * This pass lowers load_barycentric_coord_at_sample/at_offset to
 * load_barycentric_coord_ir3 of a load_barycentric_at_offset, which the pass
 * above then lowers. A sample is turned into its offset from the pixel
 * center.
 */

static bool
ir3_nir_lower_barycentric_coord_at_offset_instr(nir_builder *b,
                                                nir_intrinsic_instr *intr,
                                                void *data)
{
   nir_def *off;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_barycentric_coord_at_sample:
      off = nir_fadd_imm(b, nir_load_sample_pos_from_id(b, 32, intr->src[0].ssa),
                         -0.5);
      break;
   case nir_intrinsic_load_barycentric_coord_at_offset:
      off = intr->src[0].ssa;
      break;
   default:
      return false;
   }

   enum glsl_interp_mode interp_mode = nir_intrinsic_interp_mode(intr);
   nir_def *ij =
      nir_load_barycentric_at_offset(b, 32, off, .interp_mode = interp_mode);
   nir_def_replace(&intr->def, nir_load_barycentric_coord_ir3(
                                  b, 32, ij, .interp_mode = interp_mode));
   return true;
}

bool
ir3_nir_lower_barycentric_coord_at_offset(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_intrinsics_pass(
      shader, ir3_nir_lower_barycentric_coord_at_offset_instr,
      nir_metadata_control_flow, NULL);
}
