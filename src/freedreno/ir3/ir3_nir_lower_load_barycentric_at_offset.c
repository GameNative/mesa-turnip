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

static nir_def *
ir3_nir_lower_load_barycentric_at_offset_instr(nir_builder *b, nir_instr *instr,
                                               void *data)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   enum glsl_interp_mode interp_mode = nir_intrinsic_interp_mode(intr);

#define chan(var, c) nir_channel(b, var, c)

   nir_def *off = intr->src[0].ssa;
   /* note: at_offset is defined to be relative to the center of the pixel */
   nir_def *ij = nir_load_barycentric_pixel(b, 32, .interp_mode = interp_mode);

   /* Need helper invocations for our ddx/ddys to work. */
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT)
      b->shader->info.fs.needs_coarse_quad_helper_invocations = true;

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

static bool
ir3_nir_lower_load_barycentric_at_offset_filter(const nir_instr *instr,
                                                const void *data)
{
   return (instr->type == nir_instr_type_intrinsic &&
           nir_instr_as_intrinsic(instr)->intrinsic ==
              nir_intrinsic_load_barycentric_at_offset);
}

bool
ir3_nir_lower_load_barycentric_at_offset(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_lower_instructions(
      shader, ir3_nir_lower_load_barycentric_at_offset_filter,
      ir3_nir_lower_load_barycentric_at_offset_instr, NULL);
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

/**
 * load_barycentric_coord_{pixel,centroid,sample} is the coordinate triple
 * (i, j, 1 - i - j) at the interpolation location the mode names, and it is the
 * same space the two-component load_barycentric_* form returns -- the one the
 * at_offset lowering above walks with plain derivatives.
 *
 * The order is not the pair followed by its complement.  The interpolator forms
 * a value as (1 - i - j) * v0 + i * v1 + j * v2, so the coordinates belong to
 * the vertices as (w0, w1, w2) = (1 - i - j, i, j) -- the *third* weight is the
 * derived one, and it is the one that goes first.  Measured on an Adreno 830
 * over 1222 pixels of a known triangle: with the pair emitted first, every
 * pixel's channel order was exactly (w1, w2, w0), max error 8.8e-05.
 *
 * This is the lowering that VK_KHR_fragment_shader_barycentric is built on:
 * gl_BaryCoordEXT becomes nir_load_barycentric_coord_pixel in
 * nir_lower_system_values, and without a case for it here the intrinsic reaches
 * ir3, which has none either.
 */
static nir_def *
ir3_nir_lower_barycentric_coord_instr(nir_builder *b, nir_instr *instr,
                                      void *data)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   enum glsl_interp_mode interp_mode = nir_intrinsic_interp_mode(intr);

   nir_def *ij;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_barycentric_coord_pixel:
      ij = nir_load_barycentric_pixel(b, 32, .interp_mode = interp_mode);
      break;
   case nir_intrinsic_load_barycentric_coord_centroid:
      ij = nir_load_barycentric_centroid(b, 32, .interp_mode = interp_mode);
      break;
   case nir_intrinsic_load_barycentric_coord_sample:
      ij = nir_load_barycentric_sample(b, 32, .interp_mode = interp_mode);
      break;
   default:
      UNREACHABLE("not a coordinate load");
   }

   nir_def *one = nir_imm_float(b, 1.0f);

   return nir_vec3(b, nir_fsub(b, one, nir_fadd(b, nir_channel(b, ij, 0),
                                                nir_channel(b, ij, 1))),
                   nir_channel(b, ij, 0), nir_channel(b, ij, 1));
}

static bool
ir3_nir_lower_barycentric_coord_filter(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_barycentric_coord_centroid:
   case nir_intrinsic_load_barycentric_coord_sample:
      return true;
   default:
      return false;
   }
}

bool
ir3_nir_lower_barycentric_coord(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_lower_instructions(
      shader, ir3_nir_lower_barycentric_coord_filter,
      ir3_nir_lower_barycentric_coord_instr, NULL);
}

/**
 * VK_KHR_fragment_shader_barycentric, PerVertexKHR fragment inputs.
 *
 * nir_lower_io turns a PerVertexKHR-decorated fragment input into
 * nir_intrinsic_load_input_vertex, whose src[0] is the triangle corner
 * (0, 1 or 2) and whose src[1] is the varying offset.  This driver has no
 * per-vertex fetch: the interpolator is the only source of varying values.
 * But the interpolator can be asked to interpolate at any point, and at a
 * triangle corner the interpolated value *is* the raw per-vertex attribute.
 * The barycentric triple is (1, 0, 0), (0, 1, 0) or (0, 0, 1) there, so the
 * weighted sum has exactly one non-zero term and the perspective divide
 * cancels -- numerator and denominator are both scaled by 1/w of that same
 * vertex.  So the corner value is the attribute itself, exactly, in either
 * interpolation mode.
 *
 * The pair the interpolator takes is (w1, w2) -- it forms
 * (1 - i - j) * v0 + i * v1 + j * v2 -- so the three corners are (0, 0),
 * (1, 0) and (0, 1).  This is the same materialisation the vendor driver
 * does: its create_frag_barycentric_coord builds the coordinate pair out of
 * the immediates 1.0f and 0.0f for exactly this purpose.
 *
 * Each per-vertex load therefore becomes up to three ordinary interpolated
 * loads, one per corner, plus a select on the vertex index.  A constant
 * index -- what v[0], v[1], v[2] compile to -- folds to a single load.
 */
static nir_def *
pervertex_corner_coord(nir_builder *b, unsigned vtx)
{
   static const float coords[3][2] = {
      { 0.0f, 0.0f }, /* vertex 0: (w0, w1, w2) = (1, 0, 0) */
      { 1.0f, 0.0f }, /* vertex 1 */
      { 0.0f, 1.0f }, /* vertex 2 */
   };

   return nir_imm_vec2(b, coords[vtx][0], coords[vtx][1]);
}

static nir_def *
pervertex_corner_load(nir_builder *b, nir_intrinsic_instr *intr, unsigned vtx)
{
   nir_io_semantics semantics = nir_intrinsic_io_semantics(intr);

   /* Only load_input_vertex is allowed to carry this; the load being replaced
    * is the one that has it.
    */
   semantics.interp_explicit_strict = false;

   return nir_load_interpolated_input(
      b, intr->def.num_components, intr->def.bit_size,
      pervertex_corner_coord(b, vtx), nir_imm_int(b, 0),
      .base = nir_intrinsic_base(intr),
      .component = nir_intrinsic_component(intr),
      .dest_type = nir_intrinsic_dest_type(intr),
      .io_semantics = semantics);
}

static bool
lower_pervertex_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   /* per_vertex_input is the form nir_lower_io emits for a per-vertex input
    * that is flat-qualified, which PerVertexKHR allows; either way src[0] is
    * the corner and src[1] the varying offset.
    */
   if (intr->intrinsic != nir_intrinsic_load_input_vertex &&
       intr->intrinsic != nir_intrinsic_load_per_vertex_input)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *value;
   nir_scalar vertex = nir_scalar_resolved(intr->src[0].ssa, 0);

   if (nir_scalar_is_const(vertex)) {
      unsigned vtx = nir_scalar_as_uint(vertex);

      /* An index outside 0..2 is undefined in Vulkan.  Clamp it so an
       * ill-formed shader cannot make the compiler read past the corner
       * table, rather than inventing a value for it.
       */
      value = pervertex_corner_load(b, intr, vtx > 2 ? 2 : vtx);
   } else {
      nir_def *corners[3];

      for (unsigned vtx = 0; vtx < 3; vtx++)
         corners[vtx] = pervertex_corner_load(b, intr, vtx);

      value = nir_bcsel(b, nir_ieq_imm(b, intr->src[0].ssa, 0), corners[0],
                        nir_bcsel(b, nir_ieq_imm(b, intr->src[0].ssa, 1),
                                  corners[1], corners[2]));
   }

   nir_def_replace(&intr->def, value);

   return true;
}

bool
ir3_nir_lower_pervertex_input(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_intrinsics_pass(shader, lower_pervertex_input,
                                     nir_metadata_control_flow, NULL);
}
