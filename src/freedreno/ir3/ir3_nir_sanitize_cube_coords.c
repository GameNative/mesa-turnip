/*
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "ir3_nir.h"

/* Some A8XX parts hang when a cube map is sampled with a direction that has
 * no face projection: a component that is infinite or NaN, or all three
 * components zero. The result of such a lookup is undefined, so replace the
 * direction with +Z. Valid directions are left bit-identical.
 *
 * The tests work on the bit patterns so that no float optimization can fold
 * them away.
 */
static bool
sanitize_cube_coord(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
      return false;

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd:
   case nir_texop_tg4:
   case nir_texop_lod:
      break;
   default:
      return false;
   }

   int idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (idx < 0)
      return false;

   nir_def *coord = tex->src[idx].src.ssa;
   unsigned bit_size = coord->bit_size;
   assert(bit_size == 16 || bit_size == 32);
   assert(coord->num_components >= 3);

   const uint64_t exp_mask = bit_size == 16 ? 0x7c00 : 0x7f800000;
   const uint64_t abs_mask = bit_size == 16 ? 0x7fff : 0x7fffffff;

   b->cursor = nir_before_instr(&tex->instr);

   nir_def *not_finite = nir_imm_false(b);
   nir_def *all_zero = nir_imm_true(b);
   for (unsigned i = 0; i < 3; i++) {
      nir_def *c = nir_channel(b, coord, i);
      not_finite = nir_ior(b, not_finite,
                           nir_ieq_imm(b, nir_iand_imm(b, c, exp_mask),
                                       exp_mask));
      all_zero = nir_iand(b, all_zero,
                          nir_ieq_imm(b, nir_iand_imm(b, c, abs_mask), 0));
   }

   nir_def *pos_z = nir_vec3(b, nir_imm_floatN_t(b, 0.0, bit_size),
                             nir_imm_floatN_t(b, 0.0, bit_size),
                             nir_imm_floatN_t(b, 1.0, bit_size));
   nir_def *dir = nir_bcsel(b, nir_ior(b, not_finite, all_zero), pos_z,
                            nir_trim_vector(b, coord, 3));

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < coord->num_components; i++)
      comps[i] = i < 3 ? nir_channel(b, dir, i) : nir_channel(b, coord, i);

   nir_src_rewrite(&tex->src[idx].src, nir_vec(b, comps, coord->num_components));
   return true;
}

bool
ir3_nir_sanitize_cube_coords(nir_shader *shader)
{
   return nir_shader_tex_pass(shader, sanitize_cube_coord,
                              nir_metadata_control_flow, NULL);
}
