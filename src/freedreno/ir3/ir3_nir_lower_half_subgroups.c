/*
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "ir3_nir.h"

/* Subgroups of half a wave (IR3_HALF_OF_SINGLE).
 *
 * The shader runs in waves of 64 invocations but the API subgroup is 32:
 * lanes 0..31 and lanes 32..63 of a wave are two separate subgroups. This
 * pass rewrites every subgroup operation into wave-wide operations with the
 * same per-half result, so that afterwards the shader is an ordinary
 * single-wavesize shader and the rest of the subgroup lowering applies
 * unchanged.
 *
 * Wave-wide operations only see active invocations, and either half may be
 * partly or entirely inactive at any point. The rewrites therefore never
 * depend on the other half being active:
 *
 * - Ballots take the 32-bit half of the wave ballot that belongs to the
 *   invocation. Votes, elect and the first/last invocation are derived from
 *   that.
 * - A value read from another invocation is read twice with a wave-uniform
 *   index, once per half, and selected per lane.
 * - Shuffles keep their source lane inside the half.
 * - Full reductions and scans run twice over the wave, each time with the
 *   other half's values replaced by the identity of the operation.
 *
 * Reads and shuffles are rewritten after everything else. At that point no
 * operation with subgroup-uniform results is left, so divergence analysis
 * describes uniformity across the whole wave and can choose the fast paths.
 */

#define HALF_SIZE 32

static nir_def *
lane(nir_builder *b)
{
   return nir_load_subgroup_invocation(b);
}

static nir_def *
lane_in_half(nir_builder *b)
{
   return nir_iand_imm(b, lane(b), HALF_SIZE - 1);
}

static nir_def *
upper_half(nir_builder *b)
{
   return nir_test_mask(b, lane(b), HALF_SIZE);
}

static void
wave_ballot(nir_builder *b, nir_def *cond, nir_def **lower, nir_def **upper)
{
   nir_def *ballot = nir_ballot(b, 2, 32, cond);
   *lower = nir_channel(b, ballot, 0);
   *upper = nir_channel(b, ballot, 1);
}

/* The 32-bit ballot of the invocation's own half. */
static nir_def *
half_ballot(nir_builder *b, nir_def *cond)
{
   nir_def *lower, *upper;
   wave_ballot(b, cond, &lower, &upper);
   return nir_bcsel(b, upper_half(b), upper, lower);
}

/* The first active lane of each half, as wave-uniform indices that are always
 * inside the half even when it has no active lane.
 */
static void
first_lanes(nir_builder *b, nir_def **lower, nir_def **upper)
{
   nir_def *lower_mask, *upper_mask;
   wave_ballot(b, nir_imm_true(b), &lower_mask, &upper_mask);
   *lower = nir_iand_imm(b, nir_find_lsb(b, lower_mask), HALF_SIZE - 1);
   *upper = nir_ior_imm(b, nir_iand_imm(b, nir_find_lsb(b, upper_mask),
                                        HALF_SIZE - 1),
                        HALF_SIZE);
}

/* x read from lane lower in the lower half and from lane upper in the upper
 * half. Both indices must be wave-uniform.
 */
static nir_def *
read_per_half(nir_builder *b, nir_def *x, nir_def *lower, nir_def *upper)
{
   return nir_bcsel(b, upper_half(b), nir_read_invocation(b, x, upper),
                    nir_read_invocation(b, x, lower));
}

static nir_def *
read_first_per_half(nir_builder *b, nir_def *x)
{
   nir_def *lower, *upper;
   first_lanes(b, &lower, &upper);
   return read_per_half(b, x, lower, upper);
}

/* Bits 0..31 of a ballot value. */
static nir_def *
ballot_bits(nir_builder *b, nir_def *value)
{
   return nir_u2uN(b, nir_channel(b, value, 0), 32);
}

static nir_def *
to_ballot_type(nir_builder *b, nir_def *bits, const nir_def *def)
{
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   comps[0] = nir_u2uN(b, bits, def->bit_size);
   for (unsigned i = 1; i < def->num_components; i++)
      comps[i] = nir_imm_intN_t(b, 0, def->bit_size);
   return nir_vec(b, comps, def->num_components);
}

static nir_def *
le_mask(nir_builder *b)
{
   return nir_ushr(b, nir_imm_int(b, ~0),
                   nir_isub_imm(b, HALF_SIZE - 1, lane_in_half(b)));
}

static nir_def *
lt_mask(nir_builder *b)
{
   return nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), lane_in_half(b)), -1);
}

static nir_def *
subgroup_mask(nir_builder *b, nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_subgroup_eq_mask:
      return nir_ishl(b, nir_imm_int(b, 1), lane_in_half(b));
   case nir_intrinsic_load_subgroup_ge_mask:
      return nir_ishl(b, nir_imm_int(b, ~0), lane_in_half(b));
   case nir_intrinsic_load_subgroup_gt_mask:
      return nir_ishl(b, nir_imm_int(b, ~1), lane_in_half(b));
   case nir_intrinsic_load_subgroup_le_mask:
      return le_mask(b);
   case nir_intrinsic_load_subgroup_lt_mask:
      return lt_mask(b);
   default:
      UNREACHABLE("not a subgroup mask");
   }
}

static nir_def *
vote_all_equal(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *x = intr->src[0].ssa;
   nir_def *first = read_first_per_half(b, x);

   nir_def *equal = nir_imm_true(b);
   for (unsigned i = 0; i < x->num_components; i++) {
      nir_def *a = nir_channel(b, x, i);
      nir_def *c = nir_channel(b, first, i);
      equal = nir_iand(b, equal, intr->intrinsic == nir_intrinsic_vote_feq
                                    ? nir_feq(b, a, c)
                                    : nir_ieq(b, a, c));
   }

   return nir_ieq_imm(b, half_ballot(b, nir_inot(b, equal)), 0);
}

static nir_def *
num_subgroups(nir_builder *b)
{
   const shader_info *info = &b->shader->info;
   if (!info->workgroup_size_variable) {
      unsigned size = info->workgroup_size[0] * info->workgroup_size[1] *
                      info->workgroup_size[2];
      return nir_imm_int(b, DIV_ROUND_UP(size, HALF_SIZE));
   }

   nir_def *size = nir_load_workgroup_size(b);
   nir_def *count = nir_imul(b, nir_imul(b, nir_channel(b, size, 0),
                                         nir_channel(b, size, 1)),
                             nir_channel(b, size, 2));
   return nir_ushr_imm(b, nir_iadd_imm(b, count, HALF_SIZE - 1), 5);
}

/* Run the wave-wide operation twice at the current control flow level, once
 * with the upper half replaced by the identity and once with the lower half
 * replaced, and pick the result of the own half. Keeping the hardware scan
 * loops out of lane-divergent control flow means every invocation that
 * reaches the operation also takes part in it.
 */
static nir_def *
per_half(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *src = intr->src[0].ssa;
   nir_op op = nir_intrinsic_reduction_op(intr);
   nir_const_value ident_val = nir_alu_binop_identity(op, src->bit_size);
   nir_const_value ident_vec[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < src->num_components; i++)
      ident_vec[i] = ident_val;
   nir_def *ident =
      nir_build_imm(b, src->num_components, src->bit_size, ident_vec);
   nir_def *upper = upper_half(b);

   nir_def *res[2];
   for (unsigned h = 0; h < 2; h++) {
      nir_intrinsic_instr *copy =
         nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      if (copy->intrinsic == nir_intrinsic_reduce)
         nir_intrinsic_set_cluster_size(copy, 0);
      nir_def *half_src = h ? nir_bcsel(b, upper, src, ident)
                            : nir_bcsel(b, upper, ident, src);
      nir_builder_instr_insert(b, &copy->instr);
      nir_src_rewrite(&copy->src[0], half_src);
      res[h] = &copy->def;
   }
   return nir_bcsel(b, upper, res[1], res[0]);
}

/* Everything except reads and shuffles. Returns NULL to keep the
 * instruction.
 */
static nir_def *
lower_op(nir_builder *b, nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
      return nir_imm_int(b, HALF_SIZE);

   case nir_intrinsic_load_subgroup_invocation:
      return lane_in_half(b);

   case nir_intrinsic_load_subgroup_id:
      return nir_iadd(b, nir_ishl_imm(b, nir_load_subgroup_id(b), 1),
                      nir_ushr_imm(b, lane(b), 5));

   case nir_intrinsic_load_num_subgroups:
      return num_subgroups(b);

   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
      return to_ballot_type(b, subgroup_mask(b, intr->intrinsic), &intr->def);

   case nir_intrinsic_ballot:
   case nir_intrinsic_ballot_relaxed:
      return to_ballot_type(b, half_ballot(b, intr->src[0].ssa), &intr->def);

   case nir_intrinsic_inverse_ballot:
      return nir_test_mask(b, nir_ushr(b, ballot_bits(b, intr->src[0].ssa),
                                       lane_in_half(b)), 1);

   case nir_intrinsic_ballot_bit_count_reduce:
      return nir_bit_count(b, ballot_bits(b, intr->src[0].ssa));

   case nir_intrinsic_ballot_bit_count_inclusive:
      return nir_bit_count(b, nir_iand(b, ballot_bits(b, intr->src[0].ssa),
                                       le_mask(b)));

   case nir_intrinsic_ballot_bit_count_exclusive:
      return nir_bit_count(b, nir_iand(b, ballot_bits(b, intr->src[0].ssa),
                                       lt_mask(b)));

   case nir_intrinsic_ballot_find_lsb:
      return nir_find_lsb(b, ballot_bits(b, intr->src[0].ssa));

   case nir_intrinsic_ballot_find_msb:
      return nir_ufind_msb(b, ballot_bits(b, intr->src[0].ssa));

   case nir_intrinsic_vote_any:
      return nir_ine_imm(b, half_ballot(b, intr->src[0].ssa), 0);

   case nir_intrinsic_vote_all:
      return nir_ieq_imm(b, half_ballot(b, nir_inot(b, intr->src[0].ssa)), 0);

   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_vote_feq:
      return vote_all_equal(b, intr);

   case nir_intrinsic_elect:
      return nir_ieq(b, lane_in_half(b),
                     nir_find_lsb(b, half_ballot(b, nir_imm_true(b))));

   case nir_intrinsic_first_invocation:
      return nir_find_lsb(b, half_ballot(b, nir_imm_true(b)));

   case nir_intrinsic_last_invocation:
      return nir_ufind_msb(b, half_ballot(b, nir_imm_true(b)));

   case nir_intrinsic_read_first_invocation:
      return read_first_per_half(b, intr->src[0].ssa);

   case nir_intrinsic_as_uniform:
      return intr->src[0].ssa;

   case nir_intrinsic_read_invocation:
      /* The index is uniform in the subgroup, so this is a shuffle. */
      return nir_shuffle(b, intr->src[0].ssa, intr->src[1].ssa);

   case nir_intrinsic_reduce: {
      unsigned cluster_size = nir_intrinsic_cluster_size(intr);
      if (cluster_size != 0 && cluster_size < HALF_SIZE)
         return NULL;
      return per_half(b, intr);
   }

   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      return per_half(b, intr);

   default:
      return NULL;
   }
}

struct half_shuffle {
   nir_intrinsic_instr *shuffle;
   /* Source lane within the half. */
   nir_def *index;
};

/* Keeps the source lane of every shuffle inside the half. Plain shuffles are
 * recorded to pick a faster form once divergence is known.
 */
static nir_def *
lower_shuffle(nir_builder *b, nir_intrinsic_instr *intr,
              struct util_dynarray *shuffles, bool *progress)
{
   nir_def *x = intr->src[0].ssa;

   switch (intr->intrinsic) {
   case nir_intrinsic_shuffle: {
      nir_def *index = nir_iand_imm(b, intr->src[1].ssa, HALF_SIZE - 1);
      nir_def *src_lane = nir_ior(b, nir_iand_imm(b, lane(b), HALF_SIZE), index);
      nir_def *res = nir_shuffle(b, x, src_lane);
      struct half_shuffle entry = {
         .shuffle = nir_def_as_intrinsic(res),
         .index = index,
      };
      util_dynarray_append(shuffles, entry);
      return res;
   }

   case nir_intrinsic_shuffle_xor:
      return nir_shuffle_xor(b, x, nir_iand_imm(b, intr->src[1].ssa,
                                                HALF_SIZE - 1));

   case nir_intrinsic_shuffle_up: {
      /* Out of range is undefined, return the invocation's own value. */
      nir_def *delta = intr->src[1].ssa;
      nir_def *in_range = nir_uge(b, lane_in_half(b), delta);
      return nir_bcsel(b, in_range, nir_shuffle_up(b, x, delta), x);
   }

   case nir_intrinsic_shuffle_down: {
      nir_def *delta = intr->src[1].ssa;
      nir_def *in_range =
         nir_ult(b, delta, nir_isub_imm(b, HALF_SIZE, lane_in_half(b)));
      return nir_bcsel(b, in_range, nir_shuffle_down(b, x, delta), x);
   }

   case nir_intrinsic_rotate: {
      unsigned cluster_size = nir_intrinsic_cluster_size(intr);
      if (cluster_size == 0 || cluster_size > HALF_SIZE) {
         nir_intrinsic_set_cluster_size(intr, HALF_SIZE);
         *progress = true;
      }
      return NULL;
   }

   default:
      return NULL;
   }
}

/* A shuffle whose index is the same in all lanes of each half reads with two
 * wave-uniform movs. Decide it at compile time when the index is
 * wave-uniform and at run time otherwise, keeping the generic shuffle as the
 * fallback.
 */
static void
opt_shuffle(nir_builder *b, struct half_shuffle *entry)
{
   nir_intrinsic_instr *shuffle = entry->shuffle;
   nir_def *x = shuffle->src[0].ssa;
   nir_def *index = entry->index;

   b->cursor = nir_before_instr(&shuffle->instr);

   nir_def *res;
   if (!index->divergent) {
      res = read_per_half(b, x, index, nir_ior_imm(b, index, HALF_SIZE));
   } else {
      nir_def *first_lower, *first_upper;
      first_lanes(b, &first_lower, &first_upper);
      nir_def *index_lower = nir_read_invocation(b, index, first_lower);
      nir_def *index_upper = nir_read_invocation(b, index, first_upper);
      nir_def *same = nir_ieq(b, index,
                              nir_bcsel(b, upper_half(b), index_upper,
                                        index_lower));

      nir_push_if(b, nir_vote_all(b, 1, same));
      nir_def *uniform =
         read_per_half(b, x, index_lower,
                       nir_ior_imm(b, index_upper, HALF_SIZE));
      nir_push_else(b, NULL);
      nir_def *generic = nir_shuffle(b, x, shuffle->src[1].ssa);
      nir_pop_if(b, NULL);
      res = nir_if_phi(b, uniform, generic);
   }

   nir_def_replace(&shuffle->def, res);
}

static bool
is_shuffle(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
      return true;
   default:
      return false;
   }
}

static void
collect(nir_function_impl *impl, struct util_dynarray *list, bool shuffles)
{
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (is_shuffle(intr->intrinsic) == shuffles)
            util_dynarray_append(list, intr);
      }
   }
}

static bool
lower_impl(nir_function_impl *impl)
{
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   struct util_dynarray list;
   util_dynarray_init(&list, NULL);

   collect(impl, &list, false);
   util_dynarray_foreach (&list, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      b.cursor = nir_before_instr(&intr->instr);
      nir_def *res = lower_op(&b, intr);
      if (res) {
         nir_def_replace(&intr->def, res);
         progress = true;
      }
   }

   struct util_dynarray shuffles;
   util_dynarray_init(&shuffles, NULL);

   util_dynarray_clear(&list);
   collect(impl, &list, true);
   util_dynarray_foreach (&list, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      b.cursor = nir_before_instr(&intr->instr);
      nir_def *res = lower_shuffle(&b, intr, &shuffles, &progress);
      if (res) {
         nir_def_replace(&intr->def, res);
         progress = true;
      }
   }
   util_dynarray_fini(&list);

   if (util_dynarray_num_elements(&shuffles, struct half_shuffle) > 0) {
      nir_progress(true, impl, nir_metadata_none);
      nir_metadata_require(impl, nir_metadata_divergence);
      util_dynarray_foreach (&shuffles, struct half_shuffle, entry)
         opt_shuffle(&b, entry);
   }
   util_dynarray_fini(&shuffles);

   return nir_progress(progress, impl, nir_metadata_none);
}

bool
ir3_nir_lower_half_subgroups(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader)
      progress |= lower_impl(impl);

   /* The shader now describes the whole wave. Range analysis bounds the lane
    * index and the subgroup size by these, so leaving them at the API size
    * would let it drop the masks that pick the half.
    */
   shader->info.api_subgroup_size = 2 * HALF_SIZE;
   shader->info.min_subgroup_size = 2 * HALF_SIZE;
   shader->info.max_subgroup_size = 2 * HALF_SIZE;

   return progress;
}
