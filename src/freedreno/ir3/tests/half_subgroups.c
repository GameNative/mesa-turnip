/*
 * SPDX-License-Identifier: MIT
 */

/* Compiles a compute shader with half-wave subgroups for A830 and checks the
 * NIR that ir3 produces: full reductions and scans run twice over the whole
 * wave, never under control flow that depends on the lane half, each on the
 * value of one half with the other half set to the identity, and
 * broadcast-first and shuffle read with wave-uniform indices. Part of the
 * upper half returns early and one reduction sits in user control flow, as
 * in the device smoke test. The whole variant is then compiled to make sure
 * the backend accepts it.
 */

#include <stdio.h>
#include <stdlib.h>

#include "compiler/nir/nir_builder.h"
#include "ir3_compiler.h"
#include "ir3_nir.h"
#include "ir3_shader.h"

static int failures;

#define CHECK(cond, ...)                                                       \
   do {                                                                        \
      if (!(cond)) {                                                           \
         printf("FAIL: " __VA_ARGS__);                                         \
         printf("\n");                                                         \
         failures++;                                                           \
      }                                                                        \
   } while (0)

static nir_shader *
build_shader(struct ir3_compiler *compiler, bool quads)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, ir3_get_compiler_options(compiler), "half");
   b.shader->info.workgroup_size[0] = quads ? 8 : 64;
   b.shader->info.workgroup_size[1] = quads ? 8 : 1;
   b.shader->info.workgroup_size[2] = 1;
   if (quads)
      b.shader->info.derivative_group = DERIVATIVE_GROUP_QUADS;
   /* As the Vulkan runtime sets them for requiredSubgroupSize = 32. */
   b.shader->info.api_subgroup_size = 32;
   b.shader->info.min_subgroup_size = 32;
   b.shader->info.max_subgroup_size = 32;

   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *dead = nir_iand(&b, nir_uge_imm(&b, x, 32),
                            nir_ieq_imm(&b, nir_umod_imm(&b, x, 3), 0));
   nir_push_if(&b, nir_inot(&b, dead));
   nir_def *id = nir_iand_imm(
      &b, nir_iadd_imm(&b, nir_load_subgroup_invocation(&b), 1), 31);

   nir_def *vals[] = {
      nir_reduce(&b, x, .reduction_op = nir_op_iadd),
      nir_exclusive_scan(&b, x, .reduction_op = nir_op_iadd),
      nir_inclusive_scan(&b, x, .reduction_op = nir_op_iadd),
      nir_read_first_invocation(&b, x),
      nir_shuffle(&b, x, id),
      nir_read_invocation(&b, x, nir_imm_int(&b, 3)),
      nir_load_subgroup_invocation(&b),
      NULL,
   };

   nir_push_if(&b, nir_ult_imm(&b, nir_load_subgroup_invocation(&b), 16));
   nir_def *then_val = nir_reduce(&b, x,
                                  .reduction_op = nir_op_iadd);
   nir_push_else(&b, NULL);
   nir_def *else_val = nir_reduce(&b, nir_iadd_imm(&b, x, 2),
                                  .reduction_op = nir_op_iadd);
   nir_pop_if(&b, NULL);
   vals[ARRAY_SIZE(vals) - 1] = nir_if_phi(&b, then_val, else_val);

   nir_def *base = nir_iadd(
      &b, nir_imm_int64(&b, 0x100000),
      nir_u2u64(&b, nir_imul_imm(&b, x, 4 * ARRAY_SIZE(vals))));
   for (unsigned i = 0; i < ARRAY_SIZE(vals); i++) {
      nir_store_global(&b, vals[i], nir_iadd_imm(&b, base, 4 * i),
                       .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   return b.shader;
}

static bool
is_lane_half_test(nir_def *cond)
{
   /* ine(iand(lane, 32), 0) */
   nir_alu_instr *ne = nir_def_as_alu_or_null(cond);
   if (!ne || ne->op != nir_op_ine)
      return false;
   nir_alu_instr *and = nir_def_as_alu_or_null(ne->src[0].src.ssa);
   if (!and || and->op != nir_op_iand)
      return false;

   for (unsigned i = 0; i < 2; i++) {
      if (!nir_src_is_const(and->src[i].src) ||
          nir_src_as_uint(and->src[i].src) != 32)
         continue;
      nir_def *lane = and->src[1 - i].src.ssa;
      nir_instr *instr = nir_def_instr(lane);
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         return op == nir_intrinsic_load_subgroup_invocation;
      }
      /* In compute the lane is the local index (or the x id of a 1D
       * workgroup) masked to the wave size.
       */
      nir_alu_instr *mask = nir_def_as_alu_or_null(lane);
      if (!mask || mask->op != nir_op_iand)
         return false;
      for (unsigned j = 0; j < 2; j++) {
         nir_instr *s = nir_def_instr(mask->src[j].src.ssa);
         if (s->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(s)->intrinsic;
         if (op == nir_intrinsic_load_local_invocation_index ||
             op == nir_intrinsic_load_local_invocation_id)
            return true;
      }
   }
   return false;
}

static void
check_per_half(nir_shader *s, nir_intrinsic_op op, const char *name,
               unsigned expected)
{
   unsigned count = 0;
   nir_foreach_function_impl (impl, s) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic != op)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            count++;

            for (nir_cf_node *n = block->cf_node.parent; n; n = n->parent) {
               if (n->type == nir_cf_node_if)
                  CHECK(!is_lane_half_test(nir_cf_node_as_if(n)->condition.ssa),
                        "%s under an if on the lane half", name);
            }

            nir_alu_instr *sel = nir_def_as_alu_or_null(intr->src[0].ssa);
            CHECK(sel && sel->op == nir_op_bcsel &&
                     is_lane_half_test(sel->src[0].src.ssa),
                  "%s source is not selected by the lane half", name);
         }
      }
   }
   CHECK(count == expected, "%s: expected %u, found %u", name, expected,
         count);
   printf("%s: %u, none under lane-half control flow, each on one half\n",
          name, count);
}

static void
check_reads(nir_shader *s)
{
   unsigned reads = 0, divergent = 0;
   nir_foreach_function_impl (impl, s) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            CHECK(intr->intrinsic != nir_intrinsic_read_first_invocation,
                  "read_first_invocation left");
            if (intr->intrinsic != nir_intrinsic_read_invocation)
               continue;
            reads++;
            divergent += intr->src[1].ssa->divergent;
         }
      }
   }
   CHECK(reads >= 6, "expected reads per half, found %u", reads);
   CHECK(divergent == 0, "%u reads with a divergent index", divergent);
   printf("read_invocation: %u, all with wave-uniform indices\n", reads);
}

int
main(int argc, char **argv)
{
   /* Always compile, a cached variant skips the NIR checked here. */
   setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);
   glsl_type_singleton_init_or_ref();

   struct fd_dev_id dev_id = { .chip_id = 0x44050001 };
   const struct fd_dev_info *info = fd_dev_info_raw(&dev_id);
   if (!info) {
      printf("no device info\n");
      return 1;
   }

   struct ir3_compiler *compiler = ir3_compiler_create(
      NULL, &dev_id, info, &(struct ir3_compiler_options){});

   for (unsigned quads = 0; quads < 2; quads++) {
      printf("%s layout:\n", quads ? "quad" : "linear");
      nir_shader *nir = build_shader(compiler, quads);
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
      ir3_finalize_nir(compiler, &(struct ir3_shader_nir_options){}, nir);

      struct ir3_shader_options options = {
         .api_wavesize = IR3_HALF_OF_SINGLE,
         .real_wavesize = IR3_SINGLE_ONLY,
      };
      struct ir3_shader *shader =
         ir3_shader_from_nir(compiler, nir, &options);

      struct ir3_shader_key key = {};
      struct ir3_shader_variant *v =
         ir3_shader_create_variant(shader, &key, false);
      CHECK(v != NULL, "variant did not compile");

      nir_divergence_analysis(shader->nir);
      if (argc > 1)
         nir_print_shader(shader->nir, stdout);

      check_per_half(shader->nir, nir_intrinsic_reduce, "reduce", 6);
      check_per_half(shader->nir, nir_intrinsic_exclusive_scan,
                     "exclusive_scan", 2);
      check_per_half(shader->nir, nir_intrinsic_inclusive_scan,
                     "inclusive_scan", 2);
      check_reads(shader->nir);
      CHECK(shader->nir->info.max_subgroup_size == 64,
            "max subgroup size %u after lowering",
            shader->nir->info.max_subgroup_size);

      ir3_shader_destroy(shader);
   }
   ir3_compiler_destroy(compiler);
   glsl_type_singleton_decref();

   printf("%s\n", failures ? "FAIL" : "PASS");
   return failures ? 1 : 0;
}
