/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "radv_shader.h"
#include "ac_xclipse_log.h"
#include "meta/radv_meta.h"
#include "radv_logcat.h"
#include "nir/nir.h"
#include "nir/nir_builder.h"
#include "nir/nir_xfb_info.h"
#include "nir/radv_meta_nir.h"
#include "nir/radv_nir.h"

#if DETECT_OS_ANDROID
#include <android/log.h>
#include <sys/system_properties.h>
/* Field diagnostics must use the Android log: Eden captures nothing from stderr. */
#define radv_xclipse_ext_log(...) AC_XCLIPSE_LOGP(ANDROID_LOG_INFO, "RADV_EXT", __VA_ARGS__)
#else
#define radv_xclipse_ext_log(...) fprintf(stderr, __VA_ARGS__)
#endif
#include "spirv/nir_spirv.h"
#include "tools/radv_debug_hang.h"
#include "tools/radv_debug_nir.h"
#include "util/memstream.h"
#include "util/mesa-blake3.h"
#include "util/streaming-load-memcpy.h"
#include "util/u_atomic.h"
#include "ac_shader_util.h"
#include "radv_cs.h"
#include "radv_entrypoints.h"
#include "radv_nir_to_llvm.h"
#include "radv_sdma.h"
#include "radv_shader_args.h"

#include "ac_binary.h"
#include "ac_nir.h"
#if defined(USE_LIBELF)
#include "ac_rtld.h"
#endif
#include "aco_interface.h"
#include "sid.h"
#include "vk_debug_report.h"
#include "vk_nir.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_nir_lower_descriptor_heaps.h"
#include "vk_sampler.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "vk_ycbcr_conversion.h"

#include "nir/radv_nir_rt_stage_functions.h"
#include "aco_shader_info.h"
#include "radv_aco_shader_info.h"
#if AMD_LLVM_AVAILABLE
#include "ac_llvm_util.h"
#endif

static void
get_nir_options_for_stage(struct radv_compiler_info *compiler_info, mesa_shader_stage stage)
{
   nir_shader_compiler_options *options = &compiler_info->nir_options[stage];
   const bool split_fma = (stage <= MESA_SHADER_GEOMETRY || stage == MESA_SHADER_MESH) && compiler_info->key.split_fma;

   ac_nir_set_options(compiler_info->ac, compiler_info->key.use_llvm, options);

   if (split_fma) {
      if (options->float_mul_add16 & nir_float_muladd_support_has_ffma)
         options->float_mul_add16 |= nir_float_muladd_support_prefers_split;
      options->float_mul_add32 |= nir_float_muladd_support_prefers_split;
      options->float_mul_add64 |= nir_float_muladd_support_prefers_split;
   }
   options->max_unroll_iterations = 32;
   options->max_unroll_iterations_aggressive = 128;
   /* Xclipse 530: every taken loop branch costs about as much as two dependent FMAs, so a loop with a
    * small body runs far below the ALU rate (perfax cs_calu, 256 iterations of 2 dependent FMAs:
    * 2.33 ms, the same loop written 4 times per iteration 1.67 ms, vendor 1.68 ms). The vendor's
    * compiler unrolls such loops; unroll the ones with an exact trip count by 2, 4 or 8. The 940 is
    * the same (cs_calu 0.537 -> 0.458 ms, vendor 0.447), and so is the 950 (0.522 -> 0.371, 0.394). The 920
    * runs both forms at the same speed (1.11 / 1.10 ms). RADV_XCLIPSE_UNROLL=<max cost> overrides,
    * 0 turns it off. */
   {
      static int unroll_cost = -2;
      if (unroll_cost == -2) {
         const char *e = getenv("RADV_XCLIPSE_UNROLL");
         unroll_cost = e && e[0] ? atoi(e) : -1;
      }
      options->loop_unroll_factor_max_cost =
         unroll_cost >= 0 ? unroll_cost : (compiler_info->hw.unroll_loops ? 64 : 0);
   }
   options->lower_doubles_options = nir_lower_drcp | nir_lower_dsqrt | nir_lower_drsq | nir_lower_ddiv;
   options->frag_coord_form = nir_frag_coord_xy_z_w_separate | nir_frag_coord_use_w_rcp;
   options->io_options |= nir_io_mediump_is_32bit | nir_io_radv_intrinsic_component_workaround;
   options->varying_expression_max_cost = ac_nir_varying_expression_max_cost;
}

void
radv_get_nir_options(struct radv_compiler_info *compiler_info)
{
   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_VULKAN_SHADER_STAGES; stage++)
      get_nir_options_for_stage(compiler_info, stage);
}

static uint8_t
vectorize_vec2_16bit(const nir_instr *instr, const void *_)
{
   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_f2e4m3fn:
   case nir_op_f2e4m3fn_sat:
   case nir_op_f2e4m3fn_satfn:
   case nir_op_f2e5m2:
   case nir_op_f2e5m2_sat:
   case nir_op_e4m3fn2f:
   case nir_op_e5m22f:
      return 2;
   default:
      break;
   }

   const unsigned bit_size = alu->def.bit_size;
   /* data: the shader's compiler options; vectorize_vec2_16bit is off where packed math is slow. */
   const nir_shader_compiler_options *options = _;
   if (bit_size == 16 && options && !options->vectorize_vec2_16bit)
      return 1;
   if (bit_size == 16)
      return 2;
   /* Keep 16 -> 32 conversions at the width of their 16-bit source: scalarized, they hide
    * f2fmp(f2f32(a@16)) behind a vec of scalars, the fold misses, and the late mediump rules
    * then move whole RelaxedPrecision chains back to 32 bits. */
   if (bit_size == 32 && nir_op_infos[alu->op].num_inputs == 1 && nir_src_bit_size(alu->src[0].src) == 16)
      return 2;
   else if (bit_size == 8)
      return 4;
   else
      return 1;
}

bool
radv_is_traversal_shader(nir_shader *nir)
{
   return nir && nir->info.stage == MESA_SHADER_INTERSECTION && nir->info.internal;
}

static bool
is_meta_shader(nir_shader *nir)
{
   /* The built-in traversal shader is marked as "internal", to distinguish
    * it from intersection shaders even though both share the INTERSECTION
    * shader stage. It is not a meta shader, though, so special-case it here.
    */
   if (radv_is_traversal_shader(nir))
      return false;
   return nir && nir->info.internal;
}

static uint64_t
radv_dump_flag_for_stage(const mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      return RADV_DEBUG_DUMP_VS;
   case MESA_SHADER_TESS_CTRL:
      return RADV_DEBUG_DUMP_TCS;
   case MESA_SHADER_TESS_EVAL:
      return RADV_DEBUG_DUMP_TES;
   case MESA_SHADER_GEOMETRY:
      return RADV_DEBUG_DUMP_GS;
   case MESA_SHADER_FRAGMENT:
      return RADV_DEBUG_DUMP_PS;
   case MESA_SHADER_TASK:
      return RADV_DEBUG_DUMP_TASK;
   case MESA_SHADER_MESH:
      return RADV_DEBUG_DUMP_MESH;
   default:
      return RADV_DEBUG_DUMP_CS;
   }
}

bool
radv_can_dump_shader(const struct radv_compiler_info *compiler_info, nir_shader *nir)
{
   if (is_meta_shader(nir) && nir->info.stage != MESA_SHADER_INTERSECTION)
      return compiler_info->debug.dump_meta_shaders;

   if (!nir)
      return false;

   return compiler_info->debug.dump_shaders & mesa_to_vk_shader_stage(nir->info.stage);
}

bool
radv_can_dump_shader_stats(const struct radv_compiler_info *compiler_info, nir_shader *nir)
{
   /* Only dump non-meta shader stats. */
   return compiler_info->debug.dump_shader_stats && !is_meta_shader(nir);
}

/* Whether the shader still has local variables, which later rounds may turn into SSA values once
 * the loops that index them are unrolled.
 */
static bool
radv_has_local_vars(struct nir_shader *shader)
{
   NIR_PASS(_, shader, nir_remove_dead_variables, nir_var_function_temp, NULL);

   nir_foreach_function_impl (impl, shader) {
      if (!exec_list_is_empty(&impl->locals))
         return true;
   }
   return false;
}

/* Whether there are derefs of anything but descriptors. */
static bool
radv_has_memory_derefs(struct nir_shader *shader)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_deref &&
                !nir_deref_mode_must_be(nir_instr_as_deref(instr), nir_var_uniform | nir_var_image))
               return true;
         }
      }
   }
   return false;
}

/* How far radv_optimize_nir_impl() goes. */
enum radv_optimize_rounds {
   RADV_OPTIMIZE_ONCE,
   RADV_OPTIMIZE_PARTIAL, /* two rounds, more while there are local variables or ifs and loops change */
   RADV_OPTIMIZE_FULL,
};

static void
radv_optimize_nir_impl(struct nir_shader *shader, enum radv_optimize_rounds rounds)
{
   unsigned round = 0;
   bool progress, cf_progress;

   NIR_PASS(_, shader, nir_lower_alu_width, vectorize_vec2_16bit, shader->options);
   NIR_PASS(_, shader, nir_opt_fp_math_ctrl);

   /* No pass in the loop creates derefs, so without any there is nothing to do for these. */
   const bool has_memory_derefs = radv_has_memory_derefs(shader);

   struct set *skip = _mesa_pointer_set_create(NULL);
   do {
      progress = false;
      cf_progress = false;

      if (has_memory_derefs) {
         NIR_LOOP_PASS(progress, skip, shader, nir_split_array_vars, nir_var_function_temp);
         NIR_LOOP_PASS(progress, skip, shader, nir_shrink_vec_array_vars, nir_var_function_temp | nir_var_mem_shared);
         NIR_LOOP_PASS(progress, skip, shader, nir_opt_copy_prop_vars);
         NIR_LOOP_PASS(progress, skip, shader, nir_opt_dead_write_vars);
      }

      NIR_LOOP_PASS(_, skip, shader, nir_lower_phis_to_scalar, ac_nir_lower_phis_to_scalar_cb, NULL);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_copy_prop);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_remove_phis);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_dce);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_dead_cf);
      bool opt_loop_progress = false;
      NIR_LOOP_PASS_NOT_IDEMPOTENT(opt_loop_progress, skip, shader, nir_opt_loop);
      if (opt_loop_progress) {
         progress = true;
         NIR_LOOP_PASS(progress, skip, shader, nir_opt_copy_prop);
         NIR_LOOP_PASS(progress, skip, shader, nir_opt_remove_phis);
         NIR_LOOP_PASS(progress, skip, shader, nir_opt_dce);
      }
      NIR_LOOP_PASS_NOT_IDEMPOTENT(cf_progress, skip, shader, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      progress |= cf_progress;
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_cse);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_uub, &(nir_opt_uub_options){0});

      nir_opt_peephole_select_options peephole_select_options = {
         .limit = 8,
         .indirect_load_ok = true,
         .expensive_alu_ok = true,
         .discard_ok = true,
      };
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_peephole_select, &peephole_select_options);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_constant_folding);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_intrinsics);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, shader, nir_opt_algebraic);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_phi_to_bool);
      NIR_LOOP_PASS(progress, skip, shader, nir_opt_phi_precision);

      NIR_LOOP_PASS(progress, skip, shader, nir_opt_undef);

      if (shader->options->max_unroll_iterations) {
         bool unroll_progess = false;
         NIR_LOOP_PASS_NOT_IDEMPOTENT(unroll_progess, skip, shader, nir_opt_loop_unroll);
         /* Loop unrolling can add trivial phis for constants defined in the loop,
          * which can break all kinds of validation if they aren't removed immediately.
          */
         if (unroll_progess) {
            progress = cf_progress = true;
            NIR_LOOP_PASS(progress, skip, shader, nir_opt_remove_phis);
         }
      }
      round++;
   } while (progress && rounds != RADV_OPTIMIZE_ONCE &&
            (rounds == RADV_OPTIMIZE_FULL || round < 2 || cf_progress || radv_has_local_vars(shader)));
   _mesa_set_destroy(skip, NULL);

   NIR_PASS(progress, shader, nir_opt_shrink_vectors, true);
   NIR_PASS(progress, shader, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_in | nir_var_shader_out | nir_var_mem_shared, NULL);

   if (shader->info.stage == MESA_SHADER_FRAGMENT && shader->info.fs.uses_discard)
      NIR_PASS(progress, shader, nir_opt_move_discards_to_top);

   NIR_PASS(progress, shader, nir_opt_move, nir_move_load_ubo);

   /* radv_get_rt_shader_entrypoint returns the entrypoint for non-RT shaders too. */
   nir_function_impl *entrypoint = radv_get_rt_shader_entrypoint(shader);
   nir_shader_gather_info(shader, entrypoint);
}

/* Rebuilds the shader so that its instructions are next to each other in memory, in program order.
 *
 * Optimizing leaves them scattered between the ones it removed, and nearly all compile time is spent
 * walking over all instructions of the shader, a few hundred times.
 */
void
radv_compact_nir(struct nir_shader *shader)
{
   nir_shader_replace(shader, nir_shader_clone(ralloc_parent(shader), shader));
}

void
radv_optimize_nir(struct nir_shader *shader, bool optimize_conservatively)
{
   radv_optimize_nir_impl(shader, optimize_conservatively ? RADV_OPTIMIZE_ONCE : RADV_OPTIMIZE_FULL);
}

void
radv_optimize_nir_algebraic_early(nir_shader *nir)
{
   bool progress = true;
   bool had_opt_fp_math_ctrl = false;
   struct set *skip = _mesa_pointer_set_create(NULL);
   while (progress) {
      progress = false;
      NIR_LOOP_PASS(_, skip, nir, nir_opt_copy_prop);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_dce);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_constant_folding);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_cse);

      nir_opt_peephole_select_options peephole_select_options = {
         .limit = 8,
         .indirect_load_ok = true,
         .expensive_alu_ok = true,
         .discard_ok = true,
      };
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_peephole_select, &peephole_select_options);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_undef);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_phi_to_bool);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_generate_bfi);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_remove_phis);
      NIR_LOOP_PASS(progress, skip, nir, nir_opt_dead_cf);
      NIR_LOOP_PASS_NOT_IDEMPOTENT(progress, skip, nir, nir_opt_algebraic);

      if (!had_opt_fp_math_ctrl) {
         NIR_LOOP_PASS(progress, skip, nir, nir_opt_fp_math_ctrl);
         had_opt_fp_math_ctrl = true;
      }
   }
   _mesa_set_destroy(skip, NULL);
}

void
radv_optimize_nir_algebraic_late(nir_shader *nir)
{
   /* Invariant position doesn't cover generic VS outputs used
    * to compute position in later stages.
    */
   if (nir->info.stage != MESA_SHADER_VERTEX || nir->info.next_stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_opt_reassociate_for_fma);

   /* Do late algebraic optimization to turn add(a,
    * neg(b)) back into subs, then the mandatory cleanup
    * after algebraic.  Note that it may produce fnegs,
    * and if so then we need to keep running to squash
    * fneg(fneg(a)).
    */
   bool more_late_algebraic = true;
   struct set *skip = _mesa_pointer_set_create(NULL);
   while (more_late_algebraic) {
      more_late_algebraic = false;
      NIR_LOOP_PASS_NOT_IDEMPOTENT(more_late_algebraic, skip, nir, nir_opt_algebraic_late);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_constant_folding);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_copy_prop);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_dce);
      NIR_LOOP_PASS(_, skip, nir, nir_opt_cse);
   }
   _mesa_set_destroy(skip, NULL);

   NIR_PASS(_, nir, nir_opt_uadd_carry, 32 | 64);
}

void
radv_optimize_nir_algebraic(nir_shader *nir, bool opt_offsets, bool opt_mqsad, enum amd_gfx_level gfx_level)
{
   radv_optimize_nir_algebraic_early(nir);

   if (opt_offsets) {
      const nir_opt_offsets_options offset_options = {
         .uniform_max = 0,
         .buffer_max = ~0,
         .shared_max = UINT16_MAX,
         .shared_atomic_max = UINT16_MAX,
         .allow_offset_wrap_cb = ac_nir_allow_offset_wrap_cb,
         .cb_data = &gfx_level,
      };
      NIR_PASS(_, nir, nir_opt_offsets, &offset_options);
   }
   if (opt_mqsad)
      NIR_PASS(_, nir, nir_opt_mqsad);

   radv_optimize_nir_algebraic_late(nir);
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

struct radv_shader_debug_data {
   struct vk_debug_report *debug_report;
   const struct vk_object_base *object;
};

static void
radv_spirv_nir_debug(void *private_data, enum nir_spirv_debug_level level, size_t spirv_offset, const char *message)
{
   struct radv_shader_debug_data *debug_data = private_data;

   static const VkDebugReportFlagsEXT vk_flags[] = {
      [NIR_SPIRV_DEBUG_LEVEL_INFO] = VK_DEBUG_REPORT_INFORMATION_BIT_EXT,
      [NIR_SPIRV_DEBUG_LEVEL_WARNING] = VK_DEBUG_REPORT_WARNING_BIT_EXT,
      [NIR_SPIRV_DEBUG_LEVEL_ERROR] = VK_DEBUG_REPORT_ERROR_BIT_EXT,
   };
   char buffer[256];

   snprintf(buffer, sizeof(buffer), "SPIR-V offset %lu: %s", (unsigned long)spirv_offset, message);

   vk_debug_report(debug_data->debug_report, vk_flags[level], debug_data->object, 0, 0, "radv", buffer);
}

/* Xclipse 530: wave64 runs 32-bit VALU at twice the wave32 rate (RDNA3-style), but buffer and
 * image atomics go faster at wave32. A compute shader whose work is mostly such atomics (at most
 * 16 ALU instructions per atomic, counted statically) is compiled at wave32. */
static bool
radv_xclipse_atomic_bound(nir_shader *nir)
{
   unsigned atomics = 0, alu = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu) {
               alu++;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_deref_atomic:
            case nir_intrinsic_deref_atomic_swap: {
               nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
               if (deref && nir_deref_mode_is_one_of(deref, nir_var_mem_ssbo | nir_var_mem_global))
                  atomics++;
               break;
            }
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap:
            case nir_intrinsic_image_deref_atomic:
            case nir_intrinsic_image_deref_atomic_swap:
               atomics++;
               break;
            default:
               break;
            }
         }
      }
   }
   return atomics && alu <= 16 * atomics;
}

static void
radv_shader_choose_subgroup_size(const struct radv_compiler_info *compiler_info, nir_shader *nir,
                                 const struct radv_shader_stage_key *stage_key, unsigned spirv_version)
{
   VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
      .requiredSubgroupSize = stage_key->subgroup_required_size * 32,
   };

   /* Do not allow for the SPIR-V 1.6 varying subgroup size rules. */
   if (compiler_info->key.no_implicit_varying_subgroup_size)
      spirv_version = 0x10000;

   vk_set_subgroup_size(nir, compiler_info->subgroup_size, compiler_info->min_subgroup_size,
                        compiler_info->max_subgroup_size, spirv_version,
                        rss_info.requiredSubgroupSize ? &rss_info : NULL, stage_key->subgroup_allow_varying,
                        stage_key->subgroup_require_full);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   unsigned wave_size;

   if (nir->info.min_subgroup_size == nir->info.max_subgroup_size) {
      wave_size = nir->info.min_subgroup_size;
   } else if (mesa_shader_stage_uses_workgroup(nir->info.stage)) {
      const unsigned local_size =
         nir->info.workgroup_size[0] * nir->info.workgroup_size[1] * nir->info.workgroup_size[2];

      unsigned default_wave_size;
      if (nir->info.ray_queries)
         default_wave_size = compiler_info->key.rt_wave_size;
      else if (nir->info.stage == MESA_SHADER_MESH)
         default_wave_size = compiler_info->key.ge_wave_size;
      else
         default_wave_size = compiler_info->key.cs_wave_size;

      /* Games don't always request full subgroups when they should, which can cause bugs if cswave32
       * is enabled. Furthermore, if cooperative matrices or subgroup info are used, we can't transparently change
       * the subgroup size.
       */
      const bool require_full_subgroups =
         (default_wave_size == 32 &&
          (nir->info.uses_wide_subgroup_intrinsics ||
           (nir->info.stage == MESA_SHADER_COMPUTE && nir->info.cs.has_cooperative_matrix)) &&
          local_size % RADV_SUBGROUP_SIZE == 0);

      /* Use wave32 for small workgroups. */
      if (local_size <= 32)
         wave_size = 32;
      else if (require_full_subgroups)
         wave_size = 64;
      else if (default_wave_size == 64 && compiler_info->key.xclipse_cs_atomic_w32 &&
               nir->info.stage == MESA_SHADER_COMPUTE && !nir->info.uses_wide_subgroup_intrinsics &&
               !nir->info.cs.has_cooperative_matrix && radv_xclipse_atomic_bound(nir))
         wave_size = 32;
      else
         wave_size = default_wave_size;
   } else if (nir->info.stage == MESA_SHADER_GEOMETRY &&
              (compiler_info->ac->gfx_level >= GFX10 && compiler_info->ac->gfx_level <= GFX10_3)) {
      /* Legacy GS doesn't support wave32. */
      wave_size = 64;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      if (nir->info.ray_queries)
         wave_size = compiler_info->key.rt_wave_size;
      else
         wave_size = compiler_info->key.ps_wave_size;
   } else if (mesa_shader_stage_is_rt(nir->info.stage)) {
      wave_size = compiler_info->key.rt_wave_size;
   } else {
      wave_size = compiler_info->key.ge_wave_size;
   }

   if (nir->info.api_subgroup_size == 0) {
      /* Report real wave_size for allow_varying. */
      nir->info.api_subgroup_size = wave_size;
   }

   nir->info.max_subgroup_size = wave_size;

   /* We might still decide to use ngg later. */
   if (nir->info.stage == MESA_SHADER_GEOMETRY)
      nir->info.min_subgroup_size = compiler_info->key.ge_wave_size;
   else
      nir->info.min_subgroup_size = wave_size;
}

struct radv_lower_ycbcr_state {
   const struct radv_shader_layout *layout;
   const struct vk_sampler_state_array *embedded_samplers;
};

static const struct vk_ycbcr_conversion_state *
ycbcr_conversion_lookup(const void *data, uint32_t set, uint32_t binding, uint32_t array_index)
{
   const struct radv_lower_ycbcr_state *state = data;

   if (set == VK_NIR_YCBCR_SET_IMMUTABLE_SAMPLERS) {
      const struct vk_sampler_state_array *embedded_samplers = state->embedded_samplers;
      assert(binding < embedded_samplers->sampler_count);
      return &embedded_samplers->samplers[binding].ycbcr_conversion;
   } else {

      const struct radv_descriptor_set_layout *set_layout = state->layout->set[set].layout;
      const struct vk_ycbcr_conversion_state *ycbcr_samplers = radv_immutable_ycbcr_samplers(set_layout, binding);

      if (!ycbcr_samplers)
         return NULL;

      return ycbcr_samplers + array_index;
   }
}

/* Software fp64 for the Xclipse 920.
 *
 * Every f64 VALU instruction hangs the wave on this chip (probe/gfx/f64ops: v_cvt_f64_f32,
 * v_add/mul/fma_f64, v_cmp_*_f64, floor/fract/trunc/rndne, conversions, in wave32 and wave64;
 * dEQP-VK.compute.pipeline.basic.float64_isnan_isinf hit the same reset), which is why the
 * vendor driver hides shaderFloat64. Doubles stay in 64-bit integer registers and the math runs
 * on the integer ALU through src/compiler/glsl/float64.glsl (add, mul, div and sqrt correctly
 * rounded). What needs no DP instruction stays in hardware: abs/neg are bit ops, and loads,
 * stores, moves, selects and phis are plain 64-bit data.
 */
#include "float64_spv.h"
#include "nir/nir_softfloat.h"

static nir_shader *
radv_get_softfp64_library(const struct radv_compiler_info *compiler_info)
{
   struct radv_softfp64 *s = compiler_info->softfp64;

   simple_mtx_lock(&s->lock);
   if (!s->nir) {
      const struct spirv_capabilities caps = {
         .Addresses = true,
         .Float64 = true,
         .Int8 = true,
         .Int16 = true,
         .Int64 = true,
         .Shader = true,
      };
      const struct spirv_to_nir_options spirv_options = {
         .capabilities = &caps,
         .environment = NIR_SPIRV_VULKAN,
         .create_library = true,
      };
      nir_shader *nir = spirv_to_nir(float64_spv_source, ARRAY_SIZE(float64_spv_source), NULL, MESA_SHADER_COMPUTE,
                                     "main", &spirv_options, &compiler_info->nir_options[MESA_SHADER_COMPUTE]);
      if (nir) {
         NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
         NIR_PASS(_, nir, nir_lower_returns);
         NIR_PASS(_, nir, nir_inline_functions);
         NIR_PASS(_, nir, nir_opt_deref);
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
         nir_sweep(nir);
      }
      s->nir = nir;
   }
   simple_mtx_unlock(&s->lock);

   return s->nir;
}

/* True for an ALU instruction that reads or writes a 64-bit float. */
static bool
radv_alu_is_fp64(const nir_alu_instr *alu)
{
   const nir_op_info *info = &nir_op_infos[alu->op];

   if (nir_alu_type_get_base_type(info->output_type) == nir_type_float && alu->def.bit_size == 64)
      return true;
   for (unsigned i = 0; i < info->num_inputs; i++) {
      if (nir_alu_type_get_base_type(info->input_types[i]) == nir_type_float &&
          nir_src_bit_size(alu->src[i].src) == 64)
         return true;
   }
   return false;
}

static bool
radv_instr_is_fp64_alu(const nir_instr *instr, const void *data)
{
   return instr->type == nir_instr_type_alu && radv_alu_is_fp64(nir_instr_as_alu(instr));
}

static bool
radv_shader_has_fp64(nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (radv_instr_is_fp64_alu(instr, NULL))
               return true;
         }
      }
   }
   return false;
}

/* 2^e as a double, for e in [-1022, 1023]. */
static nir_def *
radv_soft_fp64_exp2i(nir_builder *b, nir_def *e)
{
   return nir_pack_64_2x32_split(b, nir_imm_int(b, 0), nir_ishl_imm(b, nir_iadd_imm(b, e, 1023), 20));
}

/* Replaces alu with an inlined call to the float64.glsl function name (mangled: SPIR-V name). */
static nir_def *
radv_soft_fp64_call_type(nir_builder *b, nir_alu_instr *alu, nir_shader *lib, const char *name, const char *mangled,
                         const struct glsl_type *type)
{
   nir_function *func = nir_shader_get_function_for_name(lib, name);
   if (!func)
      func = nir_shader_get_function_for_name(lib, mangled);
   if (!func || !func->impl)
      return NULL;
   return nir_lower_softfloat_func(b, alu, func, type);
}

static nir_def *
radv_soft_fp64_call(nir_builder *b, nir_alu_instr *alu, nir_shader *lib, const char *name, const char *mangled)
{
   return radv_soft_fp64_call_type(b, alu, lib, name, mangled, glsl_uint64_t_type());
}

/* Rewrites the f64 ops float64.glsl has no function for into ops it has. Runs on scalar code. */
/* nir_opt_algebraic turns a / b into a * rcp(b) (lower_fdiv); for software fp64 that is two
 * roundings. Undo it so the division stays correctly rounded. */
static bool
radv_soft_fp64_refuse_div(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_fmul || alu->def.bit_size != 64)
      return false;

   for (unsigned i = 0; i < 2; i++) {
      if (nir_def_instr_type(alu->src[i].src.ssa) != nir_instr_type_alu)
         continue;
      nir_alu_instr *rcp = nir_def_as_alu(alu->src[i].src.ssa);
      if (rcp->op != nir_op_frcp)
         continue;

      b->cursor = nir_before_instr(&alu->instr);
      b->fp_math_ctrl = alu->fp_math_ctrl;
      nir_def *num = nir_mov_alu(b, alu->src[1 - i], alu->def.num_components);
      nir_alu_src den_src = rcp->src[0];
      for (unsigned c = 0; c < alu->def.num_components; c++)
         den_src.swizzle[c] = rcp->src[0].swizzle[alu->src[i].swizzle[c]];
      nir_def *den = nir_mov_alu(b, den_src, alu->def.num_components);
      nir_def_replace(&alu->def, nir_fdiv(b, num, den));
      return true;
   }
   return false;
}

static nir_def *
radv_soft_fp64_prelower(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return NULL;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_shader *lib = data;

   if (!radv_alu_is_fp64(alu) && alu->op != nir_op_f2f64 && alu->op != nir_op_i2f64 && alu->op != nir_op_u2f64)
      return NULL;

   const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
   const unsigned src_bits = num_inputs ? nir_src_bit_size(alu->src[0].src) : 0;
   const unsigned dst_bits = alu->def.bit_size;

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;

   nir_def *src[3] = {NULL};
   for (unsigned i = 0; i < MIN2(num_inputs, 3); i++)
      src[i] = nir_mov_alu(b, alu->src[i], 1);

   nir_def *res = NULL;
   switch (alu->op) {
   /* Correctly rounded in float64.glsl; the Newton expansions are not, and get NaN, inf and
    * denormals wrong unless the float controls ask for them. */
   case nir_op_fdiv:
      res = radv_soft_fp64_call(b, alu, lib, "__fdiv64", "__fdiv64(u641;u641;");
      break;
   case nir_op_fsqrt:
      res = radv_soft_fp64_call(b, alu, lib, "__fsqrt64", "__fsqrt64(u641;");
      break;
   case nir_op_frcp:
      res = nir_fdiv(b, nir_imm_double(b, 1.0), src[0]);
      break;
   case nir_op_frsq:
      /* rsq(-0) = -inf and rsq(+inf) = +0 fall out of 1 / sqrt. */
      res = nir_fdiv(b, nir_imm_double(b, 1.0), nir_fsqrt(b, src[0]));
      break;
   case nir_op_ffma:
      res = radv_soft_fp64_call(b, alu, lib, "__ffma64", "__ffma64(u641;u641;u641;");
      break;
   case nir_op_fsub:
      res = nir_fadd(b, src[0], nir_fneg(b, src[1]));
      break;
   case nir_op_flrp:
      res = nir_fadd(b, src[0], nir_fmul(b, src[2], nir_fadd(b, src[1], nir_fneg(b, src[0]))));
      break;
   case nir_op_fequ:
      res = nir_inot(b, nir_ior(b, nir_flt(b, src[0], src[1]), nir_flt(b, src[1], src[0])));
      break;
   case nir_op_fneo:
      res = nir_ior(b, nir_flt(b, src[0], src[1]), nir_flt(b, src[1], src[0]));
      break;
   case nir_op_fltu:
      res = nir_inot(b, nir_fge(b, src[0], src[1]));
      break;
   case nir_op_fgeu:
      res = nir_inot(b, nir_flt(b, src[0], src[1]));
      break;
   case nir_op_fcanonicalize:
      res = src[0];
      break;
   case nir_op_ldexp: {
      /* Three exact power-of-two multiplies cover the whole exponent range. */
      nir_def *e = nir_imin(b, nir_imax(b, src[1], nir_imm_int(b, -2200)), nir_imm_int(b, 2200));
      nir_def *e1 = nir_imin(b, nir_imax(b, e, nir_imm_int(b, -1022)), nir_imm_int(b, 1023));
      nir_def *r = nir_isub(b, e, e1);
      nir_def *e2 = nir_imin(b, nir_imax(b, r, nir_imm_int(b, -1022)), nir_imm_int(b, 1023));
      nir_def *e3 = nir_isub(b, r, e2);
      res = nir_fmul(b, src[0], radv_soft_fp64_exp2i(b, e1));
      res = nir_fmul(b, res, radv_soft_fp64_exp2i(b, e2));
      res = nir_fmul(b, res, radv_soft_fp64_exp2i(b, e3));
      break;
   }
   case nir_op_f2f16:
   case nir_op_f2f16_rtz:
   case nir_op_f2f16_rtne: {
      if (src_bits != 64)
         return NULL;
      /* Toward zero composes; to nearest goes through round-to-odd to avoid double rounding. */
      const bool rtz = alu->op == nir_op_f2f16_rtz ||
                       (alu->op == nir_op_f2f16 &&
                        nir_is_rounding_mode_rtz(b->shader->info.float_controls_execution_mode, 16));
      nir_def *f32 = radv_soft_fp64_call_type(b, alu, lib, rtz ? "__fp64_to_fp32_rtz" : "__fp64_to_fp32_rto",
                                              rtz ? "__fp64_to_fp32_rtz(u641;" : "__fp64_to_fp32_rto(u641;",
                                              glsl_float_type());
      if (f32)
         res = rtz ? nir_f2f16_rtz(b, f32) : nir_f2f16_rtne(b, f32);
      break;
   }
   case nir_op_f2f32:
      if (src_bits != 64 || !nir_is_rounding_mode_rtz(b->shader->info.float_controls_execution_mode, 32))
         return NULL;
      res = radv_soft_fp64_call_type(b, alu, lib, "__fp64_to_fp32_rtz", "__fp64_to_fp32_rtz(u641;", glsl_float_type());
      break;
   case nir_op_f2f64:
      if (src_bits != 16)
         return NULL;
      res = nir_f2f64(b, nir_f2f32(b, src[0]));
      break;
   case nir_op_i2f64:
      if (src_bits >= 32)
         return NULL;
      res = nir_i2f64(b, nir_i2i32(b, src[0]));
      break;
   case nir_op_u2f64:
      if (src_bits >= 32)
         return NULL;
      res = nir_u2f64(b, nir_u2u32(b, src[0]));
      break;
   case nir_op_f2i8:
   case nir_op_f2i16:
      res = nir_i2iN(b, nir_f2i32(b, src[0]), dst_bits);
      break;
   case nir_op_f2u8:
   case nir_op_f2u16:
      res = nir_u2uN(b, nir_f2u32(b, src[0]), dst_bits);
      break;
   default:
      return NULL;
   }

   if (!res)
      return NULL;
   return res;
}

/* Inlining a library function adds control flow, but nir_function_impl_lower_instructions keeps
 * the control flow metadata when the replacement lands in the same block as the old instruction
 * (it does: both end up after the inlined code). Invalidate it, as nir_lower_doubles does. */
static bool
radv_soft_fp64_prelower_pass(nir_shader *nir, nir_shader *lib)
{
   bool progress = false;
   nir_foreach_function_impl (impl, nir) {
      if (nir_function_impl_lower_instructions(impl, NULL, radv_soft_fp64_prelower, lib)) {
         nir_index_ssa_defs(impl);
         nir_progress(true, impl, nir_metadata_none);
         nir_opt_deref_impl(impl);
         progress = true;
      }
   }
   return progress;
}

/* ACO turns these into v_add_f64 and friends, which hang every Xclipse. */
static bool
radv_is_fp64_reduction(const nir_intrinsic_instr *intr, const void *data)
{
   if (intr->intrinsic != nir_intrinsic_reduce && intr->intrinsic != nir_intrinsic_inclusive_scan &&
       intr->intrinsic != nir_intrinsic_exclusive_scan)
      return false;

   const nir_op op = nir_intrinsic_reduction_op(intr);
   return intr->def.bit_size == 64 &&
          (op == nir_op_fadd || op == nir_op_fmul || op == nir_op_fmin || op == nir_op_fmax);
}

/* min and max reduce as integers: with the magnitude bits of negative numbers inverted, doubles
 * order like signed 64-bit integers. NaN takes the identity, so that any number wins over it. */
static bool
radv_lower_fp64_minmax_reduction(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!radv_is_fp64_reduction(intr, NULL))
      return false;

   const nir_op op = nir_intrinsic_reduction_op(intr);
   if (op != nir_op_fmin && op != nir_op_fmax)
      return false;

   const bool is_min = op == nir_op_fmin;
   const uint64_t inf = 0x7ff0000000000000ull;
   const uint64_t magnitude = 0x7fffffffffffffffull;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *identity = nir_imm_int64(b, is_min ? inf : ~inf);
   nir_def *src = intr->src[0].ssa;
   nir_def *key = nir_ixor(b, src, nir_iand_imm(b, nir_ishr_imm(b, src, 63), magnitude));
   nir_def *is_nan = nir_ult(b, nir_imm_int64(b, inf), nir_iand_imm(b, src, magnitude));
   nir_src_rewrite(&intr->src[0], nir_bcsel(b, is_nan, identity, key));
   nir_intrinsic_set_reduction_op(intr, is_min ? nir_op_imin : nir_op_imax);

   /* The first invocation of an exclusive scan gets the integer identity: bring it to infinity. */
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *clamped = is_min ? nir_imin(b, &intr->def, identity) : nir_imax(b, &intr->def, identity);
   nir_def *res = nir_ixor(b, clamped, nir_iand_imm(b, nir_ishr_imm(b, clamped, 63), magnitude));
   nir_def_rewrite_uses_after_instr(&intr->def, res, nir_def_instr(res));
   return true;
}

/* The value of a lane that holds the result of the neighbouring block of 2^k lanes: the other half
 * of the pair of blocks (reduce), or its lower half (scan). All lanes must be active. */
static nir_def *
radv_fp64_reduction_neighbour(nir_builder *b, nir_def *data, unsigned k, bool scan)
{
   if (k == 5) {
      /* The halves of a wave64. */
      nir_def *lower = nir_read_invocation(b, data, nir_imm_int(b, 31));
      if (scan)
         return lower;
      nir_def *upper = nir_read_invocation(b, data, nir_imm_int(b, 32));
      return nir_bcsel(b, nir_ult_imm(b, nir_load_subgroup_invocation(b), 32), upper, lower);
   }

   /* new lane = ((lane & and) | or) ^ xor */
   const unsigned size = 1u << k;
   const unsigned and_mask = scan ? 0x1f & ~(2 * size - 1) : 0x1f;
   const unsigned or_mask = scan ? size - 1 : 0;
   const unsigned xor_mask = scan ? 0 : size;
   const unsigned swizzle = and_mask | or_mask << 5 | xor_mask << 10;
   return nir_pack_64_2x32_split(
      b, nir_masked_swizzle_amd(b, nir_unpack_64_2x32_split_x(b, data), .swizzle_mask = swizzle, .fetch_inactive = false),
      nir_masked_swizzle_amd(b, nir_unpack_64_2x32_split_y(b, data), .swizzle_mask = swizzle, .fetch_inactive = false));
}

/* Sums and products: a loop that merges pairs of blocks of 1, 2, 4... lanes. Every active lane of a
 * block holds the block's result (reduce) or the result up to itself (scan), so the last active
 * lane of a block always has all of it. The loop keeps this to one copy of the software operation,
 * which radv_lower_soft_fp64 expands afterwards. */
static bool
radv_lower_fp64_sum_reduction(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   if (!radv_is_fp64_reduction(intr, NULL))
      return false;

   const unsigned ballot_bits = *(const unsigned *)cb_data;
   const nir_op op = nir_intrinsic_reduction_op(intr);
   const bool scan = intr->intrinsic != nir_intrinsic_reduce;
   unsigned rounds = util_logbase2(ballot_bits);
   if (!scan && nir_intrinsic_cluster_size(intr))
      rounds = MIN2(rounds, util_logbase2(nir_intrinsic_cluster_size(intr)));

   b->cursor = nir_before_instr(&intr->instr);
   nir_variable *data_var = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "fp64_reduction");
   nir_variable *other_var = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "fp64_reduction_other");
   nir_variable *k_var = nir_local_variable_create(b->impl, glsl_uint_type(), "fp64_reduction_round");

   nir_def *lane = nir_load_subgroup_invocation(b);
   nir_def *active = nir_ballot(b, 1, ballot_bits, nir_imm_true(b));
   nir_def *all = nir_ushr(b, nir_imm_intN_t(b, ~0ull, ballot_bits),
                           nir_isub_imm(b, ballot_bits, nir_load_subgroup_size(b)));
   nir_def *full = nir_ieq(b, active, all);
   nir_store_var(b, data_var, intr->src[0].ssa, 1);
   nir_store_var(b, k_var, nir_imm_int(b, 0), 1);

   nir_push_loop(b);
   {
      nir_def *k = nir_load_var(b, k_var);
      nir_break_if(b, nir_uge_imm(b, k, rounds));
      nir_store_var(b, k_var, nir_iadd_imm(b, k, 1), 1);

      nir_def *data = nir_load_var(b, data_var);
      nir_def *size = nir_ishl(b, nir_imm_int(b, 1), k);
      nir_def *block = nir_iadd_imm(b, nir_ishl(b, nir_imm_intN_t(b, 1, ballot_bits), size), -1);
      nir_def *first = nir_iand(b, nir_ixor(b, lane, size), nir_ineg(b, size));
      nir_def *others = nir_iand(b, active, nir_ishl(b, block, first));
      nir_def *has_other = nir_ine_imm(b, others, 0);
      if (scan)
         has_other = nir_iand(b, has_other, nir_ine_imm(b, nir_iand(b, lane, size), 0));

      nir_push_if(b, full);
      for (unsigned i = 0; i < rounds; i++) {
         nir_push_if(b, nir_ieq_imm(b, k, i));
         nir_store_var(b, other_var, radv_fp64_reduction_neighbour(b, data, i, scan), 1);
         nir_pop_if(b, NULL);
      }
      nir_push_else(b, NULL);
      nir_store_var(b, other_var, nir_shuffle(b, data, nir_ufind_msb(b, others)), 1);
      nir_pop_if(b, NULL);

      nir_def *merged = nir_build_alu2(b, op, data, nir_load_var(b, other_var));
      nir_store_var(b, data_var, nir_bcsel(b, has_other, merged, data), 1);
   }
   nir_pop_loop(b, NULL);

   nir_def *res = nir_load_var(b, data_var);
   if (intr->intrinsic == nir_intrinsic_exclusive_scan) {
      nir_def *below = nir_iand(b, active, nir_iadd_imm(b, nir_ishl(b, nir_imm_intN_t(b, 1, ballot_bits), lane), -1));
      nir_def *shifted = nir_shuffle(b, res, nir_ufind_msb(b, below));
      res = nir_bcsel(b, nir_ine_imm(b, below, 0), shifted, nir_imm_double(b, op == nir_op_fmul ? 1.0 : 0.0));
   }
   nir_def_replace(&intr->def, res);
   return true;
}

static void
radv_lower_fp64_reductions(const struct radv_compiler_info *compiler_info, nir_shader *nir,
                           const nir_lower_subgroups_options *subgroup_options)
{
   if (!compiler_info->key.soft_fp64)
      return;

   unsigned ballot_bits = subgroup_options->ballot_bit_size;
   bool progress = false;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, radv_lower_fp64_minmax_reduction, nir_metadata_control_flow, NULL);
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, radv_lower_fp64_sum_reduction, nir_metadata_none, &ballot_bits);
   if (progress) {
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_lower_subgroups, subgroup_options);
   }
}

static void
radv_lower_soft_fp64(const struct radv_compiler_info *compiler_info, nir_shader *nir)
{
   if (!compiler_info->key.soft_fp64 || !radv_shader_has_fp64(nir))
      return;

   nir_shader *lib = radv_get_softfp64_library(compiler_info);
   if (!lib)
      return;

   NIR_PASS(_, nir, nir_lower_frexp);

   /* The div/rcp/rsq/ceil/sub/mod expansions emit new f64 ops in front of the instruction they
    * replace, which the same pass does not revisit: iterate until nothing changes. */
   const nir_lower_doubles_options options =
      nir_lower_dceil | nir_lower_dsub | nir_lower_dmod | nir_lower_fp64_full_software;
   for (unsigned i = 0; i < 8; i++) {
      bool progress = false;
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, radv_instr_is_fp64_alu, NULL);
      NIR_PASS(progress, nir, nir_shader_alu_pass, radv_soft_fp64_refuse_div, nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(progress, nir, radv_soft_fp64_prelower_pass, lib);
      NIR_PASS(progress, nir, nir_lower_doubles, lib, options);
      if (!progress)
         break;
   }

   /* The inlined library code works through temporaries and deref casts. */
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);

   assert(!radv_shader_has_fp64(nir));
}

/* RelaxedPrecision math as 16-bit ALU. The 920 runs packed fp16 FMA chains at 1.9x the fp32 rate
 * (perfax fill_fma_h 1.729 ms vs fill_fma 3.296 ms; vendor 1.781 vs 3.345), and neither driver
 * lowers mediump on its own (fill_fma_mp == fill_fma on both). A/B knob: RADV_XCLIPSE_MP16 or
 * debug.radv_xclipse_mp16 = 1. The pipeline cache does not key on it: run with the cache off. */
static bool
radv_xclipse_mp16(void)
{
   static int mp16 = -1;
   if (mp16 < 0) {
      const char *e = getenv("RADV_XCLIPSE_MP16");
      int v = e && e[0] ? atoi(e) : -1;
#if DETECT_OS_ANDROID
      char p[PROP_VALUE_MAX];
      if (v < 0 && __system_property_get("debug.radv_xclipse_mp16", p) > 0 && p[0])
         v = atoi(p);
#endif
      mp16 = v > 0;
   }
   return mp16;
}

nir_shader *
radv_shader_spirv_to_nir(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *stage,
                         const struct radv_spirv_to_nir_options *options, bool is_internal)
{
   struct vk_sampler_state_array embedded_samplers;
   nir_shader *nir;
   bool progress;

   if (stage->internal_nir) {
      stage->internal_nir->options = &compiler_info->nir_options[stage->internal_nir->info.stage];

      /* Some things such as our meta clear/blit code will give us a NIR
       * shader directly.  In that case, we just ignore the SPIR-V entirely
       * and just use the NIR shader.  We don't want to alter meta and RT
       * shaders IR directly, so clone it first. */
      nir = nir_shader_clone(NULL, stage->internal_nir);
      nir_validate_shader(nir, "in internal shader");

      assert(exec_list_length(&nir->functions) == 1);
      radv_shader_choose_subgroup_size(compiler_info, nir, &stage->key, 0);
   } else {
      uint32_t *spirv = (uint32_t *)stage->spirv.data;
      assert(stage->spirv.size % 4 == 0);

      const bool dump_spirv = compiler_info->debug.dump_spirv &&
                              (is_internal ? compiler_info->debug.dump_meta_shaders
                                           : compiler_info->debug.dump_shaders & mesa_to_vk_shader_stage(stage->stage));
      if (dump_spirv)
         spirv_print_asm(stderr, (const uint32_t *)stage->spirv.data, stage->spirv.size / 4);

      struct nir_spirv_specialization *spec = vk_spec_info_to_nir_spirv(stage->spec_info);
      struct radv_shader_debug_data spirv_debug_data = {
         .debug_report = compiler_info->debug.debug_report,
         .object = stage->spirv.object,
      };
      const struct spirv_to_nir_options spirv_options = {
         .amd_gcn_shader = true,
         .amd_shader_ballot = true,
         .amd_shader_explicit_vertex_parameter = true,
         .amd_trinary_minmax = true,
         .capabilities = &compiler_info->spirv_caps,
         .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
         .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
         .phys_ssbo_addr_format = nir_address_format_64bit_global,
         .push_const_addr_format = nir_address_format_logical,
         .shared_addr_format = nir_address_format_32bit_offset,
         .constant_addr_format = nir_address_format_64bit_global,
         .debug =
            {
               .func = radv_spirv_nir_debug,
               .private_data = &spirv_debug_data,
            },
         .workarounds =
            {
               .force_tex_non_uniform = compiler_info->key.tex_non_uniform,
               .force_ssbo_non_uniform = compiler_info->key.ssbo_non_uniform,
               .lower_terminate_to_discard = compiler_info->key.lower_terminate_to_discard,
               .force_nan_preserve_min_max = compiler_info->key.force_nan_preserve_min_max,
               .force_exact_glsl_fma = compiler_info->key.force_exact_glsl_fma,
            },
         .mediump_16bit_alu = radv_xclipse_mp16(),
         .mediump_16bit_derivatives = radv_xclipse_mp16(),
         .emit_debug_break = compiler_info->debug.trap_enabled,
         .debug_info = compiler_info->key.nir_debug_info,
         .printf = compiler_info->debug.printf_enabled,
         .sampler_descriptor_size = compiler_info->sampler_descriptor_size,
         .sampler_descriptor_alignment = compiler_info->sampler_descriptor_alignment,
         .image_descriptor_size = compiler_info->image_descriptor_size,
         .image_descriptor_alignment = compiler_info->image_descriptor_alignment,
         .buffer_descriptor_size = compiler_info->buffer_descriptor_size,
         .buffer_descriptor_alignment = compiler_info->buffer_descriptor_alignment,
      };
      nir = spirv_to_nir(spirv, stage->spirv.size / 4, spec, stage->stage, stage->entrypoint, &spirv_options,
                         &compiler_info->nir_options[stage->stage]);
      nir->info.internal |= is_internal;
      assert(nir->info.stage == stage->stage);

      /* Shorten the shader name for internal shaders. */
      if (is_internal) {
         while (strstr(nir->info.name, "src/")) {
            nir->info.name = strstr(nir->info.name, "src/") + 4;
         }
         nir->info.name = ralloc_strdup(nir, nir->info.name);
      }

      nir_validate_shader(nir, "after spirv_to_nir");

      vtn_free_specialization(spec);

      const struct nir_lower_sysvals_to_varyings_options sysvals_to_varyings = {
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals_to_varyings);

      /* We have to lower away local constant initializers right before we
       * inline functions.  That way they get properly initialized at the top
       * of the function and not at the top of its caller.
       */
      NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
      NIR_PASS(_, nir, nir_lower_returns);

      progress = false;
      NIR_PASS(progress, nir, nir_inline_functions);

      /* Inlining leaves the now-unused function implementations in the
       * shader.  Drop them before running whole-shader cleanup passes.
       * Cooperative matrix call functions are not inlined and must remain.
       */
      nir_remove_non_cmat_call_entrypoints(nir);

      if (progress) {
         NIR_PASS(_, nir, nir_opt_copy_prop_vars);
         NIR_PASS(_, nir, nir_opt_copy_prop);
      }
      NIR_PASS(_, nir, nir_opt_deref);

      if (nir->info.stage == MESA_SHADER_FRAGMENT)
         NIR_PASS(_, nir, vk_nir_lower_input_attachment_loads);

      /* Make sure we lower constant initializers on output variables so that
       * nir_remove_dead_variables below sees the corresponding stores
       */
      NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_shader_out);

      /* Now that we've deleted all but the main function, we can go ahead and
       * lower the rest of the constant initializers.
       */
      NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);

      radv_shader_choose_subgroup_size(compiler_info, nir, &stage->key, vk_spirv_version(spirv, stage->spirv.size));

      progress = false;
      struct nir_lower_coopmat_args coopmat_args = {
         .m_gran = 16,
         .n_gran = 16,
         .k_gran = 16,
      };
      NIR_PASS(progress, nir, nir_lower_cooperative_matrix_flexible_dimensions, &coopmat_args);
      if (progress) {
         NIR_PASS(_, nir, nir_opt_deref);
         NIR_PASS(_, nir, nir_opt_dce);
         NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp | nir_var_shader_temp, NULL);
      }

      NIR_PASS(progress, nir, radv_nir_lower_cooperative_matrix, compiler_info->ac->desc_gfx_level,
               nir->info.max_subgroup_size);
      if (progress) {
         NIR_PASS(_, nir, nir_opt_dce);
         NIR_PASS(progress, nir, nir_inline_functions);
         nir_remove_non_entrypoints(nir); /* remove the late inlined functions */
         if (progress) {
            NIR_PASS(_, nir, nir_opt_copy_prop_vars);
            NIR_PASS(_, nir, nir_opt_copy_prop);
         }
         NIR_PASS(_, nir, nir_opt_deref);
         NIR_PASS(_, nir, nir_opt_dce);
      }

      NIR_PASS(_, nir, nir_lower_disordered_control_barriers);

      /* Split member structs.  We do this before lower_io_to_temporaries so that
       * it doesn't lower system values to temporaries by accident.
       */
      NIR_PASS(_, nir, nir_split_var_copies);
      NIR_PASS(_, nir, nir_split_per_member_structs);

      /* Lower VK_NV_geometry_shader_passthrough here, after nir_split_per_member_structs: later the
       * marker is gone, earlier gl_PerVertex is still one block with no real locations.
       * nir_split_per_member_structs carries the passthrough bit down to the members. */
      if (nir->info.stage == MESA_SHADER_GEOMETRY) {
         bool pt = false;
         NIR_PASS(pt, nir, radv_nir_lower_passthrough_gs);
         if (pt) {
            static bool announced = false;
            if (!announced) {
               announced = true;
               radv_xclipse_ext_log("VK_NV_geometry_shader_passthrough: this title uses a "
                                    "passthrough GS; rebuilt it as an ordinary one (first use)");
            }
         }
      }

      if (nir->info.stage == MESA_SHADER_FRAGMENT)
         NIR_PASS(_, nir, nir_lower_input_attachments,
                  &(nir_input_attachment_options){
                     .use_ia_coord_intrin = true,
                  });

      nir_remove_dead_variables_options dead_vars_opts = {
         .can_remove_var = nir_vk_is_not_xfb_output,
      };
      NIR_PASS(_, nir, nir_remove_dead_variables,
               nir_var_shader_in | nir_var_shader_out | nir_var_system_value | nir_var_mem_shared, &dead_vars_opts);

      /* Variables can make nir_propagate_invariant more conservative
       * than it needs to be.
       */
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);

      NIR_PASS(_, nir, nir_lower_vars_to_ssa);

      NIR_PASS(_, nir, nir_propagate_invariant, true);

      nir_gather_clip_cull_distance_sizes_from_vars(nir);
      NIR_PASS(_, nir, nir_merge_clip_cull_distance_vars);

      if (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_TESS_EVAL ||
          nir->info.stage == MESA_SHADER_GEOMETRY)
         nir_shader_gather_xfb_info(nir);

      /* Software fp64 (Xclipse 920) expands these itself, in radv_lower_soft_fp64. */
      if (!compiler_info->key.soft_fp64)
         NIR_PASS(_, nir, nir_lower_doubles, NULL, nir->options->lower_doubles_options);

      NIR_PASS(_, nir, nir_normalize_sin_cos);
   }

   if (nir->info.uses_abort) {
      nir_lower_abort_options abort_options = {
         .buffer_addr = compiler_info->debug.shader_abort->buffer_addr,
         .max_buffer_size = compiler_info->debug.shader_abort->buffer_size,
         .ptr_bit_size = 64,
      };

      NIR_PASS(_, nir, nir_lower_abort, &abort_options);
   }

   if (options && options->lower_view_index_to_device_index)
      NIR_PASS(_, nir, nir_lower_view_index_to_device_index);

   NIR_PASS(_, nir, nir_lower_system_values);

   if (compiler_info->ac->gfx_level < GFX12 && nir->info.derivative_group == DERIVATIVE_GROUP_QUADS) {
      nir_lower_compute_system_values_options csv_options = {
         .shuffle_local_ids_for_quad_derivatives = true,
         .lower_local_invocation_index = true,
      };

      NIR_PASS(_, nir, nir_opt_cse); /* CSE load_local_invocation_id */
      NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);
   }

   bool lower_local_invocation_index = false;

   if (nir->info.stage == MESA_SHADER_COMPUTE || nir->info.stage == MESA_SHADER_TASK ||
       (nir->info.stage == MESA_SHADER_MESH && compiler_info->ac->gfx_level >= GFX11)) {
      lower_local_invocation_index = nir->info.derivative_group == DERIVATIVE_GROUP_QUADS ||
                                     (((nir->info.workgroup_size[0] == 1) + (nir->info.workgroup_size[1] == 1) +
                                       (nir->info.workgroup_size[2] == 1)) == 2);
   }

   nir_lower_compute_system_values_options csv_options = {
      /* Mesh shaders run as NGG which can implement local_invocation_index from
       * the wave ID in merged_wave_info, but they don't have local_invocation_ids on GFX10.3.
       */
      .lower_cs_local_id_to_index = nir->info.stage == MESA_SHADER_MESH && compiler_info->ac->gfx_level < GFX11,
      .lower_local_invocation_index = lower_local_invocation_index,
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);

   /* Vulkan uses the separate-shader linking model */
   nir->info.separate_shader = true;

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   if (nir->info.ray_queries > 0) {
      /* Lower shared variables early to prevent the over allocation of shared memory in
       * radv_nir_lower_ray_queries.  */
      if (nir->info.stage == MESA_SHADER_COMPUTE) {
         NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared, shared_var_info);
         NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
      }

      NIR_PASS(_, nir, nir_opt_ray_queries);
      NIR_PASS(_, nir, nir_opt_ray_query_ranges);
      NIR_PASS(_, nir, radv_nir_lower_ray_queries, compiler_info);
   }

   nir_lower_tex_options tex_options = {
      .lower_txp = ~0,
      .lower_txf_offset = true,
      .lower_tg4_offsets = true,
      .lower_txs_cube_array = true,
      .lower_to_fragment_fetch_amd = compiler_info->key.use_fmask,
      .lower_lod_zero_width = true,
      .lower_invalid_implicit_lod = true,
      .lower_1d = compiler_info->ac->gfx_level == GFX9,
      .optimize_txd = true,
      .lower_tg4_shadow_to_16bit = compiler_info->ac->has_fma_mix,
   };

   NIR_PASS(_, nir, nir_lower_tex, &tex_options);

   static const nir_lower_image_options image_options = {
      .lower_cube_size = true,
   };

   NIR_PASS(_, nir, nir_lower_image, &image_options);

   /* Depending on the variable mode mask, this lowers indirect IO, moves all input loads
    * to the beginning, and moves all output stores to the end. This is an aggressive
    * lowering and code motion pass.
    */
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(nir),
               nir_var_shader_in | nir_var_shader_out);
   } else if (nir->info.stage == MESA_SHADER_TESS_EVAL || nir->info.stage == MESA_SHADER_GEOMETRY ||
              nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(nir), nir_var_shader_out);
   }

   NIR_PASS(_, nir, nir_split_var_copies);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

   nir_lower_subgroups_options lower_subgroup_options = {
      .subgroup_size = nir->info.api_subgroup_size,
      .ballot_bit_size = nir->info.api_subgroup_size,
      .ballot_components = 1,
      .lower_to_scalar = 1,
      .lower_subgroup_masks = 1,
      .lower_relative_shuffle = 1,
      .lower_rotate_to_shuffle = compiler_info->key.use_llvm,
      .lower_shuffle_to_32bit = 1,
      .lower_vote_feq = 1,
      .lower_vote_ieq = 1,
      .lower_vote_bool_eq = 1,
      .lower_quad_broadcast_dynamic = 1,
      .lower_quad_broadcast_dynamic_to_const = compiler_info->ac->gfx_level <= GFX7,
      .lower_shuffle_to_swizzle_amd = 1,
      .lower_ballot_bit_count_to_mbcnt_amd = 1,
      .lower_boolean_reduce = !compiler_info->key.use_llvm,
      .lower_boolean_shuffle = true,
   };
   NIR_PASS(_, nir, nir_lower_subgroups, &lower_subgroup_options);

   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_opt_shrink_stores, !compiler_info->key.disable_shrink_image_store);
   if (nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.fs.uses_discard)
      NIR_PASS(_, nir, nir_lower_discard_if, nir_move_terminate_out_of_loops);

   const nir_opt_access_options opt_access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &opt_access_options);

   if (!stage->key.optimisations_disabled) {
      /* Only run this pass once before nir_lower_var_copies is called,
       * so that we don't introduce any new copy_deref instructions later.
       */
      NIR_PASS(_, nir, nir_opt_find_array_copies);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);

      /* Every graphics and compute stage goes through radv_optimize_nir() again after linking or
       * lowering, which finishes what is left. Control flow has to be done before the lowering, or
       * some shaders get longer. The rest can wait: a large shader needs up to eleven rounds, and the
       * last ones change next to nothing.
       */
      radv_optimize_nir_impl(nir, mesa_shader_stage_is_rt(nir->info.stage) ? RADV_OPTIMIZE_FULL : RADV_OPTIMIZE_PARTIAL);

      radv_compact_nir(nir);

      NIR_PASS(_, nir, nir_opt_scalar_array_vars_to_vec, nir_var_function_temp | nir_var_mem_shared);

      NIR_PASS(_, nir, nir_opt_memcpy);
      NIR_PASS(_, nir, nir_opt_deref);
   }

   /* We call nir_lower_var_copies() after the first radv_optimize_nir()
    * to remove any copies introduced by nir_opt_find_array_copies().
    */
   NIR_PASS(_, nir, nir_lower_var_copies);

   NIR_PASS(_, nir, nir_lower_memcpy);

   /* f32 -> f16 conversions keep round-to-nearest-even on Xclipse. The vendor compiler converts
    * toward zero, and copying that (b0b1bce6440) made lit distant surfaces purple in GTA V and RE9
    * on the 920, 940 and 530 (bisected in game with debug.radv_xclipse_kill 0x1). */

   unsigned lower_flrp = (nir->options->lower_flrp16 ? 16 : 0) | (nir->options->lower_flrp32 ? 32 : 0) |
                         (nir->options->lower_flrp64 ? 64 : 0);
   if (lower_flrp != 0)
      NIR_PASS(progress, nir, nir_lower_flrp, lower_flrp, false /* always precise */);

   radv_lower_fp64_reductions(compiler_info, nir, &lower_subgroup_options);
   radv_lower_soft_fp64(compiler_info, nir);

   if (stage->key.descriptor_heap) {
      const vk_nir_lower_descriptor_heaps_options heap_options = {
         .lower_shader_record_index_to_non_uniform = true,
      };

      progress = false;
      NIR_PASS(progress, nir, vk_nir_lower_descriptor_heaps, stage->layout.mapping, &heap_options, &embedded_samplers);
      if (progress) {
         NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_uniform | nir_var_image, NULL);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const, nir_address_format_32bit_offset);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_vec2_index_32bit_offset);

   NIR_PASS(_, nir, radv_nir_lower_intrinsics_early, options && options->lower_view_index_to_zero);

   /* Lower deref operations for compute shared memory. */
   if (nir->info.stage == MESA_SHADER_COMPUTE || nir->info.stage == MESA_SHADER_TASK ||
       nir->info.stage == MESA_SHADER_MESH) {
      nir_variable_mode var_modes = nir_var_mem_shared;

      if (nir->info.stage == MESA_SHADER_TASK || nir->info.stage == MESA_SHADER_MESH)
         var_modes |= nir_var_mem_task_payload;

      nir_opt_shared_vars_to_subgroup_options shared_to_subgroup_options = {
         .optimize_constant_access_to_uniform = true,
         .optimize_divergent_access_to_shuffle = compiler_info->ac->gfx_level >= GFX8,
         .linear_workgroup_ids = nir->info.derivative_group != DERIVATIVE_GROUP_QUADS,
         .ballot_num_components = 1,
         .ballot_size = nir->info.max_subgroup_size,
      };

      bool shared_to_subgroup = false;
      NIR_PASS(shared_to_subgroup, nir, nir_opt_shared_vars_to_subgroup, &shared_to_subgroup_options);
      if (shared_to_subgroup) {
         NIR_PASS(_, nir, nir_opt_dead_write_vars);
         NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_shared, NULL);
         NIR_PASS(_, nir, nir_lower_subgroups, &lower_subgroup_options);
      }

      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, var_modes, shared_var_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, var_modes, nir_address_format_32bit_offset);

      if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
         const unsigned chunk_size = 16; /* max single store size */
         const unsigned shared_size = align(nir->info.shared_size, chunk_size);
         NIR_PASS(_, nir, nir_zero_initialize_shared_memory, shared_size, chunk_size);
      }
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global | nir_var_mem_constant, nir_address_format_64bit_global);

   /* Lower large variables that are always constant with load_constant
    * intrinsics, which get turned into PC-relative loads from a data
    * section next to the shader.
    */
   NIR_PASS(_, nir, nir_opt_large_constants, glsl_get_natural_size_align_bytes, 16);

   /* Lower primitive shading rate to match HW requirements. */
   if ((nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_GEOMETRY ||
        nir->info.stage == MESA_SHADER_MESH) &&
       nir->info.outputs_written & VARYING_BIT_PRIMITIVE_SHADING_RATE) {
      /* Lower primitive shading rate to match HW requirements. */
      NIR_PASS(_, nir, radv_nir_lower_primitive_shading_rate, compiler_info->ac->gfx_level);
   }

   /* Lower immutable/embedded sampler derefs to vec4. */
   NIR_PASS(_, nir, radv_nir_lower_immediate_samplers, compiler_info, stage, &embedded_samplers);

   progress = false;

   struct radv_lower_ycbcr_state lower_ycbcr_state = {
      .layout = &stage->layout,
      .embedded_samplers = &embedded_samplers,
   };

   /* Remove deref_cast(undefined) texture derefs in dead control flow before nir_vk_lower_ycbcr_tex.
    * An earlier radv_optimize_nir() would have done this if optimisations_disabled=false.
    */
   if (stage->key.optimisations_disabled)
      NIR_PASS(_, nir, nir_opt_dead_cf);

   NIR_PASS(progress, nir, nir_vk_lower_ycbcr_tex, ycbcr_conversion_lookup, &lower_ycbcr_state);
   /* Gather info in the case that nir_vk_lower_ycbcr_tex might have emitted resinfo instructions. */
   if (progress)
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   if (compiler_info->ac->has_cs_regalloc_hang_bug && mesa_shader_stage_is_compute(nir->info.stage)) {
      const uint32_t wg_size = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] * nir->info.workgroup_size[2];

      if (wg_size > 256) {
         NIR_PASS(progress, nir, nir_lower_workgroup_size, 256);

         if (!stage->key.optimisations_disabled)
            radv_optimize_nir(nir, false);

         nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      }
   }

   if (stage->key.descriptor_heap)
      vk_sampler_state_array_finish(&embedded_samplers);

   return nir;
}

bool
radv_consider_culling(const struct radv_compiler_info *compiler_info, struct nir_shader *nir, uint64_t ps_inputs_read,
                      unsigned num_vertices_per_primitive, const struct radv_shader_info *info,
                      const struct radv_graphics_state_key *gfx_state)
{
   /* Culling doesn't make sense for meta shaders. */
   if (is_meta_shader(nir))
      return false;

   /* We don't support culling with vertex shader prologs. */
   if (info->vs.has_prolog)
      return false;

   if (!compiler_info->key.use_ngg_culling)
      return false;

   if (gfx_state->rs.skip_all_ngg_culling)
      return false;

   /* TODO: consider other heuristics here, such as PS execution time */
   assert(compiler_info->key.nggc_max_ps_params);
   if (util_bitcount64(ps_inputs_read) > compiler_info->key.nggc_max_ps_params)
      return false;

   /* Only triangle culling is supported. */
   if (num_vertices_per_primitive != 3)
      return false;

   /* When the shader writes memory, it is difficult to guarantee correctness.
    * Future work:
    * - if only write-only SSBOs are used
    * - if we can prove that non-position outputs don't rely on memory stores
    * then may be okay to keep the memory stores in the 1st shader part, and delete them from the 2nd.
    */
   if (nir->info.writes_memory)
      return false;

   /* NGG lowering exports 0 primitives and vertices with rasterizer discard. There's nothing
    * to cull.
    */
   if (gfx_state->rs.rasterizer_discard)
      return false;

   /* When the shader relies on the subgroup invocation ID, we'd break it, because the ID changes after the culling.
    * Future work: try to save this to LDS and reload, but it can still be broken in subtle ways.
    */
   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_SUBGROUP_INVOCATION))
      return false;

   /* When re-using values that depend on subgroup operations, we'd break convergence guarantees.
    * Since we only re-use uniform values, the only subgroup operations we really care about are
    * ballot, reductions and vote intrinsics.
    */
   if (nir->info.maximally_reconverges && nir->info.uses_wide_subgroup_intrinsics)
      return false;

   return true;
}

void
radv_lower_ngg(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *ngg_stage,
               const struct radv_graphics_state_key *gfx_state)
{
   const struct radv_shader_info *info = &ngg_stage->info;
   nir_shader *nir = ngg_stage->nir;

   assert(nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_TESS_EVAL ||
          nir->info.stage == MESA_SHADER_GEOMETRY || nir->info.stage == MESA_SHADER_MESH);

   unsigned num_vertices_per_prim = 3;

   /* Get the number of vertices per input primitive */
   if (nir->info.stage == MESA_SHADER_TESS_EVAL) {
      if (nir->info.tess.point_mode)
         num_vertices_per_prim = 1;
      else if (nir->info.tess._primitive_mode == TESS_PRIMITIVE_ISOLINES)
         num_vertices_per_prim = 2;

      /* Manually mark the primitive ID used, so the shader can repack it. */
      if (info->outinfo.export_prim_id)
         BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);

   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      num_vertices_per_prim = radv_get_num_vertices_per_prim(compiler_info->ac->gfx_level, gfx_state);

      /* Manually mark the instance ID used, so the shader can repack it. */
      if (gfx_state->vi.instance_rate_inputs)
         BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID);

   } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      num_vertices_per_prim = nir->info.gs.vertices_in;
   } else if (nir->info.stage == MESA_SHADER_MESH) {
      if (nir->info.mesh.primitive_type == MESA_PRIM_POINTS)
         num_vertices_per_prim = 1;
      else if (nir->info.mesh.primitive_type == MESA_PRIM_LINES)
         num_vertices_per_prim = 2;
      else
         assert(nir->info.mesh.primitive_type == MESA_PRIM_TRIANGLES);
   } else {
      UNREACHABLE("NGG needs to be VS, TES or GS.");
   }

   ac_nir_lower_ngg_options options = {0};
   options.compiler_info = compiler_info->ac;
   options.max_workgroup_size = info->workgroup_size;
   options.wave_size = info->wave_size;
   options.export_clipdist_mask = info->outinfo.clip_dist_mask | info->outinfo.cull_dist_mask;
   options.cull_clipdist_mask = options.export_clipdist_mask;
   options.vs_output_param_offset = info->outinfo.vs_output_param_offset;
   options.has_param_exports = info->outinfo.param_exports || info->outinfo.prim_param_exports;
   options.can_cull = info->has_ngg_culling;
   options.disable_streamout = compiler_info->ac->gfx_level < GFX11 && !compiler_info->hw.gfx11_ngg;
   options.has_xfb_prim_query = info->has_xfb_query;
   options.has_gs_primitives_query = compiler_info->ac->gfx_level < GFX11;
   options.force_vrs = info->force_vrs_per_vertex;
   options.skip_face_culling = gfx_state->rs.skip_ngg_cull_face;
   options.rasterizer_discard = gfx_state->rs.rasterizer_discard;

   if (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_TESS_EVAL) {
      assert(info->is_ngg);

      if (info->has_ngg_culling)
         radv_optimize_nir_algebraic_late(nir);

      options.has_gen_prim_query = info->has_prim_query;
      options.num_vertices_per_primitive = num_vertices_per_prim;
      options.early_prim_export = info->has_ngg_early_prim_export;
      options.passthrough = info->is_ngg_passthrough;
      options.export_primitive_id = info->outinfo.export_prim_id;
      options.export_primitive_id_per_prim = info->outinfo.export_prim_id_per_primitive;
      options.instance_rate_inputs = gfx_state->vi.instance_rate_inputs << VERT_ATTRIB_GENERIC0;

      NIR_PASS(_, nir, ac_nir_lower_ngg_nogs, &options, &ngg_stage->info.ngg_lds_vertex_size,
               &ngg_stage->info.ngg_lds_scratch_size);
   } else if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      assert(info->is_ngg);

      options.has_gen_prim_query = info->has_prim_query;
      options.has_ms_gs_invocations_query = compiler_info->ac->gfx_level < GFX11;

      NIR_PASS(_, nir, ac_nir_lower_ngg_gs, &options, &ngg_stage->info.ngg_lds_vertex_size,
               &ngg_stage->info.ngg_lds_scratch_size);
   } else if (nir->info.stage == MESA_SHADER_MESH) {
      /* ACO aligns the workgroup size to the wave size. */
      options.max_workgroup_size = align(info->workgroup_size, info->wave_size);

      options.has_gen_prim_query = info->ms.has_query;
      options.has_ms_gs_invocations_query = info->ms.has_query;
      options.multiview = gfx_state->has_multiview_view_index;

      bool scratch_ring = false;
      NIR_PASS(_, nir, ac_nir_lower_ngg_mesh, &options, &scratch_ring);
      ngg_stage->info.ms.needs_ms_scratch_ring = scratch_ring;
      ngg_stage->info.ngg_wave_id_en = scratch_ring;
   } else {
      UNREACHABLE("invalid SW stage passed to radv_lower_ngg");
   }
}

static unsigned
get_size_class(unsigned size, bool round_up)
{
   size = round_up ? util_logbase2_ceil(size) : util_logbase2(size);
   unsigned size_class = MAX2(size, RADV_SHADER_ALLOC_MIN_SIZE_CLASS) - RADV_SHADER_ALLOC_MIN_SIZE_CLASS;
   return MIN2(size_class, RADV_SHADER_ALLOC_NUM_FREE_LISTS - 1);
}

static void
remove_hole(struct radv_shader_free_list *free_list, union radv_shader_arena_block *hole)
{
   unsigned size_class = get_size_class(hole->size, false);
   list_del(&hole->freelist);
   if (list_is_empty(&free_list->free_lists[size_class]))
      free_list->size_mask &= ~(1u << size_class);
}

static void
add_hole(struct radv_shader_free_list *free_list, union radv_shader_arena_block *hole)
{
   unsigned size_class = get_size_class(hole->size, false);
   list_addtail(&hole->freelist, &free_list->free_lists[size_class]);
   free_list->size_mask |= 1u << size_class;
}

static union radv_shader_arena_block *
alloc_block_obj(struct radv_device *device)
{
   if (!list_is_empty(&device->shader_block_obj_pool)) {
      union radv_shader_arena_block *block =
         list_first_entry(&device->shader_block_obj_pool, union radv_shader_arena_block, pool);
      list_del(&block->pool);
      return block;
   }

   return malloc(sizeof(union radv_shader_arena_block));
}

static void
free_block_obj(struct radv_device *device, union radv_shader_arena_block *block)
{
   list_del(&block->pool);
   list_add(&block->pool, &device->shader_block_obj_pool);
}

VkResult
radv_shader_wait_for_upload(struct radv_device *device, uint64_t seq)
{
   if (!seq)
      return VK_SUCCESS;

   const VkSemaphoreWaitInfo wait_info = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .pSemaphores = &device->shader_upload_sem,
      .semaphoreCount = 1,
      .pValues = &seq,
   };
   return device->vk.dispatch_table.WaitSemaphores(radv_device_to_handle(device), &wait_info, UINT64_MAX);
}

static struct radv_shader_arena *
radv_create_shader_arena(struct radv_device *device, struct radv_shader_free_list *free_list, unsigned min_size,
                         unsigned arena_size, bool replayable, uint64_t replay_va)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   union radv_shader_arena_block *alloc = NULL;
   struct radv_shader_arena *arena = calloc(1, sizeof(struct radv_shader_arena));
   if (!arena)
      goto fail;

   if (!arena_size)
      arena_size = MAX2(
         RADV_SHADER_ALLOC_MIN_ARENA_SIZE << MIN2(RADV_SHADER_ALLOC_MAX_ARENA_SIZE_SHIFT, device->shader_arena_shift),
         min_size);
   arena->size = arena_size;

   /* PREFER_LOCAL -> VM_ALWAYS_VALID: arenas are long-lived and not shared, so keep them out of the
    * per-submit bo_list (and its first GART binds). */
   enum radeon_bo_flag flags =
      RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_32BIT | RADEON_FLAG_PREFER_LOCAL_BO;
   if (device->shader_use_invisible_vram) {
      flags |= RADEON_FLAG_NO_CPU_ACCESS;
   } else {
      flags |= (pdev->info.cpdma_prefetch_writes_memory ? 0 : RADEON_FLAG_READ_ONLY);
      /* On SoCs without dedicated VRAM (e.g. Samsung Xclipse 920) the arena BO is downgraded to
       * GTT. Without RADEON_FLAG_GTT_WC the CPU mapping is cached and memcpy()'d shader bytes are
       * invisible to the GPU's instruction fetch.
       */
      if (pdev->info.vram_size_kb == 0)
         flags |= RADEON_FLAG_GTT_WC;
   }

   if (replayable)
      flags |= RADEON_FLAG_REPLAYABLE;

   VkResult result;
   RADV_LOGI("[ARENA_CREATE] size=%u flags=0x%x vram_kb=%u has_ded_vram=%u",
             arena_size, (unsigned)flags, pdev->info.vram_size_kb, pdev->info.has_dedicated_vram);
   result = radv_bo_create(device, NULL, arena_size, RADV_SHADER_ALLOC_ALIGNMENT, RADEON_DOMAIN_VRAM, flags,
                           RADV_BO_PRIORITY_SHADER, replay_va, true, &arena->bo);
   if (result != VK_SUCCESS)
      goto fail;

   list_inithead(&arena->entries);
   alloc = alloc_block_obj(device);
   if (!alloc)
      goto fail;

   list_inithead(&alloc->freelist);
   alloc->arena = arena;
   alloc->offset = 0;
   alloc->size = arena_size;
   list_addtail(&alloc->list, &arena->entries);
   if (free_list)
      add_hole(free_list, alloc);

   if (!(flags & RADEON_FLAG_NO_CPU_ACCESS)) {
      arena->ptr = (char *)radv_buffer_map(device->ws, arena->bo);
      if (!arena->ptr)
         goto fail;
   }

   if (replay_va)
      arena->type = RADV_SHADER_ARENA_REPLAYED;
   else if (replayable)
      arena->type = RADV_SHADER_ARENA_REPLAYABLE;
   else
      arena->type = RADV_SHADER_ARENA_DEFAULT;

   return arena;

fail:
   if (alloc)
      free_block_obj(device, alloc);
   if (arena && arena->bo)
      radv_bo_destroy(device, NULL, arena->bo);
   free(arena);
   return NULL;
}

/* Inserts a block at an arbitrary place into a hole, splitting the hole as needed */
static union radv_shader_arena_block *
insert_block(struct radv_device *device, union radv_shader_arena_block *hole, uint32_t offset_in_hole, uint32_t size,
             struct radv_shader_free_list *free_list)
{
   uint32_t hole_begin = hole->offset;
   uint32_t hole_end = hole->offset + hole->size;

   /* The block might not lie exactly at the beginning or end
    * of the hole. Resize the hole to fit the block exactly,
    * and insert new holes before (left_hole) or after (right_hole) as needed.
    * left_hole or right_hole are skipped if the allocation lies exactly at the
    * beginning or end of the hole to avoid 0-sized holes. */
   union radv_shader_arena_block *left_hole = NULL;
   union radv_shader_arena_block *right_hole = NULL;

   if (offset_in_hole) {
      left_hole = alloc_block_obj(device);
      if (!left_hole)
         return NULL;
      list_inithead(&left_hole->freelist);
      left_hole->arena = hole->arena;
      left_hole->offset = hole->offset;
      left_hole->size = offset_in_hole;

      if (free_list)
         add_hole(free_list, left_hole);
   }

   if (hole->size > offset_in_hole + size) {
      right_hole = alloc_block_obj(device);
      if (!right_hole) {
         free(left_hole);
         return NULL;
      }
      list_inithead(&right_hole->freelist);
      right_hole->arena = hole->arena;
      right_hole->offset = hole_begin + offset_in_hole + size;
      right_hole->size = hole_end - right_hole->offset;

      if (free_list)
         add_hole(free_list, right_hole);
   }

   if (left_hole) {
      hole->offset += left_hole->size;
      hole->size -= left_hole->size;

      list_addtail(&left_hole->list, &hole->list);
   }
   if (right_hole) {
      hole->size -= right_hole->size;

      list_add(&right_hole->list, &hole->list);
   }

   if (free_list)
      remove_hole(free_list, hole);
   return hole;
}

/* Segregated fit allocator, implementing a good-fit allocation policy.
 *
 * This is an variation of sequential fit allocation with several lists of free blocks ("holes")
 * instead of one. Each list of holes only contains holes of a certain range of sizes, so holes that
 * are too small can easily be ignored while allocating. Because this also ignores holes that are
 * larger than necessary (approximating best-fit allocation), this could be described as a
 * "good-fit" allocator.
 *
 * Typically, shaders are allocated and only free'd when the device is destroyed. For this pattern,
 * this should allocate blocks for shaders fast and with no fragmentation, while still allowing
 * free'd memory to be re-used.
 */
union radv_shader_arena_block *
radv_alloc_shader_memory(struct radv_device *device, uint32_t size, bool replayable, void *ptr)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   size = ac_align_shader_binary_for_prefetch(pdev->info.gfx_level, pdev->info.instr_prefetch_distance, size);
   size = align(size, RADV_SHADER_ALLOC_ALIGNMENT);

   mtx_lock(&device->shader_arena_mutex);

   struct radv_shader_free_list *free_list = replayable ? &device->capture_replay_free_list : &device->shader_free_list;

   /* Try to use an existing hole. Unless the shader is very large, this should only have to look
    * at the first one available.
    */
   unsigned free_list_mask = BITFIELD_MASK(RADV_SHADER_ALLOC_NUM_FREE_LISTS);
   unsigned size_class = ffs(free_list->size_mask & (free_list_mask << get_size_class(size, true)));
   if (size_class) {
      size_class--;

      list_for_each_entry (union radv_shader_arena_block, hole, &free_list->free_lists[size_class], freelist) {
         if (hole->size < size)
            continue;

         assert(hole->offset % RADV_SHADER_ALLOC_ALIGNMENT == 0);

         if (size == hole->size) {
            remove_hole(free_list, hole);
            hole->freelist.next = ptr;
            mtx_unlock(&device->shader_arena_mutex);
            return hole;
         } else {
            union radv_shader_arena_block *alloc = alloc_block_obj(device);
            if (!alloc) {
               mtx_unlock(&device->shader_arena_mutex);
               return NULL;
            }
            list_addtail(&alloc->list, &hole->list);
            alloc->freelist.prev = NULL;
            alloc->freelist.next = ptr;
            alloc->arena = hole->arena;
            alloc->offset = hole->offset;
            alloc->size = size;

            remove_hole(free_list, hole);
            hole->offset += size;
            hole->size -= size;
            add_hole(free_list, hole);

            mtx_unlock(&device->shader_arena_mutex);
            return alloc;
         }
      }
   }

   struct radv_shader_arena *arena = radv_create_shader_arena(device, free_list, size, 0, replayable, 0);
   union radv_shader_arena_block *alloc = NULL;
   if (!arena)
      goto fail;

   alloc =
      insert_block(device, list_entry(arena->entries.next, union radv_shader_arena_block, list), 0, size, free_list);
   alloc->freelist.prev = NULL;
   alloc->freelist.next = ptr;

   ++device->shader_arena_shift;
   list_addtail(&arena->list, &device->shader_arenas);

   mtx_unlock(&device->shader_arena_mutex);
   return alloc;

fail:
   mtx_unlock(&device->shader_arena_mutex);
   free(alloc);
   if (arena) {
      free(arena->list.next);
      radv_bo_destroy(device, NULL, arena->bo);
   }
   free(arena);
   return NULL;
}

static union radv_shader_arena_block *
get_hole(struct radv_shader_arena *arena, struct list_head *head)
{
   if (head == &arena->entries)
      return NULL;

   union radv_shader_arena_block *hole = list_entry(head, union radv_shader_arena_block, list);
   return hole->freelist.prev ? hole : NULL;
}

void
radv_free_shader_memory(struct radv_device *device, union radv_shader_arena_block *alloc)
{
   if (!alloc)
      return;

   mtx_lock(&device->shader_arena_mutex);

   union radv_shader_arena_block *hole_prev = get_hole(alloc->arena, alloc->list.prev);
   union radv_shader_arena_block *hole_next = get_hole(alloc->arena, alloc->list.next);

   union radv_shader_arena_block *hole = alloc;

   struct radv_shader_free_list *free_list;

   switch (alloc->arena->type) {
   case RADV_SHADER_ARENA_DEFAULT:
      free_list = &device->shader_free_list;
      break;
   case RADV_SHADER_ARENA_REPLAYABLE:
      free_list = &device->capture_replay_free_list;
      break;
   case RADV_SHADER_ARENA_REPLAYED:
      free_list = NULL;
      break;
   default:
      UNREACHABLE("invalid shader arena type");
   }

   /* merge with previous hole */
   if (hole_prev) {
      if (free_list)
         remove_hole(free_list, hole_prev);

      hole_prev->size += hole->size;
      free_block_obj(device, hole);

      hole = hole_prev;
   }

   /* merge with next hole */
   if (hole_next) {
      if (free_list)
         remove_hole(free_list, hole_next);

      hole_next->offset -= hole->size;
      hole_next->size += hole->size;
      free_block_obj(device, hole);

      hole = hole_next;
   }

   if (list_is_singular(&hole->list)) {
      struct radv_shader_arena *arena = hole->arena;
      free_block_obj(device, hole);

      radv_bo_destroy(device, NULL, arena->bo);
      list_del(&arena->list);

      if (device->capture_replay_arena_vas) {
         struct hash_entry *arena_entry = NULL;
         hash_table_foreach (&device->capture_replay_arena_vas->table, entry) {
            if (entry->data == arena) {
               arena_entry = entry;
               break;
            }
         }
         _mesa_hash_table_remove(&device->capture_replay_arena_vas->table, arena_entry);
      }

      free(arena);
   } else if (free_list) {
      add_hole(free_list, hole);
   } else {
      /* Mark it as a hole, allowing merges when adjacent blocks are freed later. */
      list_inithead(&hole->freelist);
   }

   mtx_unlock(&device->shader_arena_mutex);
}

union radv_shader_arena_block *
radv_replay_shader_arena_block(struct radv_device *device, const struct radv_serialized_shader_arena_block *src,
                               void *ptr)
{
   mtx_lock(&device->shader_arena_mutex);

   union radv_shader_arena_block *ret_block = NULL;

   uint64_t va = src->arena_va;
   void *data = _mesa_hash_table_u64_search(device->capture_replay_arena_vas, va);

   if (!data) {
      struct radv_shader_arena *arena = radv_create_shader_arena(device, NULL, 0, src->arena_size, true, src->arena_va);
      if (!arena)
         goto out;

      _mesa_hash_table_u64_insert(device->capture_replay_arena_vas, src->arena_va, arena);
      list_addtail(&arena->list, &device->shader_arenas);
      data = arena;
   }

   uint32_t block_begin = src->offset;
   uint32_t block_end = src->offset + src->size;

   struct radv_shader_arena *arena = data;
   list_for_each_entry (union radv_shader_arena_block, hole, &arena->entries, list) {
      /* Only consider holes, not allocated shaders */
      if (!hole->freelist.prev)
         continue;

      uint32_t hole_begin = hole->offset;
      uint32_t hole_end = hole->offset + hole->size;

      if (hole_end < block_end)
         continue;

      /* If another allocated block overlaps the current replay block, allocation is impossible */
      if (hole_begin > block_begin)
         goto out;

      union radv_shader_arena_block *block = insert_block(device, hole, block_begin - hole_begin, src->size, NULL);
      if (!block)
         goto out;

      block->freelist.prev = NULL;
      block->freelist.next = ptr;

      ret_block = hole;
      break;
   }

out:
   mtx_unlock(&device->shader_arena_mutex);
   return ret_block;
}

void
radv_init_shader_arenas(struct radv_device *device)
{
   mtx_init(&device->shader_arena_mutex, mtx_plain);

   device->shader_free_list.size_mask = 0;
   device->capture_replay_free_list.size_mask = 0;

   list_inithead(&device->shader_arenas);
   list_inithead(&device->shader_block_obj_pool);
   for (unsigned i = 0; i < RADV_SHADER_ALLOC_NUM_FREE_LISTS; i++) {
      list_inithead(&device->shader_free_list.free_lists[i]);
      list_inithead(&device->capture_replay_free_list.free_lists[i]);
   }
}

void
radv_destroy_shader_arenas(struct radv_device *device)
{
   list_for_each_entry_safe (union radv_shader_arena_block, block, &device->shader_block_obj_pool, pool)
      free(block);

   list_for_each_entry_safe (struct radv_shader_arena, arena, &device->shader_arenas, list) {
      radv_bo_destroy(device, NULL, arena->bo);
      free(arena);
   }
   mtx_destroy(&device->shader_arena_mutex);
}

VkResult
radv_init_shader_upload_queue(struct radv_device *device)
{
   if (!device->shader_use_invisible_vram)
      return VK_SUCCESS;

   VkDevice vk_device = radv_device_to_handle(device);
   struct radeon_winsys *ws = device->ws;

   const struct vk_device_dispatch_table *disp = &device->vk.dispatch_table;
   VkResult result = VK_SUCCESS;

   result = ws->ctx_create(ws, RADEON_CTX_PRIORITY_MEDIUM, &device->shader_upload_hw_ctx);
   if (result != VK_SUCCESS)
      return result;
   mtx_init(&device->shader_upload_hw_ctx_mutex, mtx_plain);

   mtx_init(&device->shader_dma_submission_list_mutex, mtx_plain);
   cnd_init(&device->shader_dma_submission_list_cond);
   list_inithead(&device->shader_dma_submissions);

   for (unsigned i = 0; i < RADV_SHADER_UPLOAD_CS_COUNT; i++) {
      struct radv_shader_dma_submission *submission = calloc(1, sizeof(struct radv_shader_dma_submission));

      result = radv_create_cmd_stream(device, AMD_IP_SDMA, false, &submission->cs);
      if (result != VK_SUCCESS) {
         free(submission);
         return result;
      }

      list_addtail(&submission->list, &device->shader_dma_submissions);
   }

   const VkSemaphoreTypeCreateInfo sem_type = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      .initialValue = 0,
   };
   const VkSemaphoreCreateInfo sem_create = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &sem_type,
   };
   result = disp->CreateSemaphore(vk_device, &sem_create, NULL, &device->shader_upload_sem);
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

void
radv_destroy_shader_upload_queue(struct radv_device *device)
{
   if (!device->shader_use_invisible_vram)
      return;

   struct vk_device_dispatch_table *disp = &device->vk.dispatch_table;
   struct radeon_winsys *ws = device->ws;

   /* Upload queue should be idle assuming that pipelines are not leaked */
   if (device->shader_upload_sem)
      disp->DestroySemaphore(radv_device_to_handle(device), device->shader_upload_sem, NULL);

   list_for_each_entry_safe (struct radv_shader_dma_submission, submission, &device->shader_dma_submissions, list) {
      if (submission->cs)
         radv_destroy_cmd_stream(device, submission->cs);
      if (submission->bo)
         radv_bo_destroy(device, NULL, submission->bo);
      list_del(&submission->list);
      free(submission);
   }

   cnd_destroy(&device->shader_dma_submission_list_cond);
   mtx_destroy(&device->shader_dma_submission_list_mutex);

   if (device->shader_upload_hw_ctx) {
      mtx_destroy(&device->shader_upload_hw_ctx_mutex);
      ws->ctx_destroy(device->shader_upload_hw_ctx);
   }
}

static bool
radv_should_use_wgp_mode(enum amd_gfx_level gfx_level, mesa_shader_stage stage, const struct radv_shader_info *info)
{
   if (gfx_level < GFX10)
      return false;

   /* Disable the WGP mode on gfx10.3 because it can hang. (it
    * happened on VanGogh) Let's disable it on all chips that
    * disable exactly 1 CU per SA for GS.
    */
   if (gfx_level > GFX10 && info->is_ngg)
      return false;

   /* Xclipse 920: WGP mode breaks the SQIMG unit (image loads return zeros), so force CU mode. */
   if (gfx_level == GFX10_3 && !info->is_ngg)
      return false;

   if (stage == MESA_SHADER_FRAGMENT)
      return false;

   /* VS+TCS programs might have an unknown LDS size if the input patch size is dynamic. */
   bool uses_lds =
      radv_calculate_lds_size(info, gfx_level) > 0 || (stage == MESA_SHADER_TESS_CTRL && !info->num_tess_patches);

   /* LDS is faster with CU mode. */
   return !uses_lds;
}

#if defined(USE_LIBELF)
static bool
radv_open_rtld_binary(enum amd_gfx_level gfx_level, const struct radv_shader_binary *binary,
                      struct ac_rtld_binary *rtld_binary)
{
   const char *elf_data = (const char *)((struct radv_shader_binary_rtld *)binary)->data;
   size_t elf_size = ((struct radv_shader_binary_rtld *)binary)->elf_size;

   struct ac_rtld_open_info open_info = {
      .gfx_level = gfx_level,
      .shader_type = binary->info.stage,
      .wave_size = binary->info.wave_size,
      .num_parts = 1,
      .elf_ptrs = &elf_data,
      .elf_sizes = &elf_size,
   };

   return ac_rtld_open(rtld_binary, open_info);
}
#endif

static unsigned
radv_get_inst_pref_size(const struct radv_compiler_info *compiler_info, unsigned exec_size)
{
   enum amd_gfx_level gfx_level = compiler_info->ac->gfx_level;
   unsigned prefetch_distance = compiler_info->hw.instr_prefetch_distance;

   return ac_get_instr_prefetch_size(gfx_level, prefetch_distance, exec_size);
}

static unsigned
radv_get_num_pos_exports(const struct radv_shader_info *info, unsigned *clip_dist_mask, unsigned *cull_dist_mask)
{
   unsigned num = 1;

   if (info->outinfo.writes_pointsize || info->outinfo.writes_viewport_index || info->outinfo.writes_layer ||
       info->outinfo.writes_primitive_shading_rate)
      num++;

   /* Clip and cull distances are packed by ac_nir_export_position. */
   unsigned num_clip_dist_comps = util_bitcount(info->outinfo.clip_dist_mask);
   /* Cull distances are not exported if the shader culls against them. */
   unsigned num_cull_dist_comps = info->has_ngg_culling ? 0 : util_bitcount(info->outinfo.cull_dist_mask);
   unsigned clip_cull_mask = BITFIELD_MASK(num_clip_dist_comps + num_cull_dist_comps);

   if (clip_cull_mask & 0x0f)
      num++;
   if (clip_cull_mask & 0xf0)
      num++;

   *clip_dist_mask = BITFIELD_MASK(num_clip_dist_comps);
   *cull_dist_mask = BITFIELD_RANGE(num_clip_dist_comps, num_cull_dist_comps);
   return num;
}

static void
radv_precompute_registers_hw_vs(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *info = &shader->info;
   struct radv_shader_regs *regs = &shader->regs;
   unsigned clip_dist_mask, cull_dist_mask;
   unsigned num_pos_exports = radv_get_num_pos_exports(info, &clip_dist_mask, &cull_dist_mask);

   /* VS is required to export at least one param. */
   const uint32_t nparams = MAX2(info->outinfo.param_exports, 1);
   regs->spi_vs_out_config = S_0286C4_VS_EXPORT_COUNT(nparams - 1);
   if (pdev->info.gfx_level >= GFX10) {
      regs->spi_vs_out_config |= S_0286C4_NO_PC_EXPORT(info->outinfo.param_exports == 0);
   }

   regs->spi_shader_pos_format =
      S_02870C_POS0_EXPORT_FORMAT(V_02870C_SPI_SHADER_4COMP) |
      S_02870C_POS1_EXPORT_FORMAT(num_pos_exports > 1 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE) |
      S_02870C_POS2_EXPORT_FORMAT(num_pos_exports > 2 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE) |
      S_02870C_POS3_EXPORT_FORMAT(num_pos_exports > 3 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE);

   const bool misc_vec_ena = info->outinfo.writes_pointsize || info->outinfo.writes_layer ||
                             info->outinfo.writes_viewport_index || info->outinfo.writes_primitive_shading_rate;
   const unsigned total_mask = clip_dist_mask | cull_dist_mask;

   regs->pa_cl_vs_out_cntl =
      S_02881C_USE_VTX_POINT_SIZE(info->outinfo.writes_pointsize) |
      S_02881C_USE_VTX_RENDER_TARGET_INDX(info->outinfo.writes_layer) |
      S_02881C_USE_VTX_VIEWPORT_INDX(info->outinfo.writes_viewport_index) |
      S_02881C_USE_VTX_VRS_RATE(info->outinfo.writes_primitive_shading_rate) |
      S_02881C_VS_OUT_MISC_VEC_ENA(misc_vec_ena) |
      S_02881C_VS_OUT_MISC_SIDE_BUS_ENA(misc_vec_ena || (pdev->info.gfx_level >= GFX10_3 && num_pos_exports > 1)) |
      S_02881C_VS_OUT_CCDIST0_VEC_ENA((total_mask & 0x0f) != 0) |
      S_02881C_VS_OUT_CCDIST1_VEC_ENA((total_mask & 0xf0) != 0) | total_mask << 8 | clip_dist_mask;

   if (pdev->info.gfx_level <= GFX8)
      regs->vs.vgt_reuse_off = info->outinfo.writes_viewport_index;

   unsigned late_alloc_wave64, cu_mask;
   ac_compute_late_alloc(&pdev->info, false, false, shader->config.scratch_bytes_per_wave > 0, &late_alloc_wave64,
                         &cu_mask);

   if (pdev->info.gfx_level >= GFX7) {
      regs->vs.spi_shader_pgm_rsrc3_vs =
         ac_apply_cu_en(S_00B118_CU_EN(cu_mask) | S_00B118_WAVE_LIMIT(0x3F), C_00B118_CU_EN, 0, &pdev->info);
      regs->vs.spi_shader_late_alloc_vs = S_00B11C_LIMIT(late_alloc_wave64);

      if (pdev->info.gfx_level >= GFX10) {
         const uint32_t oversub_pc_lines = late_alloc_wave64 ? pdev->info.pc_lines / 4 : 0;

         /* Without oversubscription NUM_PC_LINES(0 - 1) would fill the field; write 0. */
         regs->ge_pc_alloc = oversub_pc_lines ? S_030980_OVERSUB_EN(1) | S_030980_NUM_PC_LINES(oversub_pc_lines - 1)
                                              : 0;

         /* Required programming for tessellation (legacy pipeline only). */
         if (shader->info.stage == MESA_SHADER_TESS_EVAL) {
            regs->vgt_gs_onchip_cntl = S_028A44_ES_VERTS_PER_SUBGRP(250) | S_028A44_GS_PRIMS_PER_SUBGRP(126) |
                                       S_028A44_GS_INST_PRIMS_IN_SUBGRP(126);
         }
      }
   }
}

static void
radv_precompute_registers_hw_hs(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   struct radv_shader_regs *regs = &shader->regs;

   if (pdev->info.gfx_level < GFX11)
      return;

   unsigned inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, shader->exec_size);

   if (pdev->info.gfx_level >= GFX12) {
      regs->spi_shader_pgm_rsrc4_gs_hs =
         S_00B420_WAVE_LIMIT(0x3ff) | S_00B420_GLG_FORCE_DISABLE(1) | S_00B420_INST_PREF_SIZE(inst_pref_size);
   } else {
      regs->spi_shader_pgm_rsrc4_gs_hs = ac_apply_cu_en(
         S_00B404_INST_PREF_SIZE(inst_pref_size) | S_00B404_CU_EN(0xffff), C_00B404_CU_EN, 16, &pdev->info);
   }
}

void
radv_precompute_registers_hw_gs(struct radv_device *device, const struct radv_shader_info *es_info,
                                struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *gs_info = &shader->info;
   struct radv_shader_regs *regs = &shader->regs;

   regs->gs.vgt_esgs_ring_itemsize = es_info ? es_info->esgs_itemsize / 4 : gs_info->legacy_gs_info.esgs_itemsize / 4;

   regs->gs.vgt_gs_max_prims_per_subgroup =
      S_028A94_MAX_PRIMS_PER_SUBGROUP(gs_info->legacy_gs_info.gs_inst_prims_in_subgroup);

   regs->vgt_gs_onchip_cntl = S_028A44_ES_VERTS_PER_SUBGRP(gs_info->legacy_gs_info.es_verts_per_subgroup) |
                              S_028A44_GS_PRIMS_PER_SUBGRP(gs_info->legacy_gs_info.gs_prims_per_subgroup) |
                              S_028A44_GS_INST_PRIMS_IN_SUBGRP(gs_info->legacy_gs_info.gs_inst_prims_in_subgroup);

   const uint32_t gs_max_out_vertices = gs_info->gs.vertices_out;
   const uint8_t max_stream = gs_info->gs.num_components_per_stream[3]   ? 3
                              : gs_info->gs.num_components_per_stream[2] ? 2
                              : gs_info->gs.num_components_per_stream[1] ? 1
                                                                         : 0;
   const uint8_t *num_components = gs_info->gs.num_components_per_stream;

   uint32_t offset = num_components[0] * gs_max_out_vertices;
   regs->gs.vgt_gsvs_ring_offset[0] = offset;

   if (max_stream >= 1)
      offset += num_components[1] * gs_max_out_vertices;
   regs->gs.vgt_gsvs_ring_offset[1] = offset;

   if (max_stream >= 2)
      offset += num_components[2] * gs_max_out_vertices;
   regs->gs.vgt_gsvs_ring_offset[2] = offset;

   if (max_stream >= 3)
      offset += num_components[3] * gs_max_out_vertices;
   regs->gs.vgt_gsvs_ring_itemsize = offset;

   for (uint32_t i = 0; i < 4; i++)
      regs->gs.vgt_gs_vert_itemsize[i] = (max_stream >= i) ? num_components[i] : 0;

   const uint32_t gs_num_invocations = gs_info->gs.invocations;
   regs->gs.vgt_gs_instance_cnt = S_028B90_CNT(MIN2(gs_num_invocations, 127)) | S_028B90_ENABLE(gs_num_invocations > 0);

   regs->spi_shader_pgm_rsrc3_gs =
      ac_apply_cu_en(S_00B21C_CU_EN(0xffff) | S_00B21C_WAVE_LIMIT(0x3F), C_00B21C_CU_EN, 0, &pdev->info);

   if (ac_xclipse_spi11(&pdev->info) & AC_XCLIPSE_SPI11_GS_RSRC4) {
      /* GFX11 layout: no CU_EN(0xffff), which would set the GS wave throttle bits. */
      regs->spi_shader_pgm_rsrc4_gs_hs = S_00B204_SPI_SHADER_LATE_ALLOC_GS_GFX10(0);
   } else if (pdev->info.gfx_level >= GFX10) {
      regs->spi_shader_pgm_rsrc4_gs_hs =
         ac_apply_cu_en(S_00B204_CU_EN_GFX10(0xffff) | S_00B204_SPI_SHADER_LATE_ALLOC_GS_GFX10(0), C_00B204_CU_EN_GFX10,
                        16, &pdev->info);
   }

   regs->vgt_gs_max_vert_out = gs_info->gs.vertices_out;

   radv_get_esgs_gsvs_ring_size(device, regs, NULL, gs_info);
}

void
radv_precompute_registers_hw_ngg(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *info = &shader->info;
   const struct ac_shader_config *config = &shader->config;
   struct radv_shader_regs *regs = &shader->regs;

   const bool no_pc_export = info->outinfo.param_exports == 0 && info->outinfo.prim_param_exports == 0;
   const unsigned num_prim_params = info->outinfo.prim_param_exports;

   if (pdev->info.gfx_level >= GFX12) {
      const unsigned num_params = MAX2(info->outinfo.param_exports, 1);
      unsigned inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, shader->exec_size);

      regs->spi_vs_out_config = S_00B0C4_VS_EXPORT_COUNT(num_params - 1) | S_00B0C4_PRIM_EXPORT_COUNT(num_prim_params) |
                                S_00B0C4_NO_PC_EXPORT(no_pc_export);

      regs->spi_shader_pgm_rsrc4_gs_hs = S_00B220_SPI_SHADER_LATE_ALLOC_GS(127) | S_00B220_GLG_FORCE_DISABLE(1) |
                                         S_00B220_WAVE_LIMIT(0x3ff) | S_00B220_INST_PREF_SIZE(inst_pref_size);
   } else {
      const unsigned num_params = MAX2(info->outinfo.param_exports, 1);

      regs->spi_vs_out_config = S_0286C4_VS_EXPORT_COUNT(num_params - 1) | S_0286C4_PRIM_EXPORT_COUNT(num_prim_params) |
                                S_0286C4_NO_PC_EXPORT(no_pc_export);

      unsigned late_alloc_wave64, cu_mask;
      ac_compute_late_alloc(&pdev->info, true, info->has_ngg_culling, config->scratch_bytes_per_wave > 0,
                            &late_alloc_wave64, &cu_mask);

      regs->spi_shader_pgm_rsrc3_gs =
         ac_apply_cu_en(S_00B21C_CU_EN(cu_mask) | S_00B21C_WAVE_LIMIT(0x3F), C_00B21C_CU_EN, 0, &pdev->info);
      if ((ac_xclipse_spi11(&pdev->info) & AC_XCLIPSE_SPI11_GS_RSRC4) && ac_xclipse_gs_cu_en() >= 0) {
         regs->spi_shader_pgm_rsrc3_gs =
            (regs->spi_shader_pgm_rsrc3_gs & C_00B21C_CU_EN) | S_00B21C_CU_EN(ac_xclipse_gs_cu_en());
      }

      if (pdev->info.gfx_level >= GFX11) {
         unsigned inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, shader->exec_size);

         regs->spi_shader_pgm_rsrc4_gs_hs =
            ac_apply_cu_en(S_00B204_CU_EN_GFX11(0x1) | S_00B204_SPI_SHADER_LATE_ALLOC_GS_GFX10(late_alloc_wave64) |
                              S_00B204_INST_PREF_SIZE(inst_pref_size),
                           C_00B204_CU_EN_GFX11, 16, &pdev->info);
      } else if (ac_xclipse_spi11(&pdev->info) & AC_XCLIPSE_SPI11_GS_RSRC4) {
         /* GFX11 layout on a GFX10.3 register interface: bits 14-15 are PH_THROTTLE_EN and
          * SPI_THROTTLE_EN, so CU_EN(0xffff) must not be written. The vendor leaves bits 0-15 at 0. */
         regs->spi_shader_pgm_rsrc4_gs_hs = S_00B204_SPI_SHADER_LATE_ALLOC_GS_GFX10(late_alloc_wave64);
      } else {
         regs->spi_shader_pgm_rsrc4_gs_hs =
            ac_apply_cu_en(S_00B204_CU_EN_GFX10(0xffff) | S_00B204_SPI_SHADER_LATE_ALLOC_GS_GFX10(late_alloc_wave64),
                           C_00B204_CU_EN_GFX10, 16, &pdev->info);
      }

      uint32_t oversub_pc_lines = late_alloc_wave64 ? pdev->info.pc_lines / 4 : 0;
      if (info->has_ngg_culling) {
         unsigned oversub_factor = 2;

         if (info->outinfo.param_exports > 4)
            oversub_factor = 4;
         else if (info->outinfo.param_exports > 2)
            oversub_factor = 3;

         oversub_pc_lines *= oversub_factor;
      }

      /* Without oversubscription NUM_PC_LINES(0 - 1) would fill the field; write 0. */
      regs->ge_pc_alloc =
         oversub_pc_lines ? S_030980_OVERSUB_EN(1) | S_030980_NUM_PC_LINES(oversub_pc_lines - 1) : 0;
   }

   unsigned idx_format = V_028708_SPI_SHADER_1COMP;
   if (info->outinfo.writes_layer_per_primitive || info->outinfo.writes_viewport_index_per_primitive ||
       info->outinfo.writes_primitive_shading_rate_per_primitive)
      idx_format = V_028708_SPI_SHADER_2COMP;
   unsigned clip_dist_mask, cull_dist_mask;
   unsigned num_pos_exports = radv_get_num_pos_exports(info, &clip_dist_mask, &cull_dist_mask);

   regs->ngg.spi_shader_idx_format = S_028708_IDX0_EXPORT_FORMAT(idx_format);

   regs->spi_shader_pos_format =
      S_02870C_POS0_EXPORT_FORMAT(V_02870C_SPI_SHADER_4COMP) |
      S_02870C_POS1_EXPORT_FORMAT(num_pos_exports > 1 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE) |
      S_02870C_POS2_EXPORT_FORMAT(num_pos_exports > 2 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE) |
      S_02870C_POS3_EXPORT_FORMAT(num_pos_exports > 3 ? V_02870C_SPI_SHADER_4COMP : V_02870C_SPI_SHADER_NONE);

   const bool misc_vec_ena = info->outinfo.writes_pointsize || info->outinfo.writes_layer ||
                             info->outinfo.writes_viewport_index || info->outinfo.writes_primitive_shading_rate;
   const unsigned total_mask = clip_dist_mask | cull_dist_mask;

   regs->pa_cl_vs_out_cntl =
      S_02881C_USE_VTX_POINT_SIZE(info->outinfo.writes_pointsize) |
      S_02881C_USE_VTX_RENDER_TARGET_INDX(info->outinfo.writes_layer) |
      S_02881C_USE_VTX_VIEWPORT_INDX(info->outinfo.writes_viewport_index) |
      S_02881C_USE_VTX_VRS_RATE(info->outinfo.writes_primitive_shading_rate) |
      S_02881C_VS_OUT_MISC_VEC_ENA(misc_vec_ena) |
      S_02881C_VS_OUT_MISC_SIDE_BUS_ENA(misc_vec_ena || (pdev->info.gfx_level >= GFX10_3 && num_pos_exports > 1)) |
      S_02881C_VS_OUT_CCDIST0_VEC_ENA((total_mask & 0x0f) != 0) |
      S_02881C_VS_OUT_CCDIST1_VEC_ENA((total_mask & 0xf0) != 0) | total_mask << 8 | clip_dist_mask;

   regs->ngg.vgt_primitiveid_en =
      S_028A84_NGG_DISABLE_PROVOK_REUSE(info->stage == MESA_SHADER_VERTEX && info->outinfo.export_prim_id);

   const uint32_t gs_num_invocations = info->stage == MESA_SHADER_GEOMETRY ? info->gs.invocations : 1;

   regs->ngg.ge_max_output_per_subgroup = S_0287FC_MAX_VERTS_PER_SUBGROUP(info->ngg_info.max_out_verts);

   regs->ngg.ge_ngg_subgrp_cntl =
      S_028B4C_PRIM_AMP_FACTOR(info->ngg_info.prim_amp_factor) | S_028B4C_THDS_PER_SUBGRP(0); /* for fast launch */
   /* On the 530 a geometry shader renders nothing; every GS register offset matches the vendor but:
    *
    *     GE_NGG_SUBGRP_CNTL   vendor 0x00020004  PRIM_AMP_FACTOR=4  THDS_PER_SUBGRP=256
    *                          ours   0x00000006  PRIM_AMP_FACTOR=6  THDS_PER_SUBGRP=0
    *
    * RADV_XCLIPSE_THDS=<n> forces THDS_PER_SUBGRP, RADV_XCLIPSE_PRIMAMP=<n> forces PRIM_AMP_FACTOR. */
   {
      const char *t = getenv("RADV_XCLIPSE_THDS");
      const char *a = getenv("RADV_XCLIPSE_PRIMAMP");
      if ((t && t[0]) || (a && a[0])) {
         const unsigned thds = (t && t[0]) ? (unsigned)atoi(t)
                                           : G_028B4C_THDS_PER_SUBGRP(regs->ngg.ge_ngg_subgrp_cntl);
         const unsigned amp  = (a && a[0]) ? (unsigned)atoi(a) : info->ngg_info.prim_amp_factor;
         regs->ngg.ge_ngg_subgrp_cntl =
            S_028B4C_PRIM_AMP_FACTOR(amp) | S_028B4C_THDS_PER_SUBGRP(thds);
      }
   }

   regs->vgt_gs_instance_cnt = S_028B90_CNT(gs_num_invocations) | S_028B90_ENABLE(gs_num_invocations > 1) |
                               S_028B90_EN_MAX_VERT_OUT_PER_GS_INSTANCE(info->ngg_info.max_vert_out_per_gs_instance);

   /* With a GS the 530 vendor writes 0x0000000d (ENABLE=1, CNT=3); we write 0x00000004, the vendor's
    * non-GS value. RADV_XCLIPSE_GSICNT=<hex>. */
   {
      const char *e = getenv("RADV_XCLIPSE_GSICNT");
      if (e && e[0])
         regs->vgt_gs_instance_cnt = (uint32_t)strtoul(e, NULL, 0);
   }

   if (pdev->info.gfx_level >= GFX11) {
      /* This should be <= 252 for performance on Gfx11. 256 works too but is slower. */
      const uint32_t max_prim_grp_size = pdev->info.gfx_level >= GFX12 ? 256 : 252;

      regs->ngg.ge_cntl = S_03096C_PRIMS_PER_SUBGRP(info->ngg_info.max_gsprims) |
                          S_03096C_VERTS_PER_SUBGRP(info->ngg_info.hw_max_esverts) |
                          S_03096C_PRIM_GRP_SIZE_GFX11(max_prim_grp_size) |
                          S_03096C_DIS_PG_SIZE_ADJUST_FOR_STRIP(pdev->info.gfx_level >= GFX12);
   } else {
      regs->ngg.ge_cntl = S_03096C_PRIM_GRP_SIZE_GFX10(info->ngg_info.max_gsprims) |
                          S_03096C_VERT_GRP_SIZE(info->ngg_info.hw_max_esverts);

      regs->vgt_gs_onchip_cntl = S_028A44_ES_VERTS_PER_SUBGRP(info->ngg_info.hw_max_esverts) |
                                 S_028A44_GS_PRIMS_PER_SUBGRP(info->ngg_info.max_gsprims) |
                                 S_028A44_GS_INST_PRIMS_IN_SUBGRP(info->ngg_info.max_gsprims * gs_num_invocations);
   }

   regs->vgt_gs_max_vert_out = info->gs.vertices_out;
}

static void
radv_precompute_registers_hw_ms(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *info = &shader->info;
   struct radv_shader_regs *regs = &shader->regs;

   radv_precompute_registers_hw_ngg(device, shader);

   regs->vgt_gs_max_vert_out = pdev->info.gfx_level >= GFX11 ? info->ngg_info.max_out_verts : info->workgroup_size;

   regs->ngg.ms.spi_shader_gs_meshlet_dim = S_00B2B0_MESHLET_NUM_THREAD_X(info->cs.block_size[0] - 1) |
                                            S_00B2B0_MESHLET_NUM_THREAD_Y(info->cs.block_size[1] - 1) |
                                            S_00B2B0_MESHLET_NUM_THREAD_Z(info->cs.block_size[2] - 1) |
                                            S_00B2B0_MESHLET_THREADGROUP_SIZE(info->workgroup_size - 1);

   regs->ngg.ms.spi_shader_gs_meshlet_exp_alloc =
      S_00B2B4_MAX_EXP_VERTS(info->ngg_info.max_out_verts) | S_00B2B4_MAX_EXP_PRIMS(info->ngg_info.prim_amp_factor);

   if (pdev->info.gfx_level >= GFX12) {
      const bool derivative_group_quads = info->cs.derivative_group == DERIVATIVE_GROUP_QUADS;

      regs->ngg.ms.spi_shader_gs_meshlet_ctrl =
         S_00B2B8_INTERLEAVE_BITS_X(derivative_group_quads) | S_00B2B8_INTERLEAVE_BITS_Y(derivative_group_quads);
   }
}

static void
radv_precompute_registers_hw_fs(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *info = &shader->info;
   struct radv_shader_regs *regs = &shader->regs;

   unsigned conservative_z_export = V_02880C_EXPORT_ANY_Z;
   if (info->ps.depth_layout == FRAG_DEPTH_LAYOUT_GREATER)
      conservative_z_export = V_02880C_EXPORT_GREATER_THAN_Z;
   else if (info->ps.depth_layout == FRAG_DEPTH_LAYOUT_LESS)
      conservative_z_export = V_02880C_EXPORT_LESS_THAN_Z;

   const unsigned z_order =
      info->ps.early_fragment_test || !info->ps.writes_memory ? V_02880C_EARLY_Z_THEN_LATE_Z : V_02880C_LATE_Z;

   /* It shouldn't be needed to export gl_SampleMask when MSAA is disabled, but this appears to break Project Cars
    * (DXVK). See https://bugs.freedesktop.org/show_bug.cgi?id=109401
    */
   const bool mask_export_enable = info->ps.writes_sample_mask;
   const bool disable_rbplus = pdev->info.has_rbplus && !pdev->info.rbplus_allowed;

   regs->ps.db_shader_control =
      S_02880C_KILL_ENABLE(info->ps.can_discard) | S_02880C_CONSERVATIVE_Z_EXPORT(conservative_z_export) |
      S_02880C_Z_ORDER(z_order) | S_02880C_DEPTH_BEFORE_SHADER(info->ps.early_fragment_test) |
      S_02880C_PRE_SHADER_DEPTH_COVERAGE_ENABLE(info->ps.post_depth_coverage) |
      S_02880C_EXEC_ON_HIER_FAIL(info->ps.writes_memory) | S_02880C_EXEC_ON_NOOP(info->ps.writes_memory) |
      S_02880C_DUAL_QUAD_DISABLE(disable_rbplus) | S_02880C_PRIMITIVE_ORDERED_PIXEL_SHADER(info->ps.pops);

   if (!info->ps.has_epilog) {
      regs->ps.db_shader_control |= S_02880C_Z_EXPORT_ENABLE(info->ps.writes_z) |
                                    S_02880C_STENCIL_TEST_VAL_EXPORT_ENABLE(info->ps.writes_stencil) |
                                    S_02880C_MASK_EXPORT_ENABLE(mask_export_enable);
   }

   if (pdev->info.gfx_level >= GFX12) {
      regs->ps.spi_ps_in_control = S_028640_PS_W32_EN(info->wave_size == 32);
      regs->ps.spi_gs_out_config_ps = S_00B0C4_NUM_INTERP(info->ps.num_inputs);

      unsigned inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, shader->exec_size);
      regs->ps.spi_shader_pgm_rsrc4_ps =
         S_00B01C_WAVE_LIMIT_GFX12(0x3FF) | S_00B01C_LDS_GROUP_SIZE_GFX12(1) | S_00B01C_INST_PREF_SIZE(inst_pref_size);

      if (info->ps.depth_layout == FRAG_DEPTH_LAYOUT_GREATER)
         regs->ps.pa_sc_hisz_control |= S_028BBC_CONSERVATIVE_Z_EXPORT(V_028BBC_EXPORT_GREATER_THAN_Z);
      else if (info->ps.depth_layout == FRAG_DEPTH_LAYOUT_LESS)
         regs->ps.pa_sc_hisz_control |= S_028BBC_CONSERVATIVE_Z_EXPORT(V_028BBC_EXPORT_LESS_THAN_Z);
   } else {
      /* GFX11 workaround when there are no PS inputs but LDS is used. */
      const bool param_gen = pdev->info.gfx_level == GFX11 && !info->ps.num_inputs && shader->config.lds_size;

      regs->ps.spi_ps_in_control = S_0286D8_PS_W32_EN(info->wave_size == 32) | S_0286D8_PARAM_GEN(param_gen);

      /* Can't precompute NUM_INTERP on GFX10.3 because per-primititve attributes
       * are tracked separately in NUM_PRIM_INTERP.
       */
      if (pdev->info.gfx_level != GFX10_3) {
         regs->ps.spi_ps_in_control |= S_0286D8_NUM_INTERP(info->ps.num_inputs);
      }

      if (pdev->info.gfx_level >= GFX11) {
         unsigned inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, shader->exec_size);

         unsigned cu_mask_ps = ac_gfx103_get_cu_mask_ps(&pdev->info);

         regs->ps.spi_shader_pgm_rsrc4_ps =
            ac_apply_cu_en(S_00B004_CU_EN(cu_mask_ps >> 16) | S_00B004_INST_PREF_SIZE(inst_pref_size), C_00B004_CU_EN,
                           16, &pdev->info);
      }

      /* A group of pixel shader waves shares its extra LDS on the Xclipse 950. With LDS_GROUP_SIZE = 1, the value
       * of the preamble, shaders with extra LDS hang there (ray queries). The vendor writes the register for every
       * pixel shader too, with 0 if there is extra LDS. It never writes it on the 960, where 1 is untested. It
       * keeps 1 on the 920, and that works.
       */
      if (pdev->info.xclipse_model == AC_XCLIPSE_950 || pdev->info.xclipse_model == AC_XCLIPSE_960)
         regs->ps.spi_shader_pgm_rsrc3_ps = ac_get_spi_shader_pgm_rsrc3_ps(&pdev->info, shader->config.lds_size > 0);

      if (pdev->info.gfx_level >= GFX9 && pdev->info.gfx_level < GFX11)
         regs->ps.pa_sc_shader_control = S_028C40_LOAD_COLLISION_WAVEID(info->ps.pops);
   }

   regs->ps.spi_shader_z_format = ac_get_spi_shader_z_format(
      info->ps.writes_z, info->ps.writes_stencil, info->ps.writes_sample_mask, info->ps.writes_mrt0_alpha_to_mrtz);
}

static void
radv_precompute_registers_hw_cs(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *info = &shader->info;
   struct radv_shader_regs *regs = &shader->regs;

   regs->cs.compute_resource_limits = radv_get_compute_resource_limits(pdev, info);
   if (pdev->info.gfx_level >= GFX12) {
      regs->cs.compute_num_thread_x = S_00B81C_NUM_THREAD_FULL_GFX12(info->cs.block_size[0]);
      regs->cs.compute_num_thread_y = S_00B820_NUM_THREAD_FULL_GFX12(info->cs.block_size[1]);

      if (info->cs.derivative_group == DERIVATIVE_GROUP_QUADS) {
         regs->cs.compute_num_thread_x |= S_00B81C_INTERLEAVE_BITS_X(1);
         regs->cs.compute_num_thread_y |= S_00B820_INTERLEAVE_BITS_Y(1);
      }
   } else {
      regs->cs.compute_num_thread_x = S_00B81C_NUM_THREAD_FULL_GFX6(info->cs.block_size[0]);
      regs->cs.compute_num_thread_y = S_00B820_NUM_THREAD_FULL_GFX6(info->cs.block_size[1]);
   }
   regs->cs.compute_num_thread_z = S_00B824_NUM_THREAD_FULL(info->cs.block_size[2]);
}

static void
radv_precompute_registers_pgm(const struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const enum amd_gfx_level gfx_level = pdev->info.gfx_level;
   const struct radv_shader_info *info = &shader->info;
   enum ac_hw_stage hw_stage = radv_select_hw_stage(info, gfx_level);

   /* Special case for merged shaders compiled separately with ESO on GFX9+. */
   if (info->merged_shader_compiled_separately) {
      if (info->stage == MESA_SHADER_VERTEX && info->next_stage == MESA_SHADER_TESS_CTRL) {
         hw_stage = AC_HW_HULL_SHADER;
      } else if ((info->stage == MESA_SHADER_VERTEX || info->stage == MESA_SHADER_TESS_EVAL) &&
                 info->next_stage == MESA_SHADER_GEOMETRY) {
         hw_stage = info->is_ngg ? AC_HW_NEXT_GEN_GEOMETRY_SHADER : AC_HW_LEGACY_GEOMETRY_SHADER;
      }
   }

   struct radv_shader_regs *regs = &shader->regs;
   switch (hw_stage) {
   case AC_HW_NEXT_GEN_GEOMETRY_SHADER:
      assert(gfx_level >= GFX10);
      if (gfx_level >= GFX12) {
         regs->pgm_lo = R_00B224_SPI_SHADER_PGM_LO_ES;
      } else {
         regs->pgm_lo = R_00B320_SPI_SHADER_PGM_LO_ES;
      }

      if (gfx_level >= GFX12) {
         regs->pgm_rsrc4 = R_00B220_SPI_SHADER_PGM_RSRC4_GS;
      } else if (gfx_level >= GFX11) {
         regs->pgm_rsrc4 = R_00B204_SPI_SHADER_PGM_RSRC4_GS;
      }

      regs->pgm_rsrc1 = R_00B228_SPI_SHADER_PGM_RSRC1_GS;
      regs->pgm_rsrc2 = R_00B22C_SPI_SHADER_PGM_RSRC2_GS;
      break;
   case AC_HW_LEGACY_GEOMETRY_SHADER:
      assert(gfx_level < GFX11);
      if (gfx_level >= GFX10) {
         regs->pgm_lo = R_00B320_SPI_SHADER_PGM_LO_ES;
      } else if (gfx_level >= GFX9) {
         regs->pgm_lo = R_00B210_SPI_SHADER_PGM_LO_ES;
      } else {
         regs->pgm_lo = R_00B220_SPI_SHADER_PGM_LO_GS;
      }

      regs->pgm_rsrc1 = R_00B228_SPI_SHADER_PGM_RSRC1_GS;
      regs->pgm_rsrc2 = R_00B22C_SPI_SHADER_PGM_RSRC2_GS;
      break;
   case AC_HW_EXPORT_SHADER:
      assert(gfx_level < GFX9);
      regs->pgm_lo = R_00B320_SPI_SHADER_PGM_LO_ES;
      regs->pgm_rsrc1 = R_00B328_SPI_SHADER_PGM_RSRC1_ES;
      regs->pgm_rsrc2 = R_00B32C_SPI_SHADER_PGM_RSRC2_ES;
      break;
   case AC_HW_LOCAL_SHADER:
      assert(gfx_level < GFX9);
      regs->pgm_lo = R_00B520_SPI_SHADER_PGM_LO_LS;
      regs->pgm_rsrc1 = R_00B528_SPI_SHADER_PGM_RSRC1_LS;
      regs->pgm_rsrc2 = R_00B52C_SPI_SHADER_PGM_RSRC2_LS;
      break;
   case AC_HW_HULL_SHADER:
      if (gfx_level >= GFX12) {
         regs->pgm_lo = R_00B424_SPI_SHADER_PGM_LO_LS;
      } else if (gfx_level >= GFX10) {
         regs->pgm_lo = R_00B520_SPI_SHADER_PGM_LO_LS;
      } else if (gfx_level >= GFX9) {
         regs->pgm_lo = R_00B410_SPI_SHADER_PGM_LO_LS;
      } else {
         regs->pgm_lo = R_00B420_SPI_SHADER_PGM_LO_HS;
      }

      if (gfx_level >= GFX12) {
         regs->pgm_rsrc4 = R_00B420_SPI_SHADER_PGM_RSRC4_HS;
      } else if (gfx_level >= GFX11) {
         regs->pgm_rsrc4 = R_00B404_SPI_SHADER_PGM_RSRC4_HS;
      }

      regs->pgm_rsrc1 = R_00B428_SPI_SHADER_PGM_RSRC1_HS;
      regs->pgm_rsrc2 = R_00B42C_SPI_SHADER_PGM_RSRC2_HS;
      break;
   case AC_HW_VERTEX_SHADER:
      assert(gfx_level < GFX11);
      regs->pgm_lo = R_00B120_SPI_SHADER_PGM_LO_VS;
      regs->pgm_rsrc1 = R_00B128_SPI_SHADER_PGM_RSRC1_VS;
      regs->pgm_rsrc2 = R_00B12C_SPI_SHADER_PGM_RSRC2_VS;
      break;
   case AC_HW_PIXEL_SHADER:
      regs->pgm_lo = R_00B020_SPI_SHADER_PGM_LO_PS;
      regs->pgm_rsrc1 = R_00B028_SPI_SHADER_PGM_RSRC1_PS;
      regs->pgm_rsrc2 = R_00B02C_SPI_SHADER_PGM_RSRC2_PS;
      break;
   case AC_HW_COMPUTE_SHADER:
      regs->pgm_lo = R_00B830_COMPUTE_PGM_LO;
      regs->pgm_rsrc1 = R_00B848_COMPUTE_PGM_RSRC1;
      regs->pgm_rsrc2 = R_00B84C_COMPUTE_PGM_RSRC2;
      regs->pgm_rsrc3 = R_00B8A0_COMPUTE_PGM_RSRC3;
      break;
   default:
      UNREACHABLE("invalid hw stage");
      break;
   }
}

static void
radv_precompute_registers(struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_shader_info *info = &shader->info;

   radv_precompute_registers_pgm(device, shader);

   switch (info->stage) {
   case MESA_SHADER_VERTEX:
      if (!info->vs.as_es) {
         if (info->vs.as_ls && pdev->info.gfx_level >= GFX9) {
            radv_precompute_registers_hw_hs(device, shader);
         } else if (info->is_ngg) {
            radv_precompute_registers_hw_ngg(device, shader);
         } else {
            radv_precompute_registers_hw_vs(device, shader);
         }
      }
      break;
   case MESA_SHADER_TESS_CTRL: {
      radv_precompute_registers_hw_hs(device, shader);
      break;
   }
   case MESA_SHADER_TESS_EVAL:
      if (!info->tes.as_es) {
         if (info->is_ngg) {
            radv_precompute_registers_hw_ngg(device, shader);
         } else {
            radv_precompute_registers_hw_vs(device, shader);
         }
      }
      break;
   case MESA_SHADER_GEOMETRY:
      if (info->is_ngg) {
         radv_precompute_registers_hw_ngg(device, shader);
      } else {
         radv_precompute_registers_hw_gs(device, NULL, shader);
      }
      break;
   case MESA_SHADER_MESH:
      radv_precompute_registers_hw_ms(device, shader);
      break;
   case MESA_SHADER_FRAGMENT:
      radv_precompute_registers_hw_fs(device, shader);
      break;
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_TASK:
      radv_precompute_registers_hw_cs(device, shader);
      break;
   default:
      break;
   }
}

static bool
radv_postprocess_binary_config(const struct radv_compiler_info *compiler_info, struct radv_shader_binary *binary,
                               const struct radv_shader_args *args)
{
   enum amd_gfx_level gfx_level = compiler_info->ac->gfx_level;
   struct ac_shader_config *config = &binary->config;
   unsigned exec_size;

   if (binary->type == RADV_BINARY_TYPE_RTLD) {
#if !defined(USE_LIBELF)
      return false;
#else
      struct ac_rtld_binary rtld_binary = {0};
      rtld_binary.options.exact_float_mode = !compiler_info->key.use_llvm;

      if (!radv_open_rtld_binary(compiler_info->ac->gfx_level, binary, &rtld_binary)) {
         return false;
      }

      exec_size = rtld_binary.exec_size;

      if (!ac_rtld_read_config(compiler_info->ac, &rtld_binary, config)) {
         ac_rtld_close(&rtld_binary);
         return false;
      }

      /* Calculate LDS allocation requirements. The ELF's LDS size can be too small for LLVM, but ACO might use LDS for
       * VGPR spilling. */
      unsigned lds_size = radv_calculate_lds_size(&binary->info, compiler_info->ac->gfx_level);
      config->lds_size = MAX2(config->lds_size, lds_size);

      ac_rtld_close(&rtld_binary);
#endif
   } else {
      struct radv_shader_binary_legacy *bin = (struct radv_shader_binary_legacy *)binary;

      exec_size = bin->exec_size;
   }

   const struct radv_shader_info *info = &binary->info;
   mesa_shader_stage stage = binary->info.stage;
   bool scratch_enabled = config->scratch_bytes_per_wave > 0;
   const bool trap_enabled = compiler_info->debug.trap_enabled;
   /* On GFX12, TRAP_PRESENT doesn't exist for compute shaders and it's enabled by default. */
   const enum ac_hw_stage hw_stage = radv_select_hw_stage(info, gfx_level);
   const bool trap_present = trap_enabled && (gfx_level < GFX12 || hw_stage != AC_HW_COMPUTE_SHADER);
   unsigned vgpr_comp_cnt = 0;
   unsigned num_input_vgprs = args->ac.num_vgprs_used;

   if (stage == MESA_SHADER_FRAGMENT) {
      num_input_vgprs = ac_get_fs_input_vgpr_cnt(config);
   }

   unsigned num_vgprs = MAX2(config->num_vgprs, num_input_vgprs);
   /* +2 for the ring offsets, +3 for scratch wave offset and VCC */
   unsigned num_sgprs = MAX2(config->num_sgprs, args->ac.num_sgprs_used + 2 + 3);
   unsigned num_shared_vgprs = config->num_shared_vgprs;
   /* shared VGPRs are introduced in Navi and are allocated in blocks of 8 (RDNA ref 3.6.5) */
   assert((gfx_level >= GFX10 && num_shared_vgprs % 8 == 0) || (gfx_level < GFX10 && num_shared_vgprs == 0));
   unsigned num_shared_vgpr_blocks = num_shared_vgprs / 8;
   unsigned excp_en = 0, excp_en_msb = 0;
   bool dx10_clamp = gfx_level < GFX11_7;

   config->num_vgprs = num_vgprs;
   config->num_sgprs = num_sgprs;
   config->num_shared_vgprs = num_shared_vgprs;

   config->rsrc2 = S_00B12C_USER_SGPR(args->num_user_sgprs) | S_00B12C_SCRATCH_EN(scratch_enabled) |
                   S_00B12C_TRAP_PRESENT(trap_present);

   if (trap_enabled) {
      /* Configure the shader exceptions like memory violation, etc. */
      if (compiler_info->debug.trap_excp_flags & RADV_TRAP_EXCP_MEM_VIOL) {
         excp_en |= 1 << 8;     /* for the graphics stages */
         excp_en_msb |= 1 << 1; /* for the compute stage */
      }

      if (compiler_info->debug.trap_excp_flags & RADV_TRAP_EXCP_FLOAT_DIV_BY_ZERO)
         excp_en |= 1 << 2;
      if (compiler_info->debug.trap_excp_flags & RADV_TRAP_EXCP_FLOAT_OVERFLOW)
         excp_en |= 1 << 3;
      if (compiler_info->debug.trap_excp_flags & RADV_TRAP_EXCP_FLOAT_UNDERFLOW)
         excp_en |= 1 << 4;

      if (compiler_info->debug.trap_excp_flags &
          (RADV_TRAP_EXCP_FLOAT_DIV_BY_ZERO | RADV_TRAP_EXCP_FLOAT_OVERFLOW | RADV_TRAP_EXCP_FLOAT_UNDERFLOW)) {
         /* It seems needed to disable DX10_CLAMP, otherwise the float exceptions aren't thrown. */
         dx10_clamp = false;
      }
   }

   if (gfx_level < GFX11) {
      config->rsrc2 |= S_00B12C_SO_BASE0_EN(!!info->so.strides[0]) | S_00B12C_SO_BASE1_EN(!!info->so.strides[1]) |
                       S_00B12C_SO_BASE2_EN(!!info->so.strides[2]) | S_00B12C_SO_BASE3_EN(!!info->so.strides[3]) |
                       S_00B12C_SO_EN(!!info->so.enabled_stream_buffers_mask);
   }

   /* Xclipse: MEM_ORDERED=1 on every stage, as Mesa 26.3 did (radv_mem_ordered()). 27.0 takes the
    * bit from ACO, which clears it unless a wait mixes vmem types; that model is RDNA3's return
    * ordering, and the A55 (530) freezes came back with 27.0 together with MEM_ORDERED=0. */
   /* Do not offer a knob to clear it: an A/B with MEM_ORDERED=0 preceded a whole-device crash of
    * the S26+ (960) on 2026-11-17. */
   if (compiler_info->ac->desc_gfx_level != compiler_info->ac->gfx_level)
      config->mem_ordered = true;

   config->rsrc1 = S_00B848_VGPRS((num_vgprs - 1) / (info->wave_size == 32 ? 8 : 4)) | S_00B848_DX10_CLAMP(dx10_clamp) |
                   S_00B848_FLOAT_MODE(config->float_mode);

   if (gfx_level >= GFX10) {
      config->rsrc2 |= S_00B22C_USER_SGPR_MSB_GFX10(args->num_user_sgprs >> 5);
   } else {
      config->rsrc1 |= S_00B228_SGPRS((num_sgprs - 1) / 8);
      config->rsrc2 |= S_00B22C_USER_SGPR_MSB_GFX9(args->num_user_sgprs >> 5);
   }

   mesa_shader_stage es_stage = MESA_SHADER_NONE;
   if (gfx_level >= GFX9) {
      es_stage = stage == MESA_SHADER_GEOMETRY ? info->gs.es_type : stage;
   }

   if (info->merged_shader_compiled_separately) {
      /* Update the stage for merged shaders compiled separately with ESO on GFX9+. */
      if (stage == MESA_SHADER_VERTEX && info->vs.as_ls) {
         stage = MESA_SHADER_TESS_CTRL;
      } else if (stage == MESA_SHADER_VERTEX && info->vs.as_es) {
         es_stage = MESA_SHADER_VERTEX;
         stage = MESA_SHADER_GEOMETRY;
      } else if (stage == MESA_SHADER_TESS_EVAL && info->tes.as_es) {
         es_stage = MESA_SHADER_TESS_EVAL;
         stage = MESA_SHADER_GEOMETRY;
      }
   }

   assert(config->lds_size <= compiler_info->ac->lds_size_per_workgroup);
   unsigned lds_alloc = ac_shader_encode_lds_size(config->lds_size, gfx_level, stage);

   switch (stage) {
   case MESA_SHADER_TESS_EVAL:
      if (info->is_ngg) {
         if (gfx_level >= GFX10 && gfx_level <= GFX11_7)
            config->rsrc1 |= S_00B228_MEM_ORDERED(config->mem_ordered);
         config->rsrc2 |= S_00B22C_OC_LDS_EN(1) | S_00B22C_EXCP_EN(excp_en);
      } else if (info->tes.as_es) {
         assert(gfx_level <= GFX8);
         vgpr_comp_cnt = info->uses_prim_id ? 3 : 2;

         config->rsrc2 |= S_00B12C_OC_LDS_EN(1) | S_00B12C_EXCP_EN(excp_en);
      } else {
         bool enable_prim_id = info->outinfo.export_prim_id || info->uses_prim_id;
         vgpr_comp_cnt = enable_prim_id ? 3 : 2;

         if (gfx_level >= GFX10 && gfx_level <= GFX11_7)
            config->rsrc1 |= S_00B128_MEM_ORDERED(config->mem_ordered);
         config->rsrc2 |= S_00B12C_OC_LDS_EN(1) | S_00B12C_EXCP_EN(excp_en);
      }
      config->rsrc2 |= S_00B22C_SHARED_VGPR_CNT(num_shared_vgpr_blocks);
      break;
   case MESA_SHADER_TESS_CTRL:
      if (gfx_level >= GFX9) {
         /* We need at least 2 components for LS.
          * VGPR0-3: (VertexID, RelAutoindex, InstanceID / StepRate0, InstanceID).
          * StepRate0 is set to 1. so that VGPR3 doesn't have to be loaded.
          */
         if (gfx_level >= GFX10) {
            if (info->vs.needs_instance_id) {
               vgpr_comp_cnt = gfx_level >= GFX12 ? 1 : 3;
            } else if (gfx_level <= GFX10_3) {
               vgpr_comp_cnt = 1;
            }
            config->rsrc2 |= S_00B42C_EXCP_EN_GFX6(excp_en);
         } else {
            vgpr_comp_cnt = info->vs.needs_instance_id ? 2 : 1;
            config->rsrc2 |= S_00B42C_EXCP_EN_GFX9(excp_en);
         }
      } else {
         config->rsrc2 |= S_00B12C_OC_LDS_EN(1) | S_00B12C_EXCP_EN(excp_en);
      }
      if (gfx_level >= GFX10 && gfx_level <= GFX11_7)
         config->rsrc1 |= S_00B428_MEM_ORDERED(config->mem_ordered);
      config->rsrc1 |= S_00B428_WGP_MODE(config->wgp_mode);
      config->rsrc2 |= S_00B42C_SHARED_VGPR_CNT(num_shared_vgpr_blocks);
      break;
   case MESA_SHADER_VERTEX:
      if (info->is_ngg) {
         if (gfx_level >= GFX10 && gfx_level <= GFX11_7)
            config->rsrc1 |= S_00B228_MEM_ORDERED(config->mem_ordered);
      } else if (info->vs.as_ls) {
         assert(gfx_level <= GFX8);
         /* We need at least 2 components for LS.
          * VGPR0-3: (VertexID, RelAutoindex, InstanceID / StepRate0, InstanceID).
          * StepRate0 is set to 1. so that VGPR3 doesn't have to be loaded.
          *
          * On GFX12, InstanceID is in VGPR1.
          */
         vgpr_comp_cnt = info->vs.needs_instance_id ? 2 : 1;
      } else if (info->vs.as_es) {
         assert(gfx_level <= GFX8);
         /* VGPR0-3: (VertexID, InstanceID / StepRate0, ...) */
         vgpr_comp_cnt = info->vs.needs_instance_id ? 1 : 0;
      } else {
         /* VGPR0-3: (VertexID, InstanceID / StepRate0, PrimID, InstanceID)
          * If PrimID is disabled. InstanceID / StepRate1 is loaded instead.
          * StepRate0 is set to 1. so that VGPR3 doesn't have to be loaded.
          */
         if (info->vs.needs_instance_id && gfx_level >= GFX10) {
            vgpr_comp_cnt = 3;
         } else if (info->outinfo.export_prim_id) {
            vgpr_comp_cnt = 2;
         } else if (info->vs.needs_instance_id) {
            vgpr_comp_cnt = 1;
         } else {
            vgpr_comp_cnt = 0;
         }

         if (gfx_level >= GFX10 && gfx_level <= GFX11_7)
            config->rsrc1 |= S_00B128_MEM_ORDERED(config->mem_ordered);
      }
      config->rsrc2 |= S_00B12C_SHARED_VGPR_CNT(num_shared_vgpr_blocks) | S_00B12C_EXCP_EN(excp_en);
      break;
   case MESA_SHADER_MESH:
      if (gfx_level >= GFX10 && gfx_level <= GFX11_7)
         config->rsrc1 |= S_00B228_MEM_ORDERED(config->mem_ordered);
      config->rsrc2 |= S_00B12C_SHARED_VGPR_CNT(num_shared_vgpr_blocks) | S_00B12C_EXCP_EN(excp_en);
      break;
   case MESA_SHADER_FRAGMENT:
      if (gfx_level >= GFX10 && gfx_level <= GFX11_7)
         config->rsrc1 |= S_00B028_MEM_ORDERED(config->mem_ordered);
      config->rsrc1 |= S_00B028_LOAD_PROVOKING_VTX(info->ps.load_provoking_vtx);
      config->rsrc2 |= S_00B02C_SHARED_VGPR_CNT(num_shared_vgpr_blocks) | S_00B02C_EXCP_EN(excp_en) |
                       S_00B02C_LOAD_COLLISION_WAVEID(info->ps.pops && gfx_level < GFX11) |
                       S_00B02C_EXTRA_LDS_SIZE(lds_alloc);
      break;
   case MESA_SHADER_GEOMETRY:
      if (gfx_level >= GFX10 && gfx_level <= GFX11_7)
         config->rsrc1 |= S_00B228_MEM_ORDERED(config->mem_ordered);
      config->rsrc2 |= S_00B22C_SHARED_VGPR_CNT(num_shared_vgpr_blocks) | S_00B22C_EXCP_EN(excp_en);
      break;
   case MESA_SHADER_RAYGEN:
   case MESA_SHADER_CLOSEST_HIT:
   case MESA_SHADER_MISS:
   case MESA_SHADER_CALLABLE:
   case MESA_SHADER_INTERSECTION:
   case MESA_SHADER_ANY_HIT:
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_TASK:
      if (gfx_level >= GFX10 && gfx_level <= GFX11_7)
         config->rsrc1 |= S_00B848_MEM_ORDERED(config->mem_ordered);
      config->rsrc1 |= S_00B848_WGP_MODE(config->wgp_mode);
      config->rsrc2 |= S_00B84C_TGID_X_EN(info->cs.uses_block_id[0]) | S_00B84C_TGID_Y_EN(info->cs.uses_block_id[1]) |
                       S_00B84C_TGID_Z_EN(info->cs.uses_block_id[2]) |
                       S_00B84C_TIDIG_COMP_CNT(info->cs.uses_thread_id[2]   ? 2
                                               : info->cs.uses_thread_id[1] ? 1
                                                                            : 0) |
                       S_00B84C_TG_SIZE_EN(info->cs.uses_local_invocation_idx) | S_00B84C_LDS_SIZE(lds_alloc) |
                       S_00B84C_EXCP_EN(excp_en) | S_00B84C_EXCP_EN_MSB(excp_en_msb);
      config->rsrc3 |= S_00B8A0_SHARED_VGPR_CNT(num_shared_vgpr_blocks);

      if (gfx_level >= GFX12)
         config->rsrc3 |= S_00B8A0_INST_PREF_SIZE_GFX12(radv_get_inst_pref_size(compiler_info, exec_size));
      else if (gfx_level >= GFX11)
         config->rsrc3 |= S_00B8A0_INST_PREF_SIZE_GFX11(radv_get_inst_pref_size(compiler_info, exec_size));

      break;
   default:
      UNREACHABLE("unsupported shader type");
      break;
   }

   if (gfx_level >= GFX10 && info->is_ngg &&
       (stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_TESS_EVAL || stage == MESA_SHADER_GEOMETRY ||
        stage == MESA_SHADER_MESH)) {
      unsigned gs_vgpr_comp_cnt, es_vgpr_comp_cnt;

      /* VGPR5-8: (VertexID, UserVGPR0, UserVGPR1, UserVGPR2 / InstanceID)
       *
       * On GFX12, InstanceID is in VGPR1.
       */
      if (es_stage == MESA_SHADER_VERTEX) {
         if (info->vs.needs_instance_id) {
            es_vgpr_comp_cnt = gfx_level >= GFX12 ? 1 : 3;
         } else {
            es_vgpr_comp_cnt = 0;
         }
      } else if (es_stage == MESA_SHADER_TESS_EVAL) {
         bool enable_prim_id = info->outinfo.export_prim_id || info->uses_prim_id;
         es_vgpr_comp_cnt = enable_prim_id ? 3 : 2;
      } else if (es_stage == MESA_SHADER_MESH) {
         es_vgpr_comp_cnt = 0;
      } else {
         UNREACHABLE("Unexpected ES shader stage");
      }

      if (stage == MESA_SHADER_MESH && compiler_info->ac->gfx_level >= GFX11) {
         /* Only VGPR0 is used for X/Y/Z local invocation ID */
         gs_vgpr_comp_cnt = 0;
      } else if (gfx_level >= GFX12) {
         if (info->gs.vertices_in >= 4) {
            gs_vgpr_comp_cnt = 2; /* VGPR2 contains offsets 3-5 */
         } else if (info->uses_prim_id ||
                    (es_stage == MESA_SHADER_VERTEX &&
                     (info->outinfo.export_prim_id || info->outinfo.export_prim_id_per_primitive))) {
            gs_vgpr_comp_cnt = 1; /* VGPR1 contains PrimitiveID. */
         } else {
            gs_vgpr_comp_cnt = 0; /* VGPR0 contains offsets 0-2, GS invocation ID. */
         }
      } else {
         /* GS vertex offsets in NGG:
          * - in passthrough mode, they are all packed into VGPR0
          * - in the default mode: VGPR0: offsets 0, 1; VGPR1: offsets 2, 3
          *
          * The vertex offset 2 is always needed when NGG isn't in passthrough mode
          * and uses triangle input primitives, including with NGG culling.
          */
         bool need_gs_vtx_offset2 = !info->is_ngg_passthrough || info->gs.vertices_in >= 3;

         /* TES only needs vertex offset 2 for triangles or quads. */
         if (stage == MESA_SHADER_TESS_EVAL)
            need_gs_vtx_offset2 &= info->tes._primitive_mode == TESS_PRIMITIVE_TRIANGLES ||
                                   info->tes._primitive_mode == TESS_PRIMITIVE_QUADS;

         if (info->uses_invocation_id) {
            gs_vgpr_comp_cnt = 3; /* VGPR3 contains InvocationID. */
         } else if (info->uses_prim_id ||
                    (es_stage == MESA_SHADER_VERTEX &&
                     (info->outinfo.export_prim_id || info->outinfo.export_prim_id_per_primitive))) {
            gs_vgpr_comp_cnt = 2; /* VGPR2 contains PrimitiveID. */
         } else if (need_gs_vtx_offset2) {
            gs_vgpr_comp_cnt = 1; /* VGPR1 contains offsets 2, 3 */
         } else {
            gs_vgpr_comp_cnt = 0; /* VGPR0 contains offsets 0, 1 (or passthrough prim) */
         }
      }

      config->rsrc1 |= S_00B228_GS_VGPR_COMP_CNT(gs_vgpr_comp_cnt) | S_00B228_WGP_MODE(config->wgp_mode);
      config->rsrc2 |= S_00B22C_ES_VGPR_COMP_CNT(es_vgpr_comp_cnt) | S_00B22C_LDS_SIZE(lds_alloc) |
                       S_00B22C_OC_LDS_EN(es_stage == MESA_SHADER_TESS_EVAL);
   } else if (gfx_level >= GFX9 && stage == MESA_SHADER_GEOMETRY) {
      unsigned gs_vgpr_comp_cnt, es_vgpr_comp_cnt;

      if (es_stage == MESA_SHADER_VERTEX) {
         /* VGPR0-3: (VertexID, InstanceID / StepRate0, ...) */
         if (info->vs.needs_instance_id) {
            es_vgpr_comp_cnt = gfx_level >= GFX10 ? 3 : 1;
         } else {
            es_vgpr_comp_cnt = 0;
         }
      } else if (es_stage == MESA_SHADER_TESS_EVAL) {
         es_vgpr_comp_cnt = info->uses_prim_id ? 3 : 2;
      } else {
         UNREACHABLE("invalid shader ES type");
      }

      /* If offsets 4, 5 are used, GS_VGPR_COMP_CNT is ignored and
       * VGPR[0:4] are always loaded.
       */
      if (info->uses_invocation_id) {
         gs_vgpr_comp_cnt = 3; /* VGPR3 contains InvocationID. */
      } else if (info->uses_prim_id) {
         gs_vgpr_comp_cnt = 2; /* VGPR2 contains PrimitiveID. */
      } else if (info->gs.vertices_in >= 3) {
         gs_vgpr_comp_cnt = 1; /* VGPR1 contains offsets 2, 3 */
      } else {
         gs_vgpr_comp_cnt = 0; /* VGPR0 contains offsets 0, 1 */
      }

      config->rsrc1 |= S_00B228_GS_VGPR_COMP_CNT(gs_vgpr_comp_cnt) | S_00B228_WGP_MODE(config->wgp_mode);
      config->rsrc2 |=
         S_00B22C_ES_VGPR_COMP_CNT(es_vgpr_comp_cnt) | S_00B22C_OC_LDS_EN(es_stage == MESA_SHADER_TESS_EVAL);
   } else if (gfx_level >= GFX9 && stage == MESA_SHADER_TESS_CTRL) {
      config->rsrc1 |= S_00B428_LS_VGPR_COMP_CNT(vgpr_comp_cnt);
   } else {
      config->rsrc1 |= S_00B128_VGPR_COMP_CNT(vgpr_comp_cnt);
   }

   return true;
}

void
radv_shader_combine_cfg_vs_tcs(const struct radv_device *device, const struct radv_shader *vs,
                               const struct radv_shader *tcs, uint32_t *rsrc1_out, uint32_t *rsrc2_out)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (rsrc1_out) {
      uint32_t rsrc1 = vs->config.rsrc1;

      if (G_00B848_VGPRS(tcs->config.rsrc1) > G_00B848_VGPRS(rsrc1))
         rsrc1 = (rsrc1 & C_00B848_VGPRS) | (tcs->config.rsrc1 & ~C_00B848_VGPRS);
      if (G_00B228_SGPRS(tcs->config.rsrc1) > G_00B228_SGPRS(rsrc1))
         rsrc1 = (rsrc1 & C_00B228_SGPRS) | (tcs->config.rsrc1 & ~C_00B228_SGPRS);
      if (G_00B428_LS_VGPR_COMP_CNT(tcs->config.rsrc1) > G_00B428_LS_VGPR_COMP_CNT(rsrc1))
         rsrc1 = (rsrc1 & C_00B428_LS_VGPR_COMP_CNT) | (tcs->config.rsrc1 & ~C_00B428_LS_VGPR_COMP_CNT);

      if (pdev->info.gfx_level >= GFX10 && pdev->info.gfx_level < GFX12)
         rsrc1 |= tcs->config.rsrc1 & ~C_00B428_MEM_ORDERED;

      *rsrc1_out = rsrc1;
   }

   if (rsrc2_out) {
      uint32_t rsrc2 = vs->config.rsrc2;

      rsrc2 |= tcs->config.rsrc2 & ~C_00B12C_SCRATCH_EN;

      *rsrc2_out = rsrc2;
   }
}

void
radv_shader_combine_cfg_vs_gs(const struct radv_device *device, const struct radv_shader *vs,
                              const struct radv_shader *gs, uint32_t *rsrc1_out, uint32_t *rsrc2_out,
                              uint32_t *rsrc4_out)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   assert(G_00B12C_USER_SGPR(vs->config.rsrc2) == G_00B12C_USER_SGPR(gs->config.rsrc2));

   if (rsrc1_out) {
      uint32_t rsrc1 = vs->config.rsrc1;

      if (G_00B848_VGPRS(gs->config.rsrc1) > G_00B848_VGPRS(rsrc1))
         rsrc1 = (rsrc1 & C_00B848_VGPRS) | (gs->config.rsrc1 & ~C_00B848_VGPRS);
      if (G_00B228_SGPRS(gs->config.rsrc1) > G_00B228_SGPRS(rsrc1))
         rsrc1 = (rsrc1 & C_00B228_SGPRS) | (gs->config.rsrc1 & ~C_00B228_SGPRS);
      if (G_00B228_GS_VGPR_COMP_CNT(gs->config.rsrc1) > G_00B228_GS_VGPR_COMP_CNT(rsrc1))
         rsrc1 = (rsrc1 & C_00B228_GS_VGPR_COMP_CNT) | (gs->config.rsrc1 & ~C_00B228_GS_VGPR_COMP_CNT);

      if (pdev->info.gfx_level >= GFX10 && pdev->info.gfx_level < GFX12)
         rsrc1 |= gs->config.rsrc1 & ~C_00B228_MEM_ORDERED;

      *rsrc1_out = rsrc1;
   }

   if (rsrc2_out) {
      uint32_t rsrc2 = vs->config.rsrc2;
      uint32_t lds_size;

      if (G_00B22C_ES_VGPR_COMP_CNT(gs->config.rsrc2) > G_00B22C_ES_VGPR_COMP_CNT(rsrc2))
         rsrc2 = (rsrc2 & C_00B22C_ES_VGPR_COMP_CNT) | (gs->config.rsrc2 & ~C_00B22C_ES_VGPR_COMP_CNT);

      rsrc2 |= gs->config.rsrc2 & ~(C_00B12C_SCRATCH_EN & C_00B12C_SO_EN & C_00B12C_SO_BASE0_EN & C_00B12C_SO_BASE1_EN &
                                    C_00B12C_SO_BASE2_EN & C_00B12C_SO_BASE3_EN);
      if (gs->info.is_ngg) {
         lds_size = gs->info.ngg_info.lds_size;
      } else {
         lds_size = gs->info.legacy_gs_info.lds_size;
      }

      rsrc2 |= S_00B22C_LDS_SIZE(ac_shader_encode_lds_size(lds_size, pdev->info.gfx_level, MESA_SHADER_VERTEX));

      *rsrc2_out = rsrc2;
   }

   if (rsrc4_out && pdev->info.gfx_level >= GFX11) {
      uint32_t inst_pref_mask = pdev->info.gfx_level >= GFX12 ? C_00B220_INST_PREF_SIZE : C_00B204_INST_PREF_SIZE;

      *rsrc4_out = (vs->regs.spi_shader_pgm_rsrc4_gs_hs & ~inst_pref_mask) |
                   (gs->regs.spi_shader_pgm_rsrc4_gs_hs & inst_pref_mask);
   }
}

void
radv_shader_combine_cfg_tes_gs(const struct radv_device *device, const struct radv_shader *tes,
                               const struct radv_shader *gs, uint32_t *rsrc1_out, uint32_t *rsrc2_out,
                               uint32_t *rsrc4_out)
{
   radv_shader_combine_cfg_vs_gs(device, tes, gs, rsrc1_out, rsrc2_out, rsrc4_out);

   if (rsrc2_out) {
      *rsrc2_out |= S_00B22C_OC_LDS_EN(1);
   }
}

/* This struct has pointers into radv_shader_binary_legacy::data for easy access to the different sections. */
struct radv_shader_binary_layout {
   void *stats;
   void *code;
   void *ir;
   void *disasm;
   void *debug_info;
};

static struct radv_shader_binary_layout
radv_shader_binary_get_layout(struct radv_shader_binary_legacy *binary)
{
   struct radv_shader_binary_layout layout = {0};

   uint32_t offset = 0;

   layout.stats = binary->data + offset;
   offset += binary->stats_size;

   layout.code = binary->data + offset;
   offset += binary->code_size;

   layout.ir = binary->data + offset;
   offset += binary->ir_size;

   layout.disasm = binary->data + offset;
   offset += binary->disasm_size;

   layout.debug_info = binary->data + offset;
   offset += binary->debug_info_size;

   return layout;
}

/* Prepend the prologue PAL puts on every shader (captured on an A55):
 *
 *     b0802007   s_version 0x2007
 *     bf840003   s_set_inst_prefetch_distance 0x3
 *
 * Both are GFX11-only opcodes. Possibly inert. The entry point becomes the prologue and falls
 * through into the real code; the allocation grows to match.
 *   RADV_XCLIPSE_SHADER_PROLOGUE / debug.radv_xclipse_shader_prologue = 1
 */
static const uint32_t radv_xclipse_prologue[] = {
   0xb0802007, /* s_version 0x2007                 */
   0xbf840003, /* s_set_inst_prefetch_distance 0x3 */
};

static unsigned
radv_xclipse_prologue_size(const struct radv_physical_device *pdev)
{
   static int cached = -1;

   if (!pdev->info.gfx11_shader_core)
      return 0;

   if (cached < 0) {
      const char *e = getenv("RADV_XCLIPSE_SHADER_PROLOGUE");
      cached = (e && e[0]) ? (atoi(e) != 0) : 0;
#ifdef __ANDROID__
      if (!cached) {
         char v[PROP_VALUE_MAX] = {0};
         if (__system_property_get("debug.radv_xclipse_shader_prologue", v) > 0 && v[0])
            cached = atoi(v) != 0;
      }
#endif
      RADV_LOGI("[XCLIPSE] shader prologue = %d", cached);
   }
   return cached ? sizeof(radv_xclipse_prologue) : 0;
}

/* Games with thousands of large pipelines kept every shader twice, in the arena and as the binary that
 * pipeline caches serialize (about 76 KiB per shader in a D3D12 title). The arena is mapped for as long as
 * the shader lives, so a cache can read the code from there: slower, but it does that once per shader.
 */
static void
radv_shader_drop_host_code(const struct radv_device *device, struct radv_shader *shader)
{
   if (device->shader_use_invisible_vram || shader->binary->type != RADV_BINARY_TYPE_LEGACY)
      return;

   struct radv_shader_binary_legacy *bin = (struct radv_shader_binary_legacy *)shader->binary;
   const size_t kept = sizeof(*bin) + bin->stats_size;

   /* Debug output (IR, disassembly) follows the code: keep the whole binary then. */
   if (bin->base.total_size != kept + bin->code_size)
      return;

   void *binary = realloc(bin, kept);
   if (binary)
      shader->binary = binary;
   shader->code_only_in_arena = true;
}

bool
radv_shader_get_code(struct radv_device *device, const struct radv_shader *shader, void *dest_ptr)
{
   if (shader->code_only_in_arena) {
      memcpy(dest_ptr, shader->alloc->arena->ptr + shader->alloc->offset, shader->code_size);
      return true;
   }

   if (shader->binary->type == RADV_BINARY_TYPE_RTLD) {
#if !defined(USE_LIBELF)
      return false;
#else
      const struct radv_physical_device *pdev = radv_device_physical(device);
      struct ac_rtld_binary rtld_binary = {0};

      if (!radv_open_rtld_binary(pdev->info.gfx_level, shader->binary, &rtld_binary))
         return false;

      struct ac_rtld_upload_info info = {
         .binary = &rtld_binary,
         .rx_va = radv_shader_get_va(shader),
         .rx_ptr = dest_ptr,
      };

      if (!ac_rtld_upload(&info)) {
         ac_rtld_close(&rtld_binary);
         return false;
      }

      ac_rtld_close(&rtld_binary);
#endif
   } else {
      struct radv_shader_binary_legacy *bin = (struct radv_shader_binary_legacy *)shader->binary;
      struct radv_shader_binary_layout layout = radv_shader_binary_get_layout(bin);

      {
         const struct radv_physical_device *ppd = radv_device_physical(device);
         unsigned pro = radv_xclipse_prologue_size(ppd);

         if (pro) {
            memcpy(dest_ptr, radv_xclipse_prologue, pro);
            memcpy((char *)dest_ptr + pro, layout.code, bin->code_size);
         } else {
            memcpy(dest_ptr, layout.code, bin->code_size);
         }
      }

      const uint8_t *code_bytes = (const uint8_t *)layout.code;
      RADV_LOGI("[SHADER_UPLOAD] va=0x%llx code_size=%u first8=%02x%02x%02x%02x%02x%02x%02x%02x",
                (unsigned long long)radv_shader_get_va(shader), bin->code_size,
                code_bytes[0], code_bytes[1], code_bytes[2], code_bytes[3],
                code_bytes[4], code_bytes[5], code_bytes[6], code_bytes[7]);

   }

   return true;
}

static VkResult
radv_shader_dma_resize_upload_buf(struct radv_device *device, struct radv_shader_dma_submission *submission,
                                  uint64_t size)
{
   if (submission->bo)
      radv_bo_destroy(device, NULL, submission->bo);

   VkResult result = radv_bo_create(
      device, NULL, size, RADV_SHADER_ALLOC_ALIGNMENT, RADEON_DOMAIN_GTT,
      RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_INTERPROCESS_SHARING | RADEON_FLAG_32BIT | RADEON_FLAG_GTT_WC |
         RADEON_FLAG_XCLIPSE_CACHEABLE /* transient shader upload staging */,
      RADV_BO_PRIORITY_UPLOAD_BUFFER, 0, true, &submission->bo);
   if (result != VK_SUCCESS)
      return result;

   submission->ptr = radv_buffer_map(device->ws, submission->bo);
   submission->bo_size = size;

   return VK_SUCCESS;
}

struct radv_shader_dma_submission *
radv_shader_dma_pop_submission(struct radv_device *device)
{
   struct radv_shader_dma_submission *submission;

   mtx_lock(&device->shader_dma_submission_list_mutex);

   while (list_is_empty(&device->shader_dma_submissions))
      cnd_wait(&device->shader_dma_submission_list_cond, &device->shader_dma_submission_list_mutex);

   submission = list_first_entry(&device->shader_dma_submissions, struct radv_shader_dma_submission, list);
   list_del(&submission->list);

   mtx_unlock(&device->shader_dma_submission_list_mutex);

   return submission;
}

void
radv_shader_dma_push_submission(struct radv_device *device, struct radv_shader_dma_submission *submission, uint64_t seq)
{
   submission->seq = seq;

   mtx_lock(&device->shader_dma_submission_list_mutex);

   list_addtail(&submission->list, &device->shader_dma_submissions);
   cnd_signal(&device->shader_dma_submission_list_cond);

   mtx_unlock(&device->shader_dma_submission_list_mutex);
}

struct radv_shader_dma_submission *
radv_shader_dma_get_submission(struct radv_device *device, struct radeon_winsys_bo *bo, uint64_t va, uint64_t size)
{
   struct radv_shader_dma_submission *submission = radv_shader_dma_pop_submission(device);
   struct radv_cmd_stream *cs = submission->cs;
   struct radeon_winsys *ws = device->ws;
   VkResult result;

   /* Wait for potentially in-flight submission to settle */
   result = radv_shader_wait_for_upload(device, submission->seq);
   if (result != VK_SUCCESS)
      goto fail;

   radv_reset_cmd_stream(device, cs);

   if (submission->bo_size < size) {
      result = radv_shader_dma_resize_upload_buf(device, submission, size);
      if (result != VK_SUCCESS)
         goto fail;
   }

   radv_sdma_copy_memory(device, cs, radv_buffer_get_va(submission->bo), va, size, false);
   radv_cs_add_buffer(ws, cs->b, submission->bo);
   radv_cs_add_buffer(ws, cs->b, bo);

   result = radv_finalize_cmd_stream(device, cs);
   if (result != VK_SUCCESS)
      goto fail;

   return submission;

fail:
   radv_shader_dma_push_submission(device, submission, 0);

   return NULL;
}

/*
 * If upload_seq_out is NULL, this function blocks until the DMA is complete. Otherwise, the
 * semaphore value to wait on device->shader_upload_sem is stored in *upload_seq_out.
 */
bool
radv_shader_dma_submit(struct radv_device *device, struct radv_shader_dma_submission *submission,
                       uint64_t *upload_seq_out)
{
   struct radv_cmd_stream *cs = submission->cs;
   struct radeon_winsys *ws = device->ws;
   VkResult result;

   mtx_lock(&device->shader_upload_hw_ctx_mutex);

   uint64_t upload_seq = device->shader_upload_seq + 1;

   struct vk_semaphore *semaphore = vk_semaphore_from_handle(device->shader_upload_sem);
   struct vk_sync *sync = vk_semaphore_get_active_sync(semaphore);
   const struct vk_sync_signal signal_info = {
      .sync = sync,
      .signal_value = upload_seq,
      .stage_mask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };

   struct radv_winsys_submit_info submit = {
      .ip_type = AMD_IP_SDMA,
      .queue_index = 0,
      .cs_array = &cs->b,
      .cs_count = 1,
   };

   result = ws->cs_submit(device->shader_upload_hw_ctx, &submit, 0, NULL, 1, &signal_info);
   if (result != VK_SUCCESS) {
      mtx_unlock(&device->shader_upload_hw_ctx_mutex);
      radv_shader_dma_push_submission(device, submission, 0);
      return false;
   }
   device->shader_upload_seq = upload_seq;
   mtx_unlock(&device->shader_upload_hw_ctx_mutex);

   radv_shader_dma_push_submission(device, submission, upload_seq);

   if (upload_seq_out) {
      *upload_seq_out = upload_seq;
   } else {
      result = radv_shader_wait_for_upload(device, upload_seq);
      if (result != VK_SUCCESS)
         return false;
   }

   return true;
}

bool
radv_shader_upload(struct radv_device *device, struct radv_shader *shader)
{
   if (device->shader_use_invisible_vram) {
      struct radv_shader_dma_submission *submission =
         radv_shader_dma_get_submission(device, shader->bo, shader->va, shader->code_size);
      if (!submission)
         return false;

      if (!radv_shader_get_code(device, shader, submission->ptr)) {
         radv_shader_dma_push_submission(device, submission, 0);
         return false;
      }

      if (!radv_shader_dma_submit(device, submission, &shader->upload_seq))
         return false;
   } else {
      void *dest_ptr = shader->alloc->arena->ptr + shader->alloc->offset;

      if (!radv_shader_get_code(device, shader, dest_ptr))
         return false;
   }
   return true;
}

unsigned
radv_get_max_waves(const struct radv_device *device, const struct ac_shader_config *conf,
                   const struct radv_shader_info *info)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radeon_info *gpu_info = &pdev->info;
   const enum amd_gfx_level gfx_level = gpu_info->gfx_level;
   const uint8_t wave_size = info->wave_size;
   mesa_shader_stage stage = info->stage;
   unsigned max_simd_waves = gpu_info->compiler_info.max_waves_per_simd;
   unsigned lds_increment = ac_shader_get_lds_alloc_granularity(gfx_level);
   unsigned lds_per_workgroup = align(conf->lds_size, lds_increment);
   unsigned waves_per_workgroup = DIV_ROUND_UP(info->workgroup_size, wave_size);

   if (stage == MESA_SHADER_FRAGMENT) {
      lds_per_workgroup += align(info->ps.num_inputs * 48, lds_increment);
   }

   if (conf->num_sgprs && gfx_level < GFX10) {
      unsigned sgprs = align(conf->num_sgprs, gfx_level >= GFX8 ? 16 : 8);
      max_simd_waves = MIN2(max_simd_waves, gpu_info->compiler_info.num_physical_sgprs_per_simd / sgprs);
   }

   if (conf->num_vgprs) {
      unsigned physical_vgprs = gpu_info->compiler_info.num_physical_wave64_vgprs_per_simd * (64 / wave_size);
      unsigned vgprs = align(conf->num_vgprs, wave_size == 32 ? 8 : 4);
      if (gfx_level >= GFX10_3) {
         unsigned real_vgpr_gran = gpu_info->compiler_info.num_physical_wave64_vgprs_per_simd / 64;
         vgprs = util_align_npot(vgprs, real_vgpr_gran * (wave_size == 32 ? 2 : 1));
      }
      max_simd_waves = MIN2(max_simd_waves, physical_vgprs / vgprs);
   }

   unsigned simd_per_cu_wgp = gpu_info->compiler_info.num_simd_per_compute_unit;
   if (conf->wgp_mode)
      simd_per_cu_wgp *= 2;

   if (lds_per_workgroup) {
      unsigned lds_per_cu_wgp =
         gpu_info->compiler_info.lds_size_per_workgroup * (gfx_level >= GFX10 && conf->wgp_mode ? 2 : 1);
      unsigned max_cu_wgp_waves = lds_per_cu_wgp / lds_per_workgroup * waves_per_workgroup;
      max_simd_waves = MIN2(max_simd_waves, DIV_ROUND_UP(max_cu_wgp_waves, simd_per_cu_wgp));
   }

   return gfx_level >= GFX10 ? max_simd_waves * (wave_size / 32) : max_simd_waves;
}

unsigned
radv_get_max_scratch_waves(const struct radv_device *device, struct radv_shader *shader)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const unsigned num_cu = pdev->info.num_cu;

   return MIN2(device->scratch_waves, 4 * num_cu * shader->max_waves);
}

struct radv_shader_binary_debug_info
radv_parse_binary_debug_info(const struct radv_compiler_info *compiler_info, const struct radv_shader_binary *binary)
{
   struct radv_shader_binary_debug_info dbg = {0};
   dbg.type = binary->type;
   if (binary->type == RADV_BINARY_TYPE_RTLD) {
#if !defined(USE_LIBELF)
      return dbg;
#else
      struct radv_shader_binary_rtld *bin = (struct radv_shader_binary_rtld *)binary;
      struct ac_rtld_binary rtld_binary = {0};

      if (!radv_open_rtld_binary(compiler_info->ac->gfx_level, binary, &rtld_binary))
         return dbg;

      const char *disasm_data;
      size_t disasm_size;
      if (ac_rtld_get_section_by_name(&rtld_binary, ".AMDGPU.disasm", &disasm_data, &disasm_size)) {
         dbg.disasm_string = malloc(disasm_size + 1);
         memcpy(dbg.disasm_string, disasm_data, disasm_size);
         dbg.disasm_string[disasm_size] = 0;
      }

      const char *stats_data;
      size_t stats_size;
      if (ac_rtld_get_section_by_name(&rtld_binary, ".ACO.stats", &stats_data, &stats_size)) {
         dbg.statistics = malloc(stats_size);
         memcpy(dbg.statistics, stats_data, stats_size);
      }

      dbg.ir_string = bin->llvm_ir_size ? (char *)(bin->data + bin->elf_size) : NULL;

      ac_rtld_close(&rtld_binary);
#endif
   } else {
      struct radv_shader_binary_legacy *bin = (struct radv_shader_binary_legacy *)binary;
      struct radv_shader_binary_layout layout = radv_shader_binary_get_layout(bin);

      if (bin->stats_size) {
         dbg.statistics = calloc(bin->stats_size, 1);
         memcpy(dbg.statistics, layout.stats, bin->stats_size);
      }

      dbg.ir_string = bin->ir_size ? layout.ir : NULL;
      dbg.disasm_string = bin->disasm_size ? layout.disasm : NULL;

      if (bin->debug_info_size) {
         dbg.debug_info = malloc(bin->debug_info_size);
         memcpy(dbg.debug_info, layout.debug_info, bin->debug_info_size);
         dbg.debug_info_count = bin->debug_info_size / sizeof(struct ac_shader_debug_info);
      }
   }

   return dbg;
}

VkResult
radv_shader_create_uncached(struct radv_device *device, const struct radv_shader_binary *binary, bool replayable,
                            struct radv_serialized_shader_arena_block *replay_block, struct radv_shader_debug_info *dbg,
                            struct radv_shader **out_shader)
{
   VkResult result = VK_SUCCESS;
   struct radv_shader *shader = calloc(1, sizeof(struct radv_shader));
   if (!shader) {
      *out_shader = NULL;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   simple_mtx_init(&shader->replay_mtx, mtx_plain);

   _mesa_blake3_compute(binary, binary->total_size, shader->hash);

   vk_pipeline_cache_object_init(&device->vk, &shader->base, &radv_shader_ops, shader->hash, sizeof(shader->hash));

   shader->info = binary->info;
   shader->config = binary->config;
   shader->max_waves = radv_get_max_waves(device, &shader->config, &shader->info);
   shader->binary = malloc(binary->total_size);
   if (!shader->binary) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto out;
   }
   memcpy(shader->binary, binary, binary->total_size);

   if (dbg)
      shader->dbg = *dbg;

   if (binary->type == RADV_BINARY_TYPE_RTLD) {
#if !defined(USE_LIBELF)
      goto out;
#else
      const struct radv_physical_device *pdev = radv_device_physical(device);
      struct ac_rtld_binary rtld_binary = {0};
      if (!radv_open_rtld_binary(pdev->info.gfx_level, binary, &rtld_binary)) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto out;
      }
      shader->code_size = rtld_binary.rx_size;
      shader->exec_size = rtld_binary.exec_size;
      ac_rtld_close(&rtld_binary);
#endif
   } else {
      struct radv_shader_binary_legacy *bin = (struct radv_shader_binary_legacy *)binary;
      /* Room for the prologue. Zero unless the knob is on. */
      shader->code_size = bin->code_size + radv_xclipse_prologue_size(radv_device_physical(device));
      shader->exec_size = bin->exec_size;
   }

   if (replay_block) {
      shader->alloc = radv_replay_shader_arena_block(device, replay_block, shader);
      if (!shader->alloc) {
         result = VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
         goto out;
      }

      shader->has_replay_alloc = true;
   } else {
      shader->alloc = radv_alloc_shader_memory(device, shader->code_size, replayable, shader);
      if (!shader->alloc) {
         result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
         goto out;
      }
   }

   shader->bo = shader->alloc->arena->bo;
   shader->va = radv_buffer_get_va(shader->bo) + shader->alloc->offset;

   if (!radv_shader_upload(device, shader)) {
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto out;
   }

   radv_shader_drop_host_code(device, shader);

   /* Precompute register values for faster emission. */
   radv_precompute_registers(device, shader);

   *out_shader = shader;

out:
   if (result != VK_SUCCESS) {
      radv_shader_unref(device, shader);
      *out_shader = NULL;
   }

   return result;
}

static bool
radv_shader_part_binary_upload(struct radv_device *device, const struct radv_shader_part_binary *bin,
                               struct radv_shader_part *shader_part)
{
   struct radv_shader_dma_submission *submission = NULL;
   void *dest_ptr;

   if (device->shader_use_invisible_vram) {
      uint64_t va = radv_buffer_get_va(shader_part->alloc->arena->bo) + shader_part->alloc->offset;
      submission = radv_shader_dma_get_submission(device, shader_part->alloc->arena->bo, va, bin->code_size);
      if (!submission)
         return false;

      dest_ptr = submission->ptr;
   } else {
      dest_ptr = shader_part->alloc->arena->ptr + shader_part->alloc->offset;
   }

   memcpy(dest_ptr, bin->data, bin->code_size);

   if (device->shader_use_invisible_vram) {
      if (!radv_shader_dma_submit(device, submission, &shader_part->upload_seq))
         return false;
   }

   return true;
}

struct radv_shader_part *
radv_shader_part_create(struct radv_device *device, struct radv_shader_part_binary *binary, unsigned wave_size)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   struct radv_shader_part *shader_part;

   shader_part = calloc(1, sizeof(struct radv_shader_part));
   if (!shader_part)
      return NULL;

   shader_part->ref_count = 1;
   shader_part->code_size = binary->code_size;
   shader_part->rsrc1 =
      S_00B848_VGPRS((binary->num_vgprs - 1) / (wave_size == 32 ? 8 : 4)) | S_00B228_SGPRS((binary->num_sgprs - 1) / 8);
   shader_part->disasm_string = binary->disasm_size ? strdup((const char *)(binary->data + binary->code_size)) : NULL;

   shader_part->spi_shader_col_format = binary->info.spi_shader_col_format;
   shader_part->cb_shader_mask = binary->info.cb_shader_mask;
   shader_part->db_shader_control = binary->info.db_shader_control;
   shader_part->spi_shader_z_format = binary->info.spi_shader_z_format;

   if (pdev->info.gfx_level >= GFX11)
      shader_part->inst_pref_size = radv_get_inst_pref_size(&device->compiler_info, binary->exec_size);

   /* Allocate memory and upload. */
   shader_part->alloc = radv_alloc_shader_memory(device, shader_part->code_size, false, NULL);
   if (!shader_part->alloc)
      goto fail;

   shader_part->bo = shader_part->alloc->arena->bo;
   shader_part->va = radv_buffer_get_va(shader_part->bo) + shader_part->alloc->offset;

   if (!radv_shader_part_binary_upload(device, binary, shader_part))
      goto fail;

   return shader_part;

fail:
   radv_shader_part_destroy(device, shader_part);
   return NULL;
}

void
radv_shader_part_cache_init(struct radv_shader_part_cache *cache, struct radv_shader_part_cache_ops *ops)
{
   cache->ops = ops;
   _mesa_set_init(&cache->entries, NULL, cache->ops->hash, cache->ops->equals);
   simple_mtx_init(&cache->lock, mtx_plain);
}

void
radv_shader_part_cache_finish(struct radv_device *device, struct radv_shader_part_cache *cache)
{
   set_foreach (&cache->entries, entry)
      radv_shader_part_unref(device, radv_shader_part_from_cache_entry(entry->key));
   simple_mtx_destroy(&cache->lock);
   _mesa_set_fini(&cache->entries, NULL);
}

/*
 * A cache with atomics-free fast path for prolog / epilog lookups.
 *
 * VS prologs and PS/TCS epilogs are used to support dynamic states. In
 * particular dynamic blend state is heavily used by Zink. These are called
 * every frame as a part of command buffer building, so these functions are
 * on the hot path.
 *
 * Originally this was implemented with a rwlock, but this lead to high
 * overhead. To avoid locking altogether in the hot path, the cache is done
 * at two levels: one at device level, and another at each CS. Access to the
 * CS cache is externally synchronized and do not require a lock.
 */
struct radv_shader_part *
radv_shader_part_cache_get(struct radv_device *device, struct radv_shader_part_cache *cache, struct set *local_entries,
                           const void *key)
{
   struct set_entry *local, *global;
   bool local_found, global_found;
   uint32_t hash = cache->ops->hash(key);

   local = _mesa_set_search_or_add_pre_hashed(local_entries, hash, key, &local_found);
   if (local_found)
      return radv_shader_part_from_cache_entry(local->key);

   simple_mtx_lock(&cache->lock);
   global = _mesa_set_search_or_add_pre_hashed(&cache->entries, hash, key, &global_found);
   if (global_found) {
      simple_mtx_unlock(&cache->lock);
      local->key = global->key;
      return radv_shader_part_from_cache_entry(global->key);
   }

   struct radv_shader_part *shader_part = cache->ops->create(device, key);
   if (!shader_part) {
      _mesa_set_remove(&cache->entries, global);
      simple_mtx_unlock(&cache->lock);
      _mesa_set_remove(local_entries, local);
      return NULL;
   }

   /* Make the set entry a pointer to the key, so that the hash and equals
    * functions from radv_shader_part_cache_ops can be directly used.
    */
   global->key = &shader_part->key;
   simple_mtx_unlock(&cache->lock);
   local->key = &shader_part->key;
   return shader_part;
}

static char *
radv_gather_nir_debug_info(struct nir_shader *const *shaders, int shader_count)
{
   char **strings = malloc(shader_count * sizeof(char *));
   uint32_t total_size = 1;
   uint32_t first_line = 1;

   for (uint32_t i = 0; i < shader_count; i++) {
      char *string = nir_shader_gather_debug_info(shaders[i], "", first_line);
      strings[i] = string;

      uint32_t length = strlen(string);
      total_size += length;

      for (uint32_t c = 0; c < length; c++) {
         if (string[c] == '\n')
            first_line++;
      }
   }

   char *ret = calloc(total_size, sizeof(char));
   if (ret) {
      for (uint32_t i = 0; i < shader_count; i++)
         strcat(ret, strings[i]);
   }

   for (uint32_t i = 0; i < shader_count; i++)
      ralloc_free(strings[i]);
   free(strings);

   return ret;
}

char *
radv_dump_nir_shaders(const struct radv_compiler_info *compiler_info, struct nir_shader *const *shaders,
                      int shader_count)
{
   if (compiler_info->key.nir_debug_info)
      return radv_gather_nir_debug_info(shaders, shader_count);

   char *data = NULL;
   char *ret = NULL;
   size_t size = 0;
   struct u_memstream mem;
   if (u_memstream_open(&mem, &data, &size)) {
      FILE *const memf = u_memstream_get(&mem);
      for (int i = 0; i < shader_count; ++i)
         nir_print_shader(shaders[i], memf);
      u_memstream_close(&mem);
   }

   ret = malloc(size + 1);
   if (ret) {
      memcpy(ret, data, size);
      ret[size] = 0;
   }
   free(data);
   return ret;
}

static void
radv_aco_build_shader_binary(void **bin, const aco_callback_params *params)
{
   struct radv_shader_binary **binary = (struct radv_shader_binary **)bin;

   uint32_t debug_info_size = params->debug_info_count * sizeof(struct ac_shader_debug_info);
   uint32_t stats_size = params->stats ? sizeof(struct amd_stats) : 0;

   size_t size = params->ir_size;
   size += debug_info_size;
   size += params->disasm_size;
   size += stats_size;
   size += params->code_dw * sizeof(uint32_t) + sizeof(struct radv_shader_binary_legacy);

   /* We need to calloc to prevent uninitialized data because this will be used
    * directly for the disk cache. Uninitialized data can appear because of
    * padding in the struct or because legacy_binary->data can be at an offset
    * from the start less than sizeof(radv_shader_binary_legacy). */
   struct radv_shader_binary_legacy *legacy_binary = (struct radv_shader_binary_legacy *)calloc(size, 1);
   legacy_binary->base.type = RADV_BINARY_TYPE_LEGACY;
   legacy_binary->base.total_size = size;
   legacy_binary->base.config = params->config;
   legacy_binary->stats_size = stats_size;
   legacy_binary->exec_size = params->exec_size;
   legacy_binary->code_size = params->code_dw * sizeof(uint32_t);
   legacy_binary->ir_size = params->ir_size;
   legacy_binary->disasm_size = params->disasm_size;
   legacy_binary->debug_info_size = debug_info_size;

   struct radv_shader_binary_layout layout = radv_shader_binary_get_layout(legacy_binary);

   if (stats_size)
      amd_stats_serialize(layout.stats, params->stats);

   memcpy(layout.code, params->code, params->code_dw * sizeof(uint32_t));

   if (params->ir_size)
      memcpy(layout.ir, params->ir_str, params->ir_size);

   if (params->disasm_size)
      memcpy(layout.disasm, params->disasm_str, params->disasm_size);

   if (debug_info_size)
      memcpy(layout.debug_info, params->debug_info, debug_info_size);

   *binary = (struct radv_shader_binary *)legacy_binary;
}

struct build_binary_elf_args {
   const struct ac_compiler_info *compiler_info;
   struct radv_shader_binary_rtld *binary;
};

static void
radv_aco_build_shader_binary_elf(void **bin, const aco_callback_params *params)
{
   struct build_binary_elf_args *args = (struct build_binary_elf_args *)bin;

   size_t size = aco_create_elf(args->compiler_info, params, sizeof(struct radv_shader_binary_rtld), params->ir_size,
                                (void **)&args->binary);

   args->binary->base.type = RADV_BINARY_TYPE_RTLD;
   args->binary->base.total_size = sizeof(struct radv_shader_binary_rtld) + size + params->ir_size;
   args->binary->elf_size = size;
   args->binary->llvm_ir_size = params->ir_size;
   memcpy(args->binary->data + args->binary->elf_size, params->ir_str, params->ir_size);
}

static void
radv_fill_llvm_compiler_options(struct radv_llvm_compiler_options *options,
                                const struct radv_compiler_info *compiler_info, bool should_use_wgp,
                                bool can_dump_shader, bool keep_shader_info)
{
   options->compiler_info = compiler_info->ac;
   options->family = compiler_info->key.family;
   options->address32_hi = compiler_info->hw.address32_hi;
   /* robust_buffer_access_llvm here used by LLVM only, pipeline robustness is not exposed there. */
   options->robust_buffer_access = compiler_info->key.robust_buffer_access;
   options->wgp_mode = should_use_wgp;
   options->dump_shader = can_dump_shader;
   options->dump_preoptir = options->dump_shader && compiler_info->debug.dump_preopt_ir;
   options->record_ir = keep_shader_info;
   options->check_ir = compiler_info->debug.check_ir;
}

/* Device-scope loads in APP shaders set DLC too (GLC alone is shader-array scope on the Xclipse;
 * see the device_scope_dlc site below). On by default where there is more than one shader array
 * (940/950/960, hw.multi_sa_dlc), as the vendor compiler does (dlc glc on coherent loads, plus
 * buffer_gl1_inv at acquires). probe/gfx/gl1sa on the 940: about half the slots stale every run
 * without it, 0 with it. RADV_XCLIPSE_DLC / debug.radv_xclipse_dlc 0 or 1 overrides the default;
 * the knob is folded into the cache UUID like every debug.radv_* property. */
static bool
radv_xclipse_app_dlc(const struct radv_compiler_info *compiler_info)
{
   static int v = -1;
   if (v < 0) {
      const char *e = getenv("RADV_XCLIPSE_DLC");
      int knob = e && e[0] ? e[0] != '0' : -1;
#if DETECT_OS_ANDROID
      char p[PROP_VALUE_MAX] = {0};
      if (knob < 0 && __system_property_get("debug.radv_xclipse_dlc", p) > 0 && p[0])
         knob = p[0] != '0';
#endif
      v = knob < 0 ? 2 : knob;
   }
   return v == 2 ? compiler_info->hw.multi_sa_dlc : v;
}

static inline void
radv_aco_fill_compiler_options(struct aco_compiler_options *aco_info, const struct radv_compiler_info *compiler_info,
                               const struct radv_shader_stage_key *stage_key,
                               const struct radv_graphics_state_key *gfx_state, bool should_use_wgp,
                               bool can_dump_shader)
{
   aco_info->dump_ir = can_dump_shader && compiler_info->debug.dump_backend_ir;
   aco_info->dump_preoptir = can_dump_shader && compiler_info->debug.dump_preopt_ir;
   aco_info->record_asm = stage_key->keep_executable_info || can_dump_shader;
   aco_info->record_ir = stage_key->keep_executable_info;
   aco_info->record_stats = stage_key->keep_statistic_info;
   aco_info->enable_mrt_output_nan_fixup = gfx_state ? gfx_state->ps.epilog.enable_mrt_output_nan_fixup : false;
   aco_info->wgp_mode = should_use_wgp;
   aco_info->compiler_info = compiler_info->ac;
   aco_info->is_opengl = false;
   aco_info->optimisations_disabled = stage_key->optimisations_disabled;
   aco_info->gfx_level = compiler_info->ac->gfx_level;
   aco_info->family = compiler_info->debug.family;
   aco_info->address32_hi = compiler_info->hw.address32_hi;

   /* Only the ISA is GFX11: state and register emission stay at gfx_level, and RDNA3-only hardware
    * features (dual-issue VALU) stay off. */
   if (compiler_info->hw.gfx11_isa)
      aco_info->gfx_level = GFX11;
   aco_info->has_vopd = aco_info->gfx_level >= GFX11 && !compiler_info->hw.gfx11_isa;
   /* s_delay_alu hung divergent loops on the 920 (July 2026), so it stays off there. The 540's
    * vendor compiler emits it, and on the 540 it takes perfax fill_alu from 4.06 to 2.76 ms and
    * cs_alu from 3.96 to 2.67 ms (vendor parity), divergent loops correct (perfax dvcheck),
    * 2026-11-17. The 940 (RTL S24, 2026-11-18): fill_alu 1.71 -> 1.11 ms, cs_alu 1.63 -> 1.03, cs_dv
    * 0.51 -> 0.38 (vendor 1.12 / 1.03 / 0.39), dvcheck correct. The 530 (RTL A55, 2026-11-18): fill_alu
    * 8.49 -> 5.57, cs_alu 8.36 -> 5.32, cs_dv 2.60 -> 1.73 (vendor 5.52 / 5.21 / 3.79). On by default on
    * the 530, 540, 940 and 960 (hw.delay_alu). A/B knobs, env only (part of the
    * cache key): RADV_XCLIPSE_DELAY_ALU=0/1 overrides; RADV_XCLIPSE_TRANS_HAZARD=0 drops the GFX11
    * VALUTransUseHazard depctr (the vendor emits none; measured neutral on the 540). */
   static int delay_alu = -2, trans_hazard = -1;
   if (delay_alu == -2) {
      const char *e = getenv("RADV_XCLIPSE_DELAY_ALU");
      delay_alu = e && e[0] ? e[0] == '1' : -1;
      e = getenv("RADV_XCLIPSE_TRANS_HAZARD");
      trans_hazard = !(e && e[0] == '0');
   }
   aco_info->no_delay_alu =
      compiler_info->hw.gfx11_isa && !(delay_alu >= 0 ? delay_alu : compiler_info->hw.delay_alu);
   aco_info->no_trans_use_hazard = compiler_info->hw.gfx11_isa && !trans_hazard;
   aco_info->no_permlane64 = compiler_info->hw.gfx11_isa;
   aco_info->ldsdir_valu_drain = compiler_info->hw.gfx11_isa;
   aco_info->vcmpx_exec_war = compiler_info->hw.gfx11_isa;
   aco_info->dpp_fi_valu_drain = compiler_info->hw.dpp_fi_valu_drain;
   aco_info->gfx10_global_offsets = compiler_info->hw.gfx11_isa;
   aco_info->scratch_needs_address = compiler_info->hw.gfx11_isa;
   aco_info->swizzle_no_idxen = compiler_info->hw.gfx11_isa;
   /* Set per shader in shader_compile(): RADV's own shaders only. */
   aco_info->device_scope_dlc = false;
   /* The 920's command processor never sets FLAT_SCRATCH, so the shader does (GFX10.3 style). The
    * 530 and 940 set it in hardware from the dispatch scratch base, as GFX11 does, and the vendor
    * relies on that; there the GFX10.3 init read a wave offset the hardware does not provide and
    * every scratch access faulted (scratchprobe: all lanes untouched, 2026-10-11).
    * RADV_XCLIPSE_SCRATCHINIT=0/1 overrides, for A/B only (an env var, so it is part of the shader
    * cache key). */
   static int scratch_init = -2;
   if (scratch_init == -2) {
      const char *e = getenv("RADV_XCLIPSE_SCRATCHINIT");
      scratch_init = e && e[0] ? atoi(e) != 0 : -1;
   }
   aco_info->gfx10_scratch_init =
      compiler_info->hw.gfx11_isa && (scratch_init >= 0 ? scratch_init : !compiler_info->hw.hw_scratch_base);
}

void
radv_set_stage_key_robustness(const struct vk_pipeline_robustness_state *rs, mesa_shader_stage stage,
                              struct radv_shader_stage_key *key)
{
   if (rs->storage_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2)
      key->storage_robustness2 = 1;
   if (rs->uniform_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2)
      key->uniform_robustness2 = 1;
   if (stage == MESA_SHADER_VERTEX &&
       (rs->vertex_inputs == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS ||
        rs->vertex_inputs == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2))
      key->vertex_robustness1 = 1u;
}

/* Xclipse (gfx11_isa): in wave64, ACO moves data between the two 32-lane halves with
 * v_permlane64_b32, which only RDNA3 hardware has. On the 920 the other half reads back 0
 * (probe/gfx/rt/sgprobe). That path is taken by shuffle, read_invocation with an index that is
 * not a constant, and rotate. Log each wave64 shader that has them (diagnostic level 1), so a
 * field capture says whether an app reaches it. */
static void
radv_xclipse_log_wave64_crosslane(struct nir_shader *const *shaders, int shader_count)
{
#ifdef __ANDROID__
   if (ac_xclipse_log_level() < 1)
      return;
   unsigned shuffles = 0, reads = 0, rotates = 0;
   for (int i = 0; i < shader_count; i++) {
      nir_foreach_function_impl (impl, shaders[i]) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_shuffle:
               case nir_intrinsic_shuffle_xor:
               case nir_intrinsic_shuffle_up:
               case nir_intrinsic_shuffle_down:
                  shuffles++;
                  break;
               case nir_intrinsic_read_invocation:
                  if (!nir_src_is_const(intr->src[1]))
                     reads++;
                  break;
               case nir_intrinsic_rotate:
                  rotates++;
                  break;
               default:
                  break;
               }
            }
         }
      }
   }
   if (shuffles + reads + rotates) {
      const struct nir_shader *s = shaders[shader_count - 1];
      AC_XCLIPSE_LOGP(ANDROID_LOG_WARN, "RADV_ARM",
                      "[W64XLANE] %s wave64 shader uses cross-half lane ops (broken on this chip): shuffle %u "
                      "read_invocation %u rotate %u  block %ux%ux%u  name %s",
                      mesa_shader_stage_name(s->info.stage), shuffles, reads, rotates, s->info.workgroup_size[0],
                      s->info.workgroup_size[1], s->info.workgroup_size[2], s->info.name ? s->info.name : "-");
   }
#endif
}

struct radv_shader_binary *
radv_shader_nir_to_asm(const struct radv_compiler_info *compiler_info, struct radv_shader_stage *pl_stage,
                       struct nir_shader *const *shaders, int shader_count,
                       const struct radv_graphics_state_key *gfx_state)
{
   mesa_shader_stage stage = shaders[shader_count - 1]->info.stage;
   struct radv_shader_info *info = &pl_stage->info;
   const struct radv_shader_args *args = &pl_stage->args;

   bool wgp_mode = radv_should_use_wgp_mode(compiler_info->ac->gfx_level, stage, info);
   bool dump_shader = false;
   for (unsigned i = 0; i < shader_count; ++i)
      dump_shader |= radv_can_dump_shader(compiler_info, shaders[i]);

   if (info->wave_size == 64 && compiler_info->hw.gfx11_isa)
      radv_xclipse_log_wave64_crosslane(shaders, shader_count);

   struct radv_shader_binary *binary = NULL;
#if AMD_LLVM_AVAILABLE
   if (compiler_info->key.use_llvm || dump_shader || pl_stage->key.keep_executable_info)
      ac_init_llvm_once();

   if (compiler_info->key.use_llvm) {
      struct radv_llvm_compiler_options options = {0};
      radv_fill_llvm_compiler_options(&options, compiler_info, wgp_mode, dump_shader,
                                      pl_stage->key.keep_executable_info);

      llvm_compile_shader(&options, info, shader_count, shaders, &binary, args);
#else
   if (false) {
#endif
   } else {
      struct aco_shader_info ac_info;
      struct aco_compiler_options ac_opts;
      radv_aco_fill_compiler_options(&ac_opts, compiler_info, &pl_stage->key, gfx_state, wgp_mode, dump_shader);
      /* Xclipse: device-scope loads set DLC (GFX10_3 cache scopes) in RADV's own shaders, whose
       * BVH build spins on other workgroups' writes (it hung on the 4-array 950), and in app
       * shaders on the multi-array chips only (radv_xclipse_app_dlc). In app shaders the Vulkan
       * memory model marks every load behind a device-scope barrier coherent, and DLC there sends
       * all of them past GL1: Fenyx on the 530 (one array, no need) lost about 5% and Eden on the
       * 940 "tanked a lot", but without it the 940 reads other arrays' writes stale (gl1sa), which
       * the vendor and the other port (paulowesll a53dae3ab4) both avoid with DLC.
       * The tessellation evaluation stage gets it too: its offchip loads read what the hull shader
       * waves of other shader arrays wrote into a ring that every draw reuses, so with GLC alone a
       * TES can hit a line its own array's GL1 kept from an earlier draw. GFX10_3 RADV gives
       * those loads GLC + DLC. Only the 940/950/960 have more than one shader array. The other
       * Xclipse RADV port saw stale offchip data in tessellation (paulowesll/mesa a53dae3ab4). */
      bool tes = false;
      for (unsigned i = 0; i < shader_count; ++i)
         tes |= shaders[i]->info.stage == MESA_SHADER_TESS_EVAL;
      ac_opts.device_scope_dlc =
         compiler_info->hw.gfx11_isa && (is_meta_shader(shaders[0]) || tes || radv_xclipse_app_dlc(compiler_info));
      radv_aco_convert_shader_info(&ac_info, info, args, compiler_info);

      if (compiler_info->key.use_elf) {
         struct build_binary_elf_args elf;
         elf.compiler_info = compiler_info->ac;
         aco_compile_shader(&ac_opts, &ac_info, shader_count, shaders, &args->ac, &radv_aco_build_shader_binary_elf,
                            (void **)&elf);
         binary = &elf.binary->base;
      } else {
         aco_compile_shader(&ac_opts, &ac_info, shader_count, shaders, &args->ac, &radv_aco_build_shader_binary,
                            (void **)&binary);
      }
   }

   binary->info = *info;

   if (!radv_postprocess_binary_config(compiler_info, binary, args)) {
      free(binary);
      return NULL;
   }

   return binary;
}

void
radv_shader_dump_asm(const struct radv_compiler_info *compiler_info, struct radv_shader_debug_info *debug,
                     const struct radv_shader_binary *binary, const struct radv_shader_info *info)
{
   if (debug->dump_shader && compiler_info->debug.dump_asm) {
      struct radv_shader_binary_debug_info dbg = radv_parse_binary_debug_info(compiler_info, binary);

      const char *sep = "";
      u_foreach_bit (stage, debug->stages) {
         fprintf(stderr, "%s%s", sep, radv_get_shader_name(info, stage));
         sep = " + ";
      }

      fprintf(stderr, "\ndisasm:\n%s\n", dbg.disasm_string);

      radv_free_binary_debug_info(&dbg);
   }
}

struct radv_shader *
radv_create_trap_handler_shader(struct radv_device *device)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   struct radv_shader_stage_key stage_key = {0};
   struct radv_shader_stage stage = {0};
   const bool dump_shader = !!(RADV_DEBUG(instance, DUMP_TRAP_HANDLER));

   nir_builder b = radv_meta_nir_init_shader(MESA_SHADER_COMPUTE, "meta_trap_handler");

   stage.stage = MESA_SHADER_COMPUTE;
   stage.info.wave_size = 64;
   stage.info.workgroup_size = 64;
   stage.info.stage = MESA_SHADER_COMPUTE;
   stage.info.type = RADV_SHADER_TYPE_TRAP_HANDLER;

   struct radv_shader_debug_info debug = {0};
   radv_declare_shader_args(&device->compiler_info, NULL, &stage, MESA_SHADER_NONE, &debug);

#if AMD_LLVM_AVAILABLE
   if (dump_shader)
      ac_init_llvm_once();
#endif

   struct radv_shader_binary *binary = NULL;

   struct aco_shader_info ac_info;
   radv_aco_convert_shader_info(&ac_info, &stage.info, &stage.args, &device->compiler_info);

   struct aco_compiler_options ac_opts;
   bool wgp_mode = radv_should_use_wgp_mode(pdev->info.gfx_level, MESA_SHADER_COMPUTE, &stage.info);
   radv_aco_fill_compiler_options(&ac_opts, &device->compiler_info, &stage_key, NULL, wgp_mode, dump_shader);

   aco_compile_trap_handler(&ac_opts, &ac_info, &stage.args.ac, &radv_aco_build_shader_binary, (void **)&binary);
   binary->info = stage.info;

   radv_postprocess_binary_config(&device->compiler_info, binary, &stage.args);

   struct radv_shader *shader;
   radv_shader_create_uncached(device, binary, false, NULL, &debug, &shader);

   if (dump_shader) {
      struct radv_shader_binary_debug_info dbg = radv_parse_binary_debug_info(&device->compiler_info, shader->binary);
      fprintf(stderr, "Trap handler");
      fprintf(stderr, "\ndisasm:\n%s\n", dbg.disasm_string);
      radv_free_binary_debug_info(&dbg);
   }

   ralloc_free(b.shader);
   free(binary);

   return shader;
}

static void
radv_aco_build_shader_part(void **bin, const aco_callback_params *params)
{
   struct radv_shader_part_binary **binary = (struct radv_shader_part_binary **)bin;
   size_t size = params->code_dw * sizeof(uint32_t) + sizeof(struct radv_shader_part_binary);

   size += params->disasm_size;
   struct radv_shader_part_binary *part_binary = (struct radv_shader_part_binary *)calloc(size, 1);

   part_binary->num_sgprs = params->config.num_sgprs;
   part_binary->num_vgprs = params->config.num_vgprs;
   part_binary->total_size = size;
   part_binary->code_size = params->code_dw * sizeof(uint32_t);
   part_binary->exec_size = params->exec_size;
   memcpy(part_binary->data, params->code, part_binary->code_size);
   if (params->disasm_size) {
      memcpy((char *)part_binary->data + part_binary->code_size, params->disasm_str, params->disasm_size);
      part_binary->disasm_size = params->disasm_size;
   }

   *binary = part_binary;
}

struct radv_shader *
radv_compile_rt_prolog(struct radv_device *device, struct radv_shader_stage *stage,
                       struct radv_shader_debug_info *debug)
{
   const struct radv_compiler_info *compiler_info = &device->compiler_info;
   const struct radv_physical_device *pdev = radv_device_physical(device);
   struct radv_instance *instance = radv_physical_device_instance(pdev);
   bool dump_shader = RADV_DEBUG(instance, DUMP_PROLOGS);
   bool keep_shader_info = radv_device_fault_detection_enabled(device);

   struct radv_shader *prolog;

   if (dump_shader) {
      simple_mtx_lock(compiler_info->debug.shader_dump_mtx);

      if (compiler_info->debug.dump_nir)
         nir_print_shader(stage->nir, stderr);
   }

#if AMD_LLVM_AVAILABLE
   if (dump_shader || keep_shader_info)
      ac_init_llvm_once();
#endif

   struct radv_shader_binary *binary = NULL;
   struct radv_shader_stage_key stage_key = {0};
   struct aco_shader_info ac_info;
   struct aco_compiler_options ac_opts;
   stage_key.keep_executable_info = keep_shader_info;
   radv_aco_convert_shader_info(&ac_info, &stage->info, &stage->args, compiler_info);
   radv_aco_fill_compiler_options(&ac_opts, compiler_info, &stage_key, NULL, false, dump_shader);
   aco_compile_shader(&ac_opts, &ac_info, 1, &stage->nir, &stage->args.ac, &radv_aco_build_shader_binary,
                      (void **)&binary);
   binary->info = stage->info;

   radv_postprocess_binary_config(compiler_info, binary, &stage->args);
   radv_shader_create_uncached(device, binary, false, NULL, debug, &prolog);
   if (!prolog)
      goto done;

   if (dump_shader) {
      struct radv_shader_binary_debug_info dbg = radv_parse_binary_debug_info(&device->compiler_info, binary);
      fprintf(stderr, "Raytracing prolog");
      fprintf(stderr, "\ndisasm:\n%s\n", dbg.disasm_string);
      simple_mtx_unlock(compiler_info->debug.shader_dump_mtx);
      radv_free_binary_debug_info(&dbg);
   }

done:
   free(binary);
   return prolog;
}

struct radv_shader_part *
radv_create_vs_prolog(struct radv_device *device, const struct radv_vs_prolog_key *key)
{
   const struct radv_compiler_info *compiler_info = &device->compiler_info;
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   bool dump_shader = RADV_DEBUG(instance, DUMP_PROLOGS);
   bool keep_shader_info = radv_device_fault_detection_enabled(device);

   struct radv_shader_part *prolog;

   struct radv_shader_stage stage = {0};
   stage.stage = key->next_stage;
   stage.info.stage = MESA_SHADER_VERTEX;
   stage.info.wave_size = key->wave32 ? 32 : 64;
   stage.info.vs.needs_instance_id = true;
   stage.info.vs.needs_base_instance = true;
   stage.info.vs.needs_draw_id = true;
   stage.info.vs.use_per_attribute_vb_descs = true;
   stage.info.vs.vb_desc_usage_mask = BITFIELD_MASK(key->num_attributes);
   stage.info.vs.has_prolog = true;
   stage.info.vs.as_ls = key->as_ls;
   stage.info.is_ngg = key->is_ngg;

   struct radv_graphics_state_key gfx_state = {0};

   radv_declare_shader_args(compiler_info, &gfx_state, &stage,
                            key->next_stage != MESA_SHADER_VERTEX ? MESA_SHADER_VERTEX : MESA_SHADER_NONE, NULL);

   stage.info.user_sgprs_locs = stage.args.user_sgprs_locs;
   stage.info.inline_push_constant_mask = stage.args.ac.inline_push_const_mask;

#if AMD_LLVM_AVAILABLE
   if (dump_shader || keep_shader_info)
      ac_init_llvm_once();
#endif

   struct radv_shader_part_binary *binary = NULL;
   struct radv_shader_stage_key stage_key = {0};
   struct aco_shader_info ac_info;
   struct aco_vs_prolog_info ac_prolog_info;
   struct aco_compiler_options ac_opts;
   stage_key.keep_executable_info = keep_shader_info;
   radv_aco_convert_shader_info(&ac_info, &stage.info, &stage.args, compiler_info);
   radv_aco_fill_compiler_options(&ac_opts, compiler_info, &stage_key, &gfx_state, false, dump_shader);
   radv_aco_convert_vs_prolog_key(&ac_prolog_info, key, &stage.args);
   aco_compile_vs_prolog(&ac_opts, &ac_info, &ac_prolog_info, &stage.args.ac, &radv_aco_build_shader_part,
                         (void **)&binary);

   prolog = radv_shader_part_create(device, binary, stage.info.wave_size);
   if (!prolog)
      goto fail;

   prolog->key.vs = *key;
   prolog->nontrivial_divisors = key->nontrivial_divisors;

   if (dump_shader) {
      fprintf(stderr, "Vertex prolog");
      fprintf(stderr, "\ndisasm:\n%s\n", prolog->disasm_string);
   }

   free(binary);

   return prolog;

fail:
   free(binary);
   return NULL;
}

struct radv_shader_part *
radv_create_ps_epilog(struct radv_device *device, const struct radv_ps_epilog_key *key,
                      struct radv_shader_part_binary **binary_out)
{
   const struct radv_compiler_info *compiler_info = &device->compiler_info;
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   bool dump_shader = RADV_DEBUG(instance, DUMP_EPILOGS);
   bool keep_shader_info = radv_device_fault_detection_enabled(device);

   struct radv_shader_part *epilog;
   struct radv_shader_args args = {0};

   struct radv_shader_info info = {0};
   info.stage = MESA_SHADER_FRAGMENT;
   info.wave_size = pdev->ps_wave_size;
   info.workgroup_size = 64;

   radv_declare_ps_epilog_args(compiler_info, key, &args);

#if AMD_LLVM_AVAILABLE
   if (dump_shader || keep_shader_info)
      ac_init_llvm_once();
#endif

   struct radv_shader_part_binary *binary = NULL;
   struct radv_shader_stage_key stage_key = {0};
   struct aco_shader_info ac_info;
   struct aco_ps_epilog_info ac_epilog_info = {0};
   struct aco_compiler_options ac_opts;
   stage_key.keep_executable_info = keep_shader_info;
   radv_aco_convert_shader_info(&ac_info, &info, &args, compiler_info);
   radv_aco_fill_compiler_options(&ac_opts, compiler_info, &stage_key, NULL, false, dump_shader);
   radv_aco_convert_ps_epilog_key(&ac_epilog_info, key, &args);
   aco_compile_ps_epilog(&ac_opts, &ac_info, &ac_epilog_info, &args.ac, &radv_aco_build_shader_part, (void **)&binary);

   binary->info.spi_shader_col_format = key->spi_shader_col_format;
   binary->info.cb_shader_mask = ac_get_cb_shader_mask(key->spi_shader_col_format);
   binary->info.db_shader_control =
      S_02880C_Z_EXPORT_ENABLE(key->has_depth_output && !key->ignore_depth_output) |
      S_02880C_STENCIL_TEST_VAL_EXPORT_ENABLE(key->has_stencil_output && !key->ignore_stencil_output) |
      S_02880C_MASK_EXPORT_ENABLE(key->has_sample_mask_output && !key->lower_1bit_sample_mask_to_discard) |
      S_02880C_KILL_ENABLE(key->lower_1bit_sample_mask_to_discard);
   binary->info.spi_shader_z_format = key->spi_shader_z_format;

   epilog = radv_shader_part_create(device, binary, info.wave_size);
   if (!epilog)
      goto fail;

   epilog->key.ps = *key;

   if (dump_shader) {
      fprintf(stderr, "Fragment epilog");
      fprintf(stderr, "\ndisasm:\n%s\n", epilog->disasm_string);
   }

   if (binary_out) {
      *binary_out = binary;
   } else {
      free(binary);
   }

   return epilog;

fail:
   free(binary);
   return NULL;
}

void
radv_shader_part_destroy(struct radv_device *device, struct radv_shader_part *shader_part)
{
   assert(shader_part->ref_count == 0);

   if (device->shader_use_invisible_vram) {
      /* Wait for any pending upload to complete, or we'll be writing into freed shader memory. */
      radv_shader_wait_for_upload(device, shader_part->upload_seq);
   }

   radv_free_shader_memory(device, shader_part->alloc);
   free(shader_part->disasm_string);
   free(shader_part);
}

uint64_t
radv_shader_get_va(const struct radv_shader *shader)
{
   return shader->va;
}

struct radv_shader *
radv_find_shader(struct radv_device *device, uint64_t pc)
{
   mtx_lock(&device->shader_arena_mutex);
   list_for_each_entry (struct radv_shader_arena, arena, &device->shader_arenas, list) {
#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#endif
      list_for_each_entry (union radv_shader_arena_block, block, &arena->entries, list) {
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif
         uint64_t start = radv_buffer_get_va(block->arena->bo) + block->offset;
         start &= ((1ull << 48) - 1);
         if (!block->freelist.prev && pc >= start && pc < start + block->size) {
            mtx_unlock(&device->shader_arena_mutex);
            return (struct radv_shader *)block->freelist.next;
         }
      }
   }

   mtx_unlock(&device->shader_arena_mutex);
   return NULL;
}

const char *
radv_get_shader_name(const struct radv_shader_info *info, mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      if (info->vs.as_ls)
         return "Vertex Shader as LS";
      else if (info->vs.as_es)
         return "Vertex Shader as ES";
      else if (info->is_ngg)
         return "Vertex Shader as ESGS";
      else
         return "Vertex Shader as VS";
   case MESA_SHADER_TESS_CTRL:
      return "Tessellation Control Shader";
   case MESA_SHADER_TESS_EVAL:
      if (info->tes.as_es)
         return "Tessellation Evaluation Shader as ES";
      else if (info->is_ngg)
         return "Tessellation Evaluation Shader as ESGS";
      else
         return "Tessellation Evaluation Shader as VS";
   case MESA_SHADER_GEOMETRY:
      return "Geometry Shader";
   case MESA_SHADER_FRAGMENT:
      return "Pixel Shader";
   case MESA_SHADER_COMPUTE:
      return info->type == RADV_SHADER_TYPE_TRAP_HANDLER ? "Trap Handler Shader" : "Compute Shader";
   case MESA_SHADER_MESH:
      return "Mesh Shader as NGG";
   case MESA_SHADER_TASK:
      return "Task Shader as CS";
   case MESA_SHADER_RAYGEN:
      return "Ray Generation Shader as CS Function";
   case MESA_SHADER_CLOSEST_HIT:
      return "Closest Hit Shader as CS Function";
   case MESA_SHADER_INTERSECTION:
      return "Intersection Shader as CS Function";
   case MESA_SHADER_ANY_HIT:
      return "Any Hit Shader as CS Function";
   case MESA_SHADER_MISS:
      return "Miss Shader as CS Function";
   case MESA_SHADER_CALLABLE:
      return "Callable Shader as CS Function";
   default:
      return "Unknown shader";
   };
}

unsigned
radv_compute_spi_ps_input(enum amd_gfx_level gfx_level, const struct radv_graphics_state_key *gfx_state,
                          const struct radv_shader_info *info)
{
   unsigned spi_ps_input;

   spi_ps_input = S_0286CC_PERSP_CENTER_ENA(info->ps.reads_persp_center) |
                  S_0286CC_PERSP_CENTROID_ENA(info->ps.reads_persp_centroid) |
                  S_0286CC_PERSP_SAMPLE_ENA(info->ps.reads_persp_sample) |
                  S_0286CC_LINEAR_CENTER_ENA(info->ps.reads_linear_center) |
                  S_0286CC_LINEAR_CENTROID_ENA(info->ps.reads_linear_centroid) |
                  S_0286CC_LINEAR_SAMPLE_ENA(info->ps.reads_linear_sample) |
                  S_0286CC_PERSP_PULL_MODEL_ENA(info->ps.reads_barycentric_model) |
                  S_0286CC_FRONT_FACE_ENA(info->ps.reads_front_face) |
                  S_0286CC_POS_FIXED_PT_ENA(info->ps.reads_pixel_coord);

   if (info->ps.reads_frag_coord_mask) {
      uint8_t mask = info->ps.reads_frag_coord_mask;

      for (unsigned i = 0; i < 4; i++) {
         if (mask & (1 << i))
            spi_ps_input |= S_0286CC_POS_X_FLOAT_ENA(1) << i;
      }

      if (gfx_state->adjust_frag_coord_z && info->ps.reads_frag_coord_mask & (1 << 2)) {
         spi_ps_input |= S_0286CC_ANCILLARY_ENA(1);
      }
   }

   if (info->ps.reads_sample_id || info->ps.reads_frag_shading_rate || info->ps.reads_layer) {
      spi_ps_input |= S_0286CC_ANCILLARY_ENA(1);
   }

   if (info->ps.reads_sample_mask_in || info->ps.reads_fully_covered) {
      spi_ps_input |= S_0286CC_SAMPLE_COVERAGE_ENA(1) |
                      S_02865C_COVERAGE_TO_SHADER_SELECT(gfx_level >= GFX12 && info->ps.reads_fully_covered);
   }

   /* POW_W_FLOAT requires that one set of perspective barycentric coordinates is enabled. */
   if (G_0286CC_POS_W_FLOAT_ENA(spi_ps_input) && !G_0286CC_PERSP_SAMPLE_ENA(spi_ps_input) &&
       !G_0286CC_PERSP_CENTER_ENA(spi_ps_input) && !G_0286CC_PERSP_CENTROID_ENA(spi_ps_input) &&
       !G_0286CC_PERSP_PULL_MODEL_ENA(spi_ps_input))
      spi_ps_input |= S_0286CC_PERSP_CENTER_ENA(1);

   if (!G_0286CC_PERSP_SAMPLE_ENA(spi_ps_input) && !G_0286CC_PERSP_CENTER_ENA(spi_ps_input) &&
       !G_0286CC_PERSP_CENTROID_ENA(spi_ps_input) && !G_0286CC_PERSP_PULL_MODEL_ENA(spi_ps_input) &&
       !G_0286CC_LINEAR_SAMPLE_ENA(spi_ps_input) && !G_0286CC_LINEAR_CENTER_ENA(spi_ps_input) &&
       !G_0286CC_LINEAR_CENTROID_ENA(spi_ps_input) && !G_0286CC_LINE_STIPPLE_TEX_ENA(spi_ps_input)) {
      /* At least one of PERSP_*, LINEAR_*, or LINE_STIPPLE_TEX must be enabled.
       * LINE_STIPPLE_TEX uses the least number of initialized VGPRs, so let's use it because
       * pixel throughput is limited by the number of initialized VGPRs.
       *
       * We can't set LINE_STIPPLE_TEX on GFX12 because it reduces primitive throughput to only
       * 1 SE. Other gens are fine (tested on Navi10, Navi21, Navi31).
       * TODO: Test Strix Halo.
       */
      if (gfx_level == GFX12)
         spi_ps_input |= S_0286CC_PERSP_SAMPLE_ENA(1);
      else
         spi_ps_input |= S_0286CC_LINE_STIPPLE_TEX_ENA(1);
   }

   return spi_ps_input;
}

const struct radv_userdata_info *
radv_get_user_sgpr_info(const struct radv_shader *shader, int idx)
{
   return &shader->info.user_sgprs_locs.shader_data[idx];
}

uint32_t
radv_get_user_sgpr_loc(const struct radv_shader *shader, int idx)
{
   const struct radv_userdata_info *loc = radv_get_user_sgpr_info(shader, idx);

   if (loc->sgpr_idx == -1)
      return 0;

   return shader->info.user_data_0 + loc->sgpr_idx * 4;
}

uint32_t
radv_get_user_sgpr(const struct radv_shader *shader, int idx)
{
   const uint32_t offset = radv_get_user_sgpr_loc(shader, idx);

   return offset ? ((offset - SI_SH_REG_OFFSET) >> 2) : 0;
}

void
radv_get_tess_wg_info(const struct radv_compiler_info *compiler_info, const ac_nir_tess_io_info *io_info,
                      unsigned tcs_vertices_out, unsigned tcs_num_input_vertices, unsigned tcs_num_lds_inputs,
                      unsigned *num_patches_per_wg, unsigned *lds_size)
{
   const uint32_t lds_input_vertex_size = get_tcs_input_vertex_stride(tcs_num_lds_inputs);

   ac_nir_compute_tess_wg_info(compiler_info->ac, io_info, tcs_vertices_out, compiler_info->key.ge_wave_size, false,
                               tcs_num_input_vertices, lds_input_vertex_size, 0, num_patches_per_wg, lds_size);
}

VkResult
radv_dump_shader_stats(struct radv_device *device, struct radv_pipeline *pipeline, struct radv_shader *shader,
                       FILE *output)
{
   VkPipelineExecutablePropertiesKHR *props = NULL;
   uint32_t prop_count = 0;
   VkResult result;

   VkPipelineInfoKHR pipeline_info = {0};
   pipeline_info.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
   pipeline_info.pipeline = radv_pipeline_to_handle(pipeline);

   result = radv_GetPipelineExecutablePropertiesKHR(radv_device_to_handle(device), &pipeline_info, &prop_count, NULL);
   if (result != VK_SUCCESS)
      return result;

   props = calloc(prop_count, sizeof(*props));
   if (!props)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   result = radv_GetPipelineExecutablePropertiesKHR(radv_device_to_handle(device), &pipeline_info, &prop_count, props);
   if (result != VK_SUCCESS)
      goto fail;

   for (unsigned exec_idx = 0; exec_idx < prop_count; exec_idx++) {
      mesa_shader_stage stage;
      if (radv_get_shader_from_executable_index(pipeline, exec_idx, &stage) != shader)
         continue;

      VkPipelineExecutableStatisticKHR *stats = NULL;
      uint32_t stat_count = 0;

      VkPipelineExecutableInfoKHR exec_info = {0};
      exec_info.pipeline = radv_pipeline_to_handle(pipeline);
      exec_info.executableIndex = exec_idx;

      result = radv_GetPipelineExecutableStatisticsKHR(radv_device_to_handle(device), &exec_info, &stat_count, NULL);
      if (result != VK_SUCCESS)
         goto fail;

      stats = calloc(stat_count, sizeof(*stats));
      if (!stats) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail;
      }

      result = radv_GetPipelineExecutableStatisticsKHR(radv_device_to_handle(device), &exec_info, &stat_count, stats);
      if (result != VK_SUCCESS) {
         free(stats);
         goto fail;
      }

      fprintf(output, "\n%s:\n", radv_get_shader_name(&shader->info, stage));
      fprintf(output, "*** SHADER STATS ***\n");

      for (unsigned i = 0; i < stat_count; i++) {
         fprintf(output, "%s: ", stats[i].name);
         switch (stats[i].format) {
         case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
            fprintf(output, "%s", stats[i].value.b32 == VK_TRUE ? "true" : "false");
            break;
         case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
            fprintf(output, "%" PRIi64, stats[i].value.i64);
            break;
         case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
            fprintf(output, "%" PRIu64, stats[i].value.u64);
            break;
         case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
            fprintf(output, "%f", stats[i].value.f64);
            break;
         default:
            UNREACHABLE("Invalid pipeline statistic format");
         }
         fprintf(output, "\n");
      }

      fprintf(output, "********************\n\n\n");

      free(stats);
   }

fail:
   free(props);
   return result;
}
