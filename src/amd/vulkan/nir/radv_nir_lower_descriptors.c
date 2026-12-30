/*
 * Copyright © 2020 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */
#include "ac_descriptors.h"
#include "ac_shader_util.h"
#include "aco_nir_call_attribs.h"
#include "gfx10_format_table.h"
#include "nir.h"
#include "nir_builder.h"
#include "radv_descriptor_set.h"
#include "radv_nir.h"
#include "radv_physical_device.h"
#include "radv_shader.h"
#include "radv_shader_args.h"

typedef struct {
   enum amd_gfx_level gfx_level;
   enum amd_gfx_level desc_gfx_level;
   uint32_t address32_hi;
   uint32_t sampled_image_desc_size;
   uint32_t combined_image_sampler_desc_size;
   uint32_t combined_image_sampler_offset;
   bool disable_aniso_single_level;
   bool has_image_load_dcc_bug;
   bool disable_tg4_trunc_coord;
   bool has_desc_resource_level;
   bool enable_custom_border_on_compute_queue;
   bool gfx10_descriptor_alias_robust;
   bool xclipse_minlod_emul;
   bool xclipse_lower_min_lod;
   bool gfx11_gather_offset;
   bool xclipse_minmax_emul;
   bool xclipse_filter16;

   const struct radv_shader_args *args;
   const struct radv_shader_info *info;
   const struct radv_shader_layout *layout;
} lower_descriptors_state;

static nir_def *
get_scalar_arg(nir_builder *b, unsigned size, struct ac_arg arg)
{
   assert(arg.used);
   return nir_load_scalar_arg_amd(b, size, .base = arg.arg_index);
}

static nir_def *
get_indirect_descriptors_addr(nir_builder *b, lower_descriptors_state *state)
{
   if (mesa_shader_stage_is_rt(b->shader->info.stage))
      return nir_load_param(b, RT_ARG_DESCRIPTORS);
   return get_scalar_arg(b, 1, state->args->descriptors[0]);
}

static nir_def *
get_indirect_push_constants_addr(nir_builder *b, lower_descriptors_state *state)
{
   if (mesa_shader_stage_is_rt(b->shader->info.stage))
      return nir_load_param(b, RT_ARG_PUSH_CONSTANTS);
   return get_scalar_arg(b, 1, state->args->ac.push_constants);
}

static nir_def *
get_dynamic_descriptors_addr(nir_builder *b, lower_descriptors_state *state)
{
   if (mesa_shader_stage_is_rt(b->shader->info.stage))
      return nir_load_param(b, RT_ARG_DYNAMIC_DESCRIPTORS);
   return get_scalar_arg(b, 1, state->args->ac.dynamic_descriptors);
}

static nir_def *
convert_pointer_to_64_bit(nir_builder *b, lower_descriptors_state *state, nir_def *ptr)
{
   return nir_pack_64_2x32_split(b, ptr, nir_imm_int(b, state->address32_hi));
}

static nir_def *
get_dynamic_descriptors_offset(nir_builder *b, lower_descriptors_state *state, uint32_t desc_set, uint32_t binding)
{
   struct radv_descriptor_set_layout *layout = state->layout->set[desc_set].layout;
   nir_def *dynamic_offset_start;

   if (state->layout->independent_sets) {
      nir_def *addr = get_scalar_arg(b, 1, state->args->ac.dynamic_descriptors_offset_addr);
      addr = convert_pointer_to_64_bit(b, state, addr);
      dynamic_offset_start = ac_nir_load_smem(b, 1, addr, nir_imm_int(b, desc_set * 4), 4, 0);
   } else {
      dynamic_offset_start = nir_imm_int(b, state->layout->set[desc_set].dynamic_offset_start);
   }

   nir_def *offset = nir_iadd_imm(b, dynamic_offset_start, layout->binding[binding].dynamic_offset_offset);

   return nir_imul_imm(b, offset, 16);
}

static nir_def *
load_desc_ptr(nir_builder *b, lower_descriptors_state *state, unsigned set)
{
   const struct radv_userdata_locations *user_sgprs_locs = &state->info->user_sgprs_locs;
   if (user_sgprs_locs->shader_data[AC_UD_INDIRECT_DESCRIPTORS].sgpr_idx != -1 ||
       mesa_shader_stage_is_rt(b->shader->info.stage)) {
      nir_def *addr = get_indirect_descriptors_addr(b, state);
      addr = convert_pointer_to_64_bit(b, state, addr);
      return ac_nir_load_smem(b, 1, addr, nir_imm_int(b, set * 4), 4, 0);
   }

   assert(state->args->descriptors[set].used);
   nir_def *res = get_scalar_arg(b, 1, state->args->descriptors[set]);
   nir_intrinsic_set_arg_num_lsb_zero(nir_def_as_intrinsic(res), 2);
   return res;
}

static nir_def *
load_heap_ptr(nir_builder *b, lower_descriptors_state *state, unsigned heap_idx)
{
   nir_def *res;
   if (mesa_shader_stage_is_rt(b->shader->info.stage)) {
      res = nir_load_param(b, heap_idx == RADV_HEAP_RESOURCE ? RT_ARG_HEAP_RESOURCE : RT_ARG_HEAP_SAMPLER);
   } else {
      assert(state->args->descriptors[heap_idx].used);
      res = get_scalar_arg(b, 1, state->args->descriptors[heap_idx]);
   }

   nir_intrinsic_set_arg_num_lsb_zero(nir_def_as_intrinsic(res), 2);
   return res;
}

static void
visit_vulkan_resource_index(nir_builder *b, lower_descriptors_state *state, nir_intrinsic_instr *intrin)
{
   unsigned desc_set = nir_intrinsic_desc_set(intrin);
   unsigned binding = nir_intrinsic_binding(intrin);
   struct radv_descriptor_set_layout *layout = state->layout->set[desc_set].layout;
   unsigned stride;

   nir_def *set_ptr, *offset;
   if (vk_descriptor_type_is_dynamic(layout->binding[binding].type)) {
      set_ptr = get_dynamic_descriptors_addr(b, state);
      offset = get_dynamic_descriptors_offset(b, state, desc_set, binding);
      stride = 16;
   } else {
      set_ptr = load_desc_ptr(b, state, desc_set);
      offset = nir_imm_int(b, layout->binding[binding].offset);
      stride = layout->binding[binding].size;
   }

   nir_def *binding_ptr = nir_imul_imm_nuw(b, intrin->src[0].ssa, stride);
   binding_ptr = nir_iadd_nuw(b, binding_ptr, offset);

   nir_def_replace(&intrin->def, nir_vec3(b, set_ptr, binding_ptr, nir_imm_int(b, stride)));
}

static void
visit_vulkan_resource_reindex(nir_builder *b, lower_descriptors_state *state, nir_intrinsic_instr *intrin)
{
   nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   assert(desc_type == nir_descriptor_type_uniform_buffer || desc_type == nir_descriptor_type_storage_buffer ||
          desc_type == nir_descriptor_type_acceleration_structure);

   nir_def *binding_ptr = nir_channel(b, intrin->src[0].ssa, 1);
   nir_def *stride = nir_channel(b, intrin->src[0].ssa, 2);

   nir_def *index = nir_imul_nuw(b, intrin->src[1].ssa, stride);
   binding_ptr = nir_iadd_nuw(b, binding_ptr, index);

   nir_def_replace(&intrin->def, nir_vector_insert_imm(b, intrin->src[0].ssa, binding_ptr, 1));
}

static void
visit_load_vulkan_descriptor(nir_builder *b, lower_descriptors_state *state, nir_intrinsic_instr *intrin)
{
   if (nir_intrinsic_desc_type(intrin) == nir_descriptor_type_acceleration_structure) {
      nir_def *addr = convert_pointer_to_64_bit(
         b, state, nir_iadd(b, nir_channel(b, intrin->src[0].ssa, 0), nir_channel(b, intrin->src[0].ssa, 1)));
      nir_def *desc = nir_load_global(b, 1, 64, addr, .access = ACCESS_NON_WRITEABLE);

      nir_def_rewrite_uses(&intrin->def, desc);
   } else {
      nir_def_rewrite_uses(&intrin->def, nir_vector_insert_imm(b, intrin->src[0].ssa, nir_imm_int(b, 0), 2));
   }
   nir_instr_remove(&intrin->instr);
}

static nir_def *
load_inline_buffer_descriptor(nir_builder *b, lower_descriptors_state *state, nir_def *rsrc)
{
   uint32_t desc[4];

   ac_build_raw_buffer_descriptor(state->desc_gfx_level, state->has_desc_resource_level, (uint64_t)state->address32_hi << 32,
                                  0xffffffff, desc);

   return nir_vec4(b, rsrc, nir_imm_int(b, desc[1]), nir_imm_int(b, desc[2]), nir_imm_int(b, desc[3]));
}

static nir_def *
load_buffer_descriptor(nir_builder *b, lower_descriptors_state *state, nir_def *rsrc, unsigned access)
{
   if (access & ACCESS_NON_UNIFORM)
      return nir_iadd(b, nir_channel(b, rsrc, 0), nir_channel(b, rsrc, 1));

   nir_def *desc_set = convert_pointer_to_64_bit(b, state, nir_channel(b, rsrc, 0));
   return ac_nir_load_smem(b, 4, desc_set, nir_channel(b, rsrc, 1), 4, 0);
}

static nir_def *
load_ubo_descriptor(nir_builder *b, lower_descriptors_state *state, nir_def *rsrc, unsigned access)
{
   nir_binding binding = nir_chase_binding(nir_src_for_ssa(rsrc));

   /* If binding.success=false, then this is a variable pointer, which we don't support with
    * VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK.
    */
   if (binding.success) {
      struct radv_descriptor_set_layout *layout = state->layout->set[binding.desc_set].layout;
      if (layout->binding[binding.binding].type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         rsrc = nir_iadd(b, nir_channel(b, rsrc, 0), nir_channel(b, rsrc, 1));
         return load_inline_buffer_descriptor(b, state, rsrc);
      }
   }

   return load_buffer_descriptor(b, state, rsrc, access);
}

static void
visit_ssbo_descriptor_amd(nir_builder *b, lower_descriptors_state *state, nir_intrinsic_instr *intrin)
{
   nir_def *rsrc = intrin->src[0].ssa;
   nir_def *desc;

   if (nir_intrinsic_access(intrin) & ACCESS_NON_UNIFORM) {
      nir_def *ptr = nir_iadd(b, nir_channel(b, rsrc, 0), nir_channel(b, rsrc, 1));
      ptr = convert_pointer_to_64_bit(b, state, ptr);
      desc = nir_load_global(b, 4, 32, ptr, .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER, .align_mul = 16);
   } else {
      /* load the entire descriptor so it can be CSE'd */
      nir_def *ptr = convert_pointer_to_64_bit(b, state, nir_channel(b, rsrc, 0));
      desc = ac_nir_load_smem(b, 4, ptr, nir_channel(b, rsrc, 1), 4, 0);
   }

   nir_def_replace(&intrin->def, desc);
}

static nir_def *
get_sampler_desc(nir_builder *b, lower_descriptors_state *state, nir_deref_instr *deref, nir_def *index,
                 enum ac_descriptor_type desc_type, bool non_uniform, nir_tex_instr *tex, bool write)
{
   nir_def *desc_ptr = NULL;
   uint32_t offset = 0;
   uint32_t plane_offset;

   if (deref) {
      nir_variable *var = nir_deref_instr_get_variable(deref);
      assert(var && !index);
      unsigned desc_set = var->data.descriptor_set;
      unsigned binding_index = var->data.binding;

      struct radv_descriptor_set_layout *layout = state->layout->set[desc_set].layout;
      struct radv_descriptor_set_binding_layout *binding = &layout->binding[binding_index];

      while (deref->deref_type != nir_deref_type_var) {
         assert(deref->deref_type == nir_deref_type_array);
         unsigned array_size = MAX2(glsl_get_aoa_size(deref->type), 1);
         array_size *= binding->size;

         nir_def *tmp = nir_imul_imm_nuw(b, deref->arr.index.ssa, array_size);

         if (index) {
            index = nir_iadd_nuw(b, tmp, index);
         } else {
            index = tmp;
         }

         deref = nir_deref_instr_parent(deref);
      }

      offset = binding->offset;
      if (desc_type == AC_DESC_SAMPLER && binding->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
         offset += state->combined_image_sampler_offset;

      desc_ptr = load_desc_ptr(b, state, desc_set);
      plane_offset = state->combined_image_sampler_desc_size;
   } else {
      desc_ptr = load_heap_ptr(b, state, desc_type == AC_DESC_SAMPLER ? RADV_HEAP_SAMPLER : RADV_HEAP_RESOURCE);
      plane_offset = state->sampled_image_desc_size;
   }

   unsigned size = 8;
   switch (desc_type) {
   case AC_DESC_IMAGE:
   case AC_DESC_PLANE_0:
      break;
   case AC_DESC_FMASK:
      /* The FMASK T# follows the colour T#, on Xclipse too (RADV_XCLIPSE_FMASK, formats 96/97).
       * The July attempt read FMASK through the colour T#, which returned colour bits: that, not
       * the texture unit, was why FMASK "never engaged" on the 920. */
      offset += 32;
      break;
   case AC_DESC_PLANE_1:
      offset += plane_offset;
      break;
   case AC_DESC_SAMPLER:
      size = RADV_SAMPLER_DESC_SIZE / 4;
      break;
   case AC_DESC_BUFFER:
      size = RADV_BUFFER_DESC_SIZE / 4;
      break;
   case AC_DESC_PLANE_2:
      offset += 2 * plane_offset;
      break;
   }

   nir_def *index_offset = index ? nir_iadd_imm_nuw(b, index, offset) : nir_imm_int(b, offset);

   if (non_uniform)
      return nir_iadd(b, desc_ptr, index_offset);

   nir_def *addr = convert_pointer_to_64_bit(b, state, desc_ptr);
   nir_def *desc = ac_nir_load_smem(b, size, addr, index_offset, size * 4u, 0);

   if (desc_type == AC_DESC_IMAGE && state->has_image_load_dcc_bug && !tex && !write) {
      nir_def *rsrc6 = nir_channel(b, desc, 6);

      /* WRITE_COMPRESS_ENABLE must be 0 for all image loads to workaround a
       * hardware bug.
       */
      rsrc6 = nir_iand_imm(b, rsrc6, C_00A018_WRITE_COMPRESS_ENABLE);

      desc = nir_vector_insert_imm(b, desc, rsrc6, 6);
   }

   if ((desc_type == AC_DESC_IMAGE || desc_type == AC_DESC_FMASK) && state->gfx10_descriptor_alias_robust) {
      nir_def *rsrc3 = nir_channel(b, desc, 3);

      /* GFX10 has a broken descriptor type check for images.
       * It checks if the full 4 msb are zero, but for buffer descriptors, only the last two are
       * the resource type (0), the others are OOB_SELECT and not zero.
       *
       * To workaround this, zero OOB_SELECT when needed.
       */
      nir_def *is_image = nir_test_mask(b, rsrc3, (uint32_t)~C_008F0C_TYPE);
      nir_def *as_buffer = nir_iand_imm(b, rsrc3, C_008F0C_OOB_SELECT);
      rsrc3 = nir_bcsel(b, is_image, rsrc3, as_buffer);

      desc = nir_vector_insert_imm(b, desc, rsrc3, 3);
   }

   if (desc_type == AC_DESC_SAMPLER && tex->op == nir_texop_tg4 && state->disable_tg4_trunc_coord) {
      nir_def *rsrc0 = nir_channel(b, desc, 0);

      /* We want to always use the linear filtering truncation behaviour for
       * nir_texop_tg4, even if the sampler uses nearest/point filtering.
       */
      rsrc0 = nir_iand_imm(b, rsrc0, C_008F30_TRUNC_COORD);

      desc = nir_vector_insert_imm(b, desc, rsrc0, 0);
   }

   if (!state->enable_custom_border_on_compute_queue && desc_type == AC_DESC_SAMPLER &&
       (b->shader->info.stage == MESA_SHADER_COMPUTE || b->shader->info.stage == MESA_SHADER_TASK ||
        mesa_shader_stage_is_rt(b->shader->info.stage))) {
      nir_def *rsrc3 = nir_channel(b, desc, 3);

      /* Replace custom border color by transparent black to prevent GPU hangs when task/compute/RT
       * shaders are executed on the compute queue because the hw is fundamentally broken and it
       * can't support multiple color palettes.
       */
      nir_def *border_color_type = nir_iand_imm(b, rsrc3, ~C_008F3C_BORDER_COLOR_TYPE);
      nir_def *is_custom_border_color =
         nir_ieq_imm(b, border_color_type, S_008F3C_BORDER_COLOR_TYPE(V_008F3C_SQ_TEX_BORDER_COLOR_REGISTER));

      if (b->shader->info.stage == MESA_SHADER_COMPUTE || mesa_shader_stage_is_rt(b->shader->info.stage)) {
         nir_def *is_compute_queue;
         if (b->shader->info.stage == MESA_SHADER_COMPUTE) {
            is_compute_queue =
               ac_nir_unpack_arg(b, &state->args->ac, state->args->cs_state, CS_STATE_IS_COMPUTE_QUEUE__SHIFT,
                                 util_bitcount(CS_STATE_IS_COMPUTE_QUEUE__MASK));
         } else {
            is_compute_queue = nir_load_param(b, RT_ARG_IS_COMPUTE_QUEUE);
         }

         rsrc3 = nir_bcsel(b, nir_iand(b, nir_ieq_imm(b, is_compute_queue, 1), is_custom_border_color),
                           nir_iand_imm(b, rsrc3, C_008F3C_BORDER_COLOR_TYPE), rsrc3);
      } else {
         assert(b->shader->info.stage == MESA_SHADER_TASK);
         rsrc3 = nir_bcsel(b, is_custom_border_color, nir_iand_imm(b, rsrc3, C_008F3C_BORDER_COLOR_TYPE), rsrc3);
      }

      desc = nir_vector_insert_imm(b, desc, rsrc3, 3);
   }

   return desc;
}

static void
update_image_intrinsic(nir_builder *b, lower_descriptors_state *state, nir_intrinsic_instr *intrin)
{
   nir_deref_instr *deref = nir_src_as_deref(intrin->src[0]);
   const enum glsl_sampler_dim dim = glsl_get_sampler_dim(deref->type);
   bool is_load =
      intrin->intrinsic == nir_intrinsic_image_deref_load || intrin->intrinsic == nir_intrinsic_image_deref_sparse_load;

   nir_def *desc = get_sampler_desc(b, state, deref, NULL, dim == GLSL_SAMPLER_DIM_BUF ? AC_DESC_BUFFER : AC_DESC_IMAGE,
                                    nir_intrinsic_access(intrin) & ACCESS_NON_UNIFORM, NULL, !is_load);

   if (intrin->intrinsic == nir_intrinsic_image_deref_descriptor_amd) {
      nir_def_replace(&intrin->def, desc);
   } else {
      nir_rewrite_image_intrinsic(intrin, desc, nir_image_intrinsic_type_bindless);
   }
}

static void
lower_load_heap_descriptor(nir_builder *b, lower_descriptors_state *state, nir_intrinsic_instr *intrin)
{
   nir_resource_type resource_type = nir_intrinsic_resource_type(intrin);
   assert(resource_type != nir_resource_type_sampler);

   nir_def *heap_ptr = load_heap_ptr(b, state, RADV_HEAP_RESOURCE);
   nir_def *desc;

   if (resource_type == nir_resource_type_acceleration_structure) {
      nir_def *addr = convert_pointer_to_64_bit(b, state, nir_iadd(b, heap_ptr, intrin->src[0].ssa));
      desc = nir_build_load_global(b, 1, 64, addr, .access = ACCESS_NON_WRITEABLE);
   } else {
      desc = nir_vec3(b, heap_ptr, intrin->src[0].ssa, nir_imm_int(b, 0));
   }

   nir_def_replace(&intrin->def, desc);
}

static void
lower_load_resource_heap_data(nir_builder *b, lower_descriptors_state *state, nir_intrinsic_instr *intrin)
{
   nir_def *heap_ptr = load_heap_ptr(b, state, RADV_HEAP_RESOURCE);
   nir_def *addr = convert_pointer_to_64_bit(b, state, nir_iadd(b, heap_ptr, intrin->src[0].ssa));

   nir_def *data = nir_build_load_global(b, intrin->def.num_components, intrin->def.bit_size, addr,
                                         .access = ACCESS_NON_WRITEABLE, .align_mul = nir_intrinsic_align_mul(intrin),
                                         .align_offset = nir_intrinsic_align_offset(intrin));

   nir_def_replace(&intrin->def, data);
}

static void
lower_image_heap_intrinsic(nir_builder *b, lower_descriptors_state *state, nir_intrinsic_instr *intrin)
{
   const bool is_load =
      intrin->intrinsic == nir_intrinsic_image_heap_load || intrin->intrinsic == nir_intrinsic_image_heap_sparse_load;
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intrin);

   nir_def *desc =
      get_sampler_desc(b, state, NULL, intrin->src[0].ssa, dim == GLSL_SAMPLER_DIM_BUF ? AC_DESC_BUFFER : AC_DESC_IMAGE,
                       nir_intrinsic_access(intrin) & ACCESS_NON_UNIFORM, NULL, !is_load);

   if (intrin->intrinsic == nir_intrinsic_image_heap_descriptor_amd) {
      nir_def_replace(&intrin->def, desc);
   } else {
      nir_rewrite_image_intrinsic(intrin, desc, nir_image_intrinsic_type_bindless);
   }
}

static bool
can_increase_load_size(nir_intrinsic_instr *intrin, unsigned offset, unsigned old, unsigned new)
{
   /* Only increase the size of loads if doing so won't extend into a new page/cache-line. */
   unsigned align_mul = MIN2(nir_intrinsic_align_mul(intrin), 64u);
   unsigned end = (nir_intrinsic_align_offset(intrin) + offset + old) & (align_mul - 1);
   return (new - old) <= (align_mul - end);
}

static nir_def *
load_push_constant(nir_builder *b, lower_descriptors_state *state, nir_intrinsic_instr *intrin)
{
   unsigned base = 0;
   unsigned bit_size = intrin->def.bit_size;
   unsigned count = intrin->def.num_components * (bit_size / 32u);
   assert(bit_size >= 32);

   nir_def *src_def = NULL;
   nir_def *addr = NULL;
   nir_def *offset = NULL;
   unsigned const_offset = -1;

   switch (intrin->intrinsic) {
   case nir_intrinsic_load_user_data_amd:
      src_def = nir_imm_int(b, 0);
      const_offset = 0;
      break;

   case nir_intrinsic_load_push_constant:
      base = nir_intrinsic_base(intrin);
      src_def = intrin->src[0].ssa;
      if (nir_src_is_const(intrin->src[0]))
         const_offset = (base + nir_src_as_uint(intrin->src[0])) / 4u;

      break;

   default:
      UNREACHABLE("unsupported push constant intrinsic");
   }

   const unsigned max_push_constant = sizeof(state->args->ac.inline_push_const_mask) * 8u;

   nir_component_mask_t comps_read = nir_def_components_read(&intrin->def);

   nir_def *data[NIR_MAX_VEC_COMPONENTS * 2];
   unsigned num_loads = 0;
   for (unsigned start = 0; start < count;) {
      if (!(comps_read & BITFIELD64_BIT(start >> (bit_size == 64 ? 1 : 0)))) {
         data[num_loads++] = nir_undef(b, 1, 32);
         start += 1;
         continue;
      }

      /* Try to use inline push constants when possible. */
      unsigned inline_idx = const_offset + start;
      if (const_offset != -1 && inline_idx < max_push_constant &&
          (state->args->ac.inline_push_const_mask & BITFIELD64_BIT(inline_idx))) {
         inline_idx = util_bitcount64(state->args->ac.inline_push_const_mask & BITFIELD64_MASK(inline_idx));
         data[num_loads++] = get_scalar_arg(b, 1, state->args->ac.inline_push_consts[inline_idx]);
         start += 1;
         continue;
      }

      if (!state->args->ac.push_constants.used && !mesa_shader_stage_is_rt(b->shader->info.stage)) {
         /* Assume this is an inlined push constant load which was expanded to include dwords which are not inlined.
          * RT stages use neither shader args nor inlined push constants, so skip this for RT shaders.
          */
         assert(const_offset != -1);
         data[num_loads++] = nir_undef(b, 1, 32);
         start += 1;
         continue;
      }

      /* user_data is expected to be always inlined into SGPR args */
      assert(intrin->intrinsic != nir_intrinsic_load_user_data_amd);

      if (!offset) {
         addr = get_indirect_push_constants_addr(b, state);
         addr = convert_pointer_to_64_bit(b, state, addr);
         offset = nir_iadd_imm_nuw(b, src_def, base);
      }

      /* Decrease to supported size. */
      unsigned size = count - start;
      size = state->gfx_level >= GFX12 && size == 3 ? 3 : (1 << (util_last_bit(size) - 1));

      /* Try to round up to power of two instead. */
      if (size < (count - start) && can_increase_load_size(intrin, start * 4, size, size * 2))
         size *= 2;

      nir_def *load_offset = nir_iadd_imm_nuw(b, offset, start * 4);
      nir_def *load_addr = nir_iadd(b, addr, nir_u2u64(b, load_offset));

      data[num_loads++] =
         nir_load_global(b, size, 32, load_addr, .align_mul = 4,
                         .access = nir_intrinsic_access(intrin) | ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
      start += size;
   }
   return nir_extract_bits(b, data, num_loads, 0, intrin->def.num_components, bit_size);
}

static bool
lower_descriptors_early_intrin(nir_builder *b, nir_intrinsic_instr *intrin, void *_state)
{
   lower_descriptors_state *state = _state;
   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *rsrc;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_ubo:
      rsrc = load_ubo_descriptor(b, state, intrin->src[0].ssa, nir_intrinsic_access(intrin));
      nir_src_rewrite(&intrin->src[0], rsrc);
      break;
   default:
      return false;
   }
   return true;
}

static bool
lower_descriptors_intrin(nir_builder *b, lower_descriptors_state *state, nir_intrinsic_instr *intrin)
{
   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *rsrc;
   switch (intrin->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      visit_vulkan_resource_index(b, state, intrin);
      break;
   case nir_intrinsic_vulkan_resource_reindex:
      visit_vulkan_resource_reindex(b, state, intrin);
      break;
   case nir_intrinsic_load_vulkan_descriptor:
      visit_load_vulkan_descriptor(b, state, intrin);
      break;
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      rsrc = load_buffer_descriptor(b, state, intrin->src[0].ssa, nir_intrinsic_access(intrin));
      nir_src_rewrite(&intrin->src[0], rsrc);
      break;
   case nir_intrinsic_store_ssbo:
      rsrc = load_buffer_descriptor(b, state, intrin->src[1].ssa, nir_intrinsic_access(intrin));
      nir_src_rewrite(&intrin->src[1], rsrc);
      break;
   case nir_intrinsic_ssbo_descriptor_amd:
      visit_ssbo_descriptor_amd(b, state, intrin);
      break;
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_descriptor_amd:
      update_image_intrinsic(b, state, intrin);
      break;
   case nir_intrinsic_load_user_data_amd:
   case nir_intrinsic_load_push_constant: {
      nir_def_replace(&intrin->def, load_push_constant(b, state, intrin));
      break;
   }
   case nir_intrinsic_load_heap_descriptor:
      lower_load_heap_descriptor(b, state, intrin);
      break;
   case nir_intrinsic_load_resource_heap_data:
      lower_load_resource_heap_data(b, state, intrin);
      break;
   case nir_intrinsic_image_heap_load:
   case nir_intrinsic_image_heap_sparse_load:
   case nir_intrinsic_image_heap_store:
   case nir_intrinsic_image_heap_atomic:
   case nir_intrinsic_image_heap_atomic_swap:
   case nir_intrinsic_image_heap_size:
   case nir_intrinsic_image_heap_samples:
   case nir_intrinsic_image_heap_descriptor_amd:
      lower_image_heap_intrinsic(b, state, intrin);
      break;
   default:
      return false;
   }

   return true;
}

/* Xclipse 920: the texture unit ignores the descriptor MIN_LOD (VK_EXT_image_view_min_lod),
 * whatever encoding it is given. The descriptor still carries the view minLod in the GFX11
 * MIN_LOD_LO/HI fields (u4.8, absolute mip level), so read it back and apply it here:
 * sampling clamps lambda to minLod - BASE_LEVEL (the _cl clamp is relative to the view base),
 * and a fetch below floor(minLod - BASE_LEVEL) reads an invalid texel (zero).
 */
static void
xclipse_apply_view_min_lod(nir_builder *b, nir_tex_instr *tex, nir_def *image)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txl:
   case nir_texop_txf:
   case nir_texop_tg4:
      break;
   default:
      return;
   }
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF || tex->sampler_dim == GLSL_SAMPLER_DIM_MS ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS || tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      return;
   if (image->num_components < 8 || ((tex->op == nir_texop_txf || tex->op == nir_texop_tg4) && tex->is_sparse))
      return;

   nir_def *lo = nir_ushr_imm(b, nir_channel(b, image, 5), 27);
   nir_def *hi = nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, image, 6), 0x7f), 5);
   nir_def *min_lod_fixed = nir_ior(b, lo, hi);
   nir_def *base_level = nir_ubfe_imm(b, nir_channel(b, image, 3), 12, 4);
   nir_def *rel = nir_fsub(b, nir_fmul_imm(b, nir_u2f32(b, min_lod_fixed), 1.0 / 256.0), nir_u2f32(b, base_level));
   rel = nir_fmax(b, rel, nir_imm_float(b, 0.0));

   /* A gather reads the base level (or, with VK_AMD_texture_gather_bias_lod, the nearest level to
    * an explicit lod): below floor(minLod) its texels are invalid, as for a fetch. Implicit-lod
    * AMD gathers are left alone.
    */
   if (tex->op == nir_texop_tg4) {
      if (tex->is_gather_implicit_lod && nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0)
         return;
      int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *level = nir_imm_int(b, 0);
      if (lod_idx >= 0)
         level = nir_iadd_imm(
            b, nir_f2i32(b, nir_fceil(b, nir_fadd_imm(b, nir_f2f32(b, tex->src[lod_idx].src.ssa), 0.5))), -1);
      nir_def *invalid = nir_ilt(b, level, nir_f2i32(b, nir_ffloor(b, rel)));
      b->cursor = nir_after_instr(&tex->instr);
      nir_def *zero = nir_imm_zero(b, tex->def.num_components, tex->def.bit_size);
      nir_def_rewrite_uses_after(&tex->def, nir_bcsel(b, invalid, zero, &tex->def));
      b->cursor = nir_before_instr(&tex->instr);
      return;
   }

   if (tex->op == nir_texop_txf) {
      int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *lod = lod_idx >= 0 ? tex->src[lod_idx].src.ssa : nir_imm_int(b, 0);
      if (lod->bit_size != 32)
         lod = nir_i2i32(b, lod);
      nir_def *invalid = nir_ilt(b, lod, nir_f2i32(b, nir_ffloor(b, rel)));
      b->cursor = nir_after_instr(&tex->instr);
      nir_def *zero = nir_imm_zero(b, tex->def.num_components, tex->def.bit_size);
      nir_def *res = nir_bcsel(b, invalid, zero, &tex->def);
      nir_def_rewrite_uses_after(&tex->def, res);
      b->cursor = nir_before_instr(&tex->instr);
      return;
   }

   if (tex->op == nir_texop_txl) {
      int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      if (lod_idx < 0)
         return;
      nir_def *lod = tex->src[lod_idx].src.ssa;
      nir_src_rewrite(&tex->src[lod_idx].src, nir_fmax(b, lod, nir_f2fN(b, rel, lod->bit_size)));
      return;
   }

   int min_idx = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
   if (min_idx >= 0) {
      nir_def *old = tex->src[min_idx].src.ssa;
      nir_src_rewrite(&tex->src[min_idx].src, nir_fmax(b, old, nir_f2fN(b, rel, old->bit_size)));
   } else {
      nir_tex_instr_add_src(tex, nir_tex_src_min_lod, rel);
   }
}

static bool
lower_descriptors_tex(nir_builder *b, lower_descriptors_state *state, nir_tex_instr *tex)
{
   b->cursor = nir_before_instr(&tex->instr);

   nir_deref_instr *texture_deref_instr = NULL;
   nir_deref_instr *sampler_deref_instr = NULL;
   nir_def *texture_heap_offset = NULL;
   nir_def *sampler_heap_offset = NULL;
   int plane = -1;

   nir_def *image = NULL;
   nir_def *sampler = NULL;

   for (unsigned i = 0; i < tex->num_srcs; i++) {
      switch (tex->src[i].src_type) {
      case nir_tex_src_texture_deref:
         texture_deref_instr = nir_src_as_deref(tex->src[i].src);
         break;
      case nir_tex_src_sampler_deref:
         sampler_deref_instr = nir_src_as_deref(tex->src[i].src);
         break;
      case nir_tex_src_plane:
         plane = nir_src_as_int(tex->src[i].src);
         break;
      case nir_tex_src_sampler_handle:
         sampler = tex->src[i].src.ssa;
         break;
      case nir_tex_src_texture_heap_offset:
         texture_heap_offset = tex->src[i].src.ssa;
         break;
      case nir_tex_src_sampler_heap_offset:
         sampler_heap_offset = tex->src[i].src.ssa;
         break;
      default:
         break;
      }
   }

   if (plane >= 0) {
      assert(tex->op != nir_texop_txf_ms && tex->op != nir_texop_samples_identical);
      assert(tex->sampler_dim != GLSL_SAMPLER_DIM_BUF);
      image = get_sampler_desc(b, state, texture_deref_instr, texture_heap_offset, AC_DESC_PLANE_0 + plane,
                               tex->texture_non_uniform, tex, false);
   } else if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      image = get_sampler_desc(b, state, texture_deref_instr, texture_heap_offset, AC_DESC_BUFFER,
                               tex->texture_non_uniform, tex, false);
   } else if (tex->op == nir_texop_fragment_mask_fetch_amd) {
      image = get_sampler_desc(b, state, texture_deref_instr, texture_heap_offset, AC_DESC_FMASK,
                               tex->texture_non_uniform, tex, false);
   } else {
      image = get_sampler_desc(b, state, texture_deref_instr, texture_heap_offset, AC_DESC_IMAGE,
                               tex->texture_non_uniform, tex, false);
   }

   if (sampler_deref_instr || sampler_heap_offset) {
      assert(!sampler);
      sampler = get_sampler_desc(b, state, sampler_deref_instr, sampler_heap_offset, AC_DESC_SAMPLER,
                                 tex->sampler_non_uniform, tex, false);
   }

   if (sampler && state->disable_aniso_single_level && tex->sampler_dim < GLSL_SAMPLER_DIM_RECT) {
      /* Disable anisotropic filtering if BASE_LEVEL == LAST_LEVEL.
       *
       * GFX6-GFX7:
       *   If BASE_LEVEL == LAST_LEVEL, the shader must disable anisotropic
       *   filtering manually. The driver sets img7 to a mask clearing
       *   MAX_ANISO_RATIO if BASE_LEVEL == LAST_LEVEL. The shader must do:
       *     s_and_b32 samp0, samp0, img7
       *
       * GFX8:
       *   The ANISO_OVERRIDE sampler field enables this fix in TA.
       */
      /* TODO: This is unnecessary for combined image+sampler.
       * We can do this when updating the desc set. */
      nir_def *comp[4];
      for (unsigned i = 0; i < 4; i++)
         comp[i] = nir_channel(b, sampler, i);
      comp[0] = nir_iand(b, comp[0], nir_channel(b, image, 7));

      sampler = nir_vec(b, comp, 4);
   }

   if (tex->op == nir_texop_descriptor_amd) {
      nir_def_replace(&tex->def, image);
      return true;
   }

   /* The other operations are left to xclipse_lower_tex_emul. */
   if (state->xclipse_minlod_emul && plane < 0 && tex->op == nir_texop_tg4)
      xclipse_apply_view_min_lod(b, tex, image);

   for (unsigned i = 0; i < tex->num_srcs; i++) {
      switch (tex->src[i].src_type) {
      case nir_tex_src_texture_deref:
         tex->src[i].src_type = nir_tex_src_texture_handle;
         nir_src_rewrite(&tex->src[i].src, image);
         break;
      case nir_tex_src_sampler_deref:
         tex->src[i].src_type = nir_tex_src_sampler_handle;
         nir_src_rewrite(&tex->src[i].src, sampler);
         break;
      case nir_tex_src_sampler_handle:
         nir_src_rewrite(&tex->src[i].src, sampler);
         break;
      case nir_tex_src_texture_heap_offset:
         tex->src[i].src_type = nir_tex_src_texture_handle;
         nir_src_rewrite(&tex->src[i].src, image);
         break;
      case nir_tex_src_sampler_heap_offset:
         tex->src[i].src_type = nir_tex_src_sampler_handle;
         nir_src_rewrite(&tex->src[i].src, sampler);
         break;
      default:
         break;
      }
   }

   return true;
}

static bool
lower_descriptors_instr(nir_builder *b, nir_instr *instr, void *_state)
{
   lower_descriptors_state *state = _state;

   if (instr->type == nir_instr_type_tex)
      return lower_descriptors_tex(b, state, nir_instr_as_tex(instr));
   else if (instr->type == nir_instr_type_intrinsic)
      return lower_descriptors_intrin(b, state, nir_instr_as_intrinsic(instr));

   return false;
}

/* Unclamped lambda (relative to the view base level) at the coordinates of tex. */
static nir_def *
xclipse_query_lambda(nir_builder *b, nir_tex_instr *tex)
{
   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   int samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (coord_idx < 0 || tex_idx < 0 || samp_idx < 0)
      return NULL;

   /* A lod query takes no array layer, except on cubes: ac_nir_lower_tex_coords already turned
    * those into (sc, tc, face + 8 * layer) with is_array set, for lod queries as well.
    */
   nir_def *coord = tex->src[coord_idx].src.ssa;
   if (tex->is_array && tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
      coord = nir_trim_vector(b, coord, coord->num_components - 1);
   if (coord->bit_size != 32)
      coord = nir_f2f32(b, coord);

   nir_tex_instr *q = nir_tex_instr_create(b->shader, 3);
   q->op = nir_texop_lod;
   q->sampler_dim = tex->sampler_dim;
   q->is_array = tex->is_array;
   q->is_shadow = false;
   q->dest_type = nir_type_float32;
   q->texture_index = tex->texture_index;
   q->sampler_index = tex->sampler_index;
   q->texture_non_uniform = tex->texture_non_uniform;
   q->sampler_non_uniform = tex->sampler_non_uniform;
   q->coord_components = coord->num_components;
   q->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   q->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex->src[tex_idx].src.ssa);
   q->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, tex->src[samp_idx].src.ssa);
   nir_def_init(&q->instr, &q->def, 2, 32);
   nir_builder_instr_insert(b, &q->instr);
   return nir_channel(b, &q->def, 1);
}

/* Lambda of an explicit-gradient sample, isotropic: log2(max(|ddx * size|, |ddy * size|)). */
static nir_def *
xclipse_grad_lambda(nir_builder *b, nir_tex_instr *tex, nir_def *ddx, nir_def *ddy)
{
   int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   if (tex_idx < 0 || tex->src[tex_idx].src.ssa->num_components < 8)
      return NULL;

   /* Base level size from the T# (resinfo is already lowered at this point). */
   unsigned n = ddx->num_components;
   nir_def *desc = tex->src[tex_idx].src.ssa;
   nir_def *base = nir_ubfe_imm(b, nir_channel(b, desc, 3), 12, 4);
   nir_def *dims[3];
   dims[0] = nir_iadd_imm(b, nir_ior(b, nir_ubfe_imm(b, nir_channel(b, desc, 1), 30, 2),
                                     nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, desc, 2), 0x3fff), 2)), 1);
   dims[1] = nir_iadd_imm(b, nir_ubfe_imm(b, nir_channel(b, desc, 2), 14, 14), 1);
   dims[2] = nir_iadd_imm(b, nir_iand_imm(b, nir_channel(b, desc, 4), 0x1fff), 1);
   for (unsigned c = 0; c < n; c++)
      dims[c] = nir_umax(b, nir_ushr(b, dims[c], base), nir_imm_int(b, 1));
   nir_def *size = nir_u2f32(b, nir_vec(b, dims, n));
   /* Cube gradients were already projected to the face by ac_nir_lower_tex_coords. The face spans
    * 2 in those units, but the hardware (and the CTS reference) take lambda from them unhalved:
    * measured, halving is one level off on every textureGradClamp cube case.
    */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)
      size = nir_u2f32(b, nir_vec2(b, dims[0], dims[0]));
   nir_def *dx = nir_fmul(b, nir_f2f32(b, ddx), size);
   nir_def *dy = nir_fmul(b, nir_f2f32(b, ddy), size);
   nir_def *rho2 = n == 1 ? nir_fmax(b, nir_fmul(b, dx, dx), nir_fmul(b, dy, dy))
                          : nir_fmax(b, nir_fdot(b, dx, dx), nir_fdot(b, dy, dy));
   return nir_fmul_imm(b, nir_flog2(b, rho2), 0.5);
}

/* Lower nir_tex_src_min_lod (SPIR-V MinLod, and the emulated view minLod) without the _cl
 * sample variants: an explicit lod is clamped directly, an implicit one gets the missing part
 * added as a bias, and gradients are scaled by 2^missing. The lambda query sits behind a
 * wave-uniform branch so a zero clamp costs no extra texture instruction.
 */
static bool
xclipse_lower_min_lod_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   int min_idx = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
   if (min_idx < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *min_lod = nir_f2f32(b, tex->src[min_idx].src.ssa);
   nir_tex_instr_remove_src(tex, min_idx);

   if (tex->op == nir_texop_txl) {
      int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *lod = tex->src[lod_idx].src.ssa;
      nir_src_rewrite(&tex->src[lod_idx].src, nir_fmax(b, lod, nir_f2fN(b, min_lod, lod->bit_size)));
      return true;
   }
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txd)
      return true;

   /* No derivatives here (nir_lower_tex would turn this into a lod 0 sample): lambda is 0. */
   if (tex->op != nir_texop_txd && !nir_shader_supports_implicit_lod(b->shader)) {
      int bias_src = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      if (bias_src >= 0)
         nir_tex_instr_remove_src(tex, bias_src);
      tex->op = nir_texop_txl;
      nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_fmax(b, min_lod, nir_imm_float(b, 0.0)));
      return true;
   }

   int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   nir_def *bias = bias_idx >= 0 ? nir_f2f32(b, tex->src[bias_idx].src.ssa) : nir_imm_float(b, 0.0);
   int ddx_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
   int ddy_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
   if (tex->op == nir_texop_txd && (ddx_idx < 0 || ddy_idx < 0 ||
                                    (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
                                     tex->src[ddx_idx].src.ssa->num_components != 2)))
      return true;

   nir_def *zero = nir_imm_float(b, 0.0);
   nir_push_if(b, nir_vote_any(b, 1, nir_flt(b, zero, min_lod)));
   nir_def *extra;
   {
      nir_def *lambda = tex->op == nir_texop_txd
                           ? xclipse_grad_lambda(b, tex, tex->src[ddx_idx].src.ssa, tex->src[ddy_idx].src.ssa)
                           : xclipse_query_lambda(b, tex);
      extra = lambda ? nir_fmax(b, nir_fsub(b, min_lod, nir_fadd(b, lambda, bias)), zero) : zero;
   }
   nir_pop_if(b, NULL);
   extra = nir_if_phi(b, extra, zero);

   if (tex->op == nir_texop_txd) {
      nir_def *scale = nir_fexp2(b, extra);
      for (int idx = 0; idx < 2; idx++) {
         int i = nir_tex_instr_src_index(tex, idx ? nir_tex_src_ddy : nir_tex_src_ddx);
         nir_def *d = tex->src[i].src.ssa;
         nir_src_rewrite(&tex->src[i].src, nir_fmul(b, d, nir_f2fN(b, scale, d->bit_size)));
      }
   } else if (bias_idx >= 0) {
      nir_def *old = tex->src[bias_idx].src.ssa;
      nir_src_rewrite(&tex->src[bias_idx].src, nir_f2fN(b, nir_fadd(b, bias, extra), old->bit_size));
   } else {
      tex->op = nir_texop_txb;
      nir_tex_instr_add_src(tex, nir_tex_src_bias, extra);
   }
   return true;
}

/* A level that goes into BASE_LEVEL of a descriptor has to be the same for the whole wave, but the
 * level of a sample is not: ACO would take the one of the first invocation for all of them. Run the
 * code between these two once for each level in the wave. Values from there may be used after it. */
static nir_def *
xclipse_begin_level_loop(nir_builder *b, nir_def *level)
{
   nir_push_loop(b);
   nir_def *first = nir_read_first_invocation(b, level);
   nir_push_if(b, nir_ieq(b, first, level));
   return first;
}

static void
xclipse_end_level_loop(nir_builder *b)
{
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, NULL);
   nir_pop_loop(b, NULL);
}

/* The GFX11 ISA has no image_gather4 with an offset other than the level-zero forms (_lz_o and
 * _c_lz_o), so VK_AMD_texture_gather_bias_lod gathers with an offset (explicit lod, bias, or the
 * implicit lod the capability gives every gather) cannot be encoded; nor can a compare gather with
 * an offset at an implicit lod. Pick the mip level here instead (nearest, as for a gather) and move
 * BASE_LEVEL of the T# to it, then gather at level zero: the hardware still applies the offset in
 * texels of that level, with the wrap modes, the compare and sparse residency unchanged.
 */
static bool
lower_gfx11_gather_offset_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_tg4 || nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0)
      return false;

   int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (tex_idx < 0 || tex->src[tex_idx].src.ssa->num_components < 8)
      return false;
   if (lod_idx >= 0 && nir_src_is_const(tex->src[lod_idx].src) && nir_src_as_float(tex->src[lod_idx].src) == 0.0)
      return false;
   if (lod_idx < 0 && bias_idx < 0 && !tex->is_gather_implicit_lod)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   nir_def *lambda;
   if (lod_idx >= 0) {
      lambda = nir_f2f32(b, tex->src[lod_idx].src.ssa);
   } else {
      nir_def *bias = bias_idx >= 0 ? nir_f2f32(b, tex->src[bias_idx].src.ssa) : nir_imm_float(b, 0.0);
      nir_def *base_lambda = nir_shader_supports_implicit_lod(b->shader) ? xclipse_query_lambda(b, tex) : NULL;
      lambda = base_lambda ? nir_fadd(b, base_lambda, bias) : bias;
   }

   nir_def *desc = tex->src[tex_idx].src.ssa;
   nir_def *w3 = nir_channel(b, desc, 3);
   nir_def *base = nir_ubfe_imm(b, w3, 12, 4);
   nir_def *last = nir_ubfe_imm(b, w3, 16, 4);
   /* Nearest mip: ceil(lambda + 0.5) - 1, clamped to the view's levels (fmax keeps -inf out). */
   lambda = nir_fmin(b, nir_fmax(b, lambda, nir_imm_float(b, -1.0)), nir_imm_float(b, 16.0));
   nir_def *level = nir_iadd_imm(b, nir_f2i32(b, nir_fceil(b, nir_fadd_imm(b, lambda, 0.5))), -1);
   level = nir_imin(b, nir_imax(b, level, nir_imm_int(b, 0)), nir_isub(b, last, base));

   level = xclipse_begin_level_loop(b, level);
   w3 = nir_bitfield_insert(b, w3, nir_iadd(b, base, level), nir_imm_int(b, 12), nir_imm_int(b, 4));
   nir_src_rewrite(&tex->src[tex_idx].src, nir_vector_insert_imm(b, desc, w3, 3));
   nir_instr_move(b->cursor, &tex->instr);
   b->cursor = nir_after_instr(&tex->instr);
   xclipse_end_level_loop(b);

   if (lod_idx >= 0)
      nir_tex_instr_remove_src(tex, lod_idx);
   bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (bias_idx >= 0)
      nir_tex_instr_remove_src(tex, bias_idx);
   tex->is_gather_implicit_lod = false;
   return true;
}

/* Texel values of the MIN/MAX emulation are 32-bit in the base type of the sample. */
static nir_def *
xclipse_mm_to32(nir_builder *b, nir_alu_type bt, nir_def *v)
{
   return bt == nir_type_float ? nir_f2f32(b, v) : bt == nir_type_int ? nir_i2i32(b, v) : nir_u2u32(b, v);
}

static nir_def *
xclipse_mm_reduce(nir_builder *b, nir_alu_type bt, bool max, nir_def *x, nir_def *y)
{
   if (bt == nir_type_float)
      return max ? nir_fmax(b, x, y) : nir_fmin(b, x, y);
   if (bt == nir_type_int)
      return max ? nir_imax(b, x, y) : nir_imin(b, x, y);
   return max ? nir_umax(b, x, y) : nir_umin(b, x, y);
}

/* The value an excluded (zero weight) texel takes: it never wins the reduction. */
static nir_def *
xclipse_mm_neutral(nir_builder *b, nir_alu_type bt, nir_def *is_max)
{
   if (bt == nir_type_float)
      return nir_bcsel(b, is_max, nir_imm_float(b, -INFINITY), nir_imm_float(b, INFINITY));
   if (bt == nir_type_int)
      return nir_bcsel(b, is_max, nir_imm_int(b, INT32_MIN), nir_imm_int(b, INT32_MAX));
   return nir_bcsel(b, is_max, nir_imm_int(b, 0), nir_imm_int(b, UINT32_MAX));
}

/* How the second level of a mip-linear sample blends into the result of the first. */
struct xclipse_mm_acc {
   nir_def *acc;   /* first level, vec4 */
   nir_def *blend; /* whether this is the second level */
   nir_def *delta; /* weight of the second level */
};

static nir_def *
xclipse_mm_accumulate(nir_builder *b, nir_alu_type bt, const struct xclipse_mm_acc *a, unsigned c, nir_def *v)
{
   nir_def *acc = nir_channel(b, a->acc, c);
   nir_def *f;
   if (bt == nir_type_float) {
      f = nir_ffma(b, nir_fsub(b, v, acc), a->delta, acc);
   } else {
      /* Integer levels blend in float; an unblended level stays exact. */
      nir_def *f0 = bt == nir_type_int ? nir_i2f32(b, acc) : nir_u2f32(b, acc);
      nir_def *f1 = bt == nir_type_int ? nir_i2f32(b, v) : nir_u2f32(b, v);
      f = nir_fround_even(b, nir_ffma(b, nir_fsub(b, f1, f0), a->delta, f0));
      f = bt == nir_type_int ? nir_f2i32(b, f) : nir_f2u32(b, f);
   }
   return nir_bcsel(b, a->blend, f, v);
}

/* What the emulation does with the texels of a footprint. */
struct xclipse_mm_mode {
   nir_def *average; /* weighted average instead of a reduction, NULL if never */
   nir_def *is_max;  /* MAX instead of MIN, NULL if the average is the only mode */
};

static nir_def *
xclipse_mm_lerp(nir_builder *b, nir_def *x, nir_def *y, nir_def *t)
{
   return nir_ffma(b, nir_fsub(b, y, x), t, x);
}

/* One level of an emulated filter: gather the 2x2 bilinear footprint of each used
 * component at view level `level`, the same for the whole wave (BASE_LEVEL of the T# moved there, as
 * for the gather offset lowering), and average them or reduce those with a non-zero weight. Gather order is (i0,j1) (i1,j1)
 * (i1,j0) (i0,j0). Returns a vec4 f32 (unused components are zero).
 */
static nir_def *
xclipse_minmax_level(nir_builder *b, nir_tex_instr *tex, nir_def *desc, nir_def *samp, nir_def *level,
                     const struct xclipse_mm_mode *mode, nir_component_mask_t used,
                     const struct xclipse_mm_acc *acc)
{
   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int off_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   nir_def *coord = tex->src[coord_idx].src.ssa;

   nir_def *w3 = nir_channel(b, desc, 3);
   nir_def *base = nir_ubfe_imm(b, w3, 12, 4);
   nir_def *abs_level = nir_iadd(b, base, level);
   desc = nir_vector_insert_imm(b, desc, nir_bitfield_insert(b, w3, abs_level, nir_imm_int(b, 12), nir_imm_int(b, 4)), 3);

   /* Bilinear fractions at this level, quantized to the 8 subtexel bits of the filter: a texel
    * whose weight rounds to zero is not part of the reduction.
    */
   nir_def *wdim = nir_iadd_imm(b, nir_ior(b, nir_ubfe_imm(b, nir_channel(b, desc, 1), 30, 2),
                                           nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, desc, 2), 0x3fff), 2)), 1);
   nir_def *hdim = nir_iadd_imm(b, nir_ubfe_imm(b, nir_channel(b, desc, 2), 14, 14), 1);
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)
      hdim = wdim;
   nir_def *size = nir_u2f32(b, nir_vec2(b, nir_umax(b, nir_ushr(b, wdim, abs_level), nir_imm_int(b, 1)),
                                        nir_umax(b, nir_ushr(b, hdim, abs_level), nir_imm_int(b, 1))));
   nir_def *uv = nir_f2f32(b, nir_trim_vector(b, coord, 2));
   /* Lowered cube coordinates are face coordinates in [1, 2]. */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)
      uv = nir_fadd_imm(b, uv, -1.0);
   nir_def *unnorm = nir_test_mask(b, nir_channel(b, samp, 0), 1u << 15);
   nir_def *t = nir_bcsel(b, unnorm, uv, nir_fmul(b, uv, size));
   t = nir_fadd_imm(b, t, -0.5);
   if (off_idx >= 0)
      t = nir_fadd(b, t, nir_i2f32(b, nir_trim_vector(b, tex->src[off_idx].src.ssa, 2)));
   nir_def *q = nir_fround_even(b, nir_fmul_imm(b, nir_ffract(b, t), 256.0));
   nir_def *i1_zero = nir_feq_imm(b, nir_channel(b, q, 0), 0.0);
   nir_def *i0_zero = nir_feq_imm(b, nir_channel(b, q, 0), 256.0);
   nir_def *j1_zero = nir_feq_imm(b, nir_channel(b, q, 1), 0.0);
   nir_def *j0_zero = nir_feq_imm(b, nir_channel(b, q, 1), 256.0);
   nir_def *excl[4] = {
      nir_ior(b, i0_zero, j1_zero),
      nir_ior(b, i1_zero, j1_zero),
      nir_ior(b, i1_zero, j0_zero),
      nir_ior(b, i0_zero, j0_zero),
   };
   const nir_alu_type bt = nir_alu_type_get_base_type(tex->dest_type);
   nir_def *neutral = mode->is_max ? xclipse_mm_neutral(b, bt, mode->is_max) : NULL;
   nir_def *weight = mode->average ? nir_fmul_imm(b, q, 1.0 / 256.0) : NULL;

   nir_def *out[4];
   for (unsigned c = 0; c < 4; c++) {
      out[c] = nir_imm_int(b, 0);
      if (!(used & BITFIELD_BIT(c)))
         continue;

      nir_tex_instr *g = nir_tex_instr_create(b->shader, off_idx >= 0 ? 4 : 3);
      g->op = nir_texop_tg4;
      g->sampler_dim = tex->sampler_dim;
      g->is_array = tex->is_array;
      g->is_shadow = false;
      g->dest_type = tex->dest_type;
      g->component = c;
      g->texture_index = tex->texture_index;
      g->sampler_index = tex->sampler_index;
      g->texture_non_uniform = tex->texture_non_uniform;
      g->sampler_non_uniform = tex->sampler_non_uniform;
      g->coord_components = tex->coord_components;
      g->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      g->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, desc);
      g->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp);
      if (off_idx >= 0)
         g->src[3] = nir_tex_src_for_ssa(nir_tex_src_offset, tex->src[off_idx].src.ssa);
      nir_def_init(&g->instr, &g->def, 4, tex->def.bit_size);
      nir_builder_instr_insert(b, &g->instr);

      nir_def *v[4], *avg = NULL, *red = NULL;
      for (unsigned k = 0; k < 4; k++)
         v[k] = xclipse_mm_to32(b, bt, nir_channel(b, &g->def, k));
      if (mode->average && bt == nir_type_float) {
         nir_def *fx = nir_channel(b, weight, 0);
         avg = xclipse_mm_lerp(b, xclipse_mm_lerp(b, v[3], v[2], fx), xclipse_mm_lerp(b, v[0], v[1], fx),
                               nir_channel(b, weight, 1));
      }
      if (mode->is_max) {
         for (unsigned k = 0; k < 4; k++)
            v[k] = nir_bcsel(b, excl[k], neutral, v[k]);
         nir_def *mn = xclipse_mm_reduce(b, bt, false, xclipse_mm_reduce(b, bt, false, v[0], v[1]),
                                         xclipse_mm_reduce(b, bt, false, v[2], v[3]));
         nir_def *mx = xclipse_mm_reduce(b, bt, true, xclipse_mm_reduce(b, bt, true, v[0], v[1]),
                                         xclipse_mm_reduce(b, bt, true, v[2], v[3]));
         red = nir_bcsel(b, mode->is_max, mx, mn);
      }
      nir_def *r = avg && red ? nir_bcsel(b, mode->average, avg, red) : avg ? avg : red;
      /* Right away: the results of the two levels never sit in registers together. */
      out[c] = xclipse_mm_accumulate(b, bt, acc, c, r);
   }
   return nir_vec(b, out, 4);
}

/* The same for 1D and 3D images, which have no gather: point-sample each corner of the linear
 * footprint at its texel centre (the sampler `psamp` is patched to point filtering with a free
 * lod range, so the address modes still apply), at explicit view level `level`.
 */
static nir_def *
xclipse_minmax_level_point(nir_builder *b, nir_tex_instr *tex, nir_def *desc, nir_def *psamp, nir_def *level,
                           const struct xclipse_mm_mode *mode, nir_component_mask_t used,
                           const struct xclipse_mm_acc *acc)
{
   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int off_idx = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   nir_def *coord = nir_f2f32(b, tex->src[coord_idx].src.ssa);
   const unsigned n = tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 1;

   nir_def *abs_level = nir_iadd(b, nir_ubfe_imm(b, nir_channel(b, desc, 3), 12, 4), level);
   nir_def *dims[3];
   dims[0] = nir_iadd_imm(b, nir_ior(b, nir_ubfe_imm(b, nir_channel(b, desc, 1), 30, 2),
                                     nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, desc, 2), 0x3fff), 2)), 1);
   dims[1] = nir_iadd_imm(b, nir_ubfe_imm(b, nir_channel(b, desc, 2), 14, 14), 1);
   dims[2] = nir_iadd_imm(b, nir_iand_imm(b, nir_channel(b, desc, 4), 0x1fff), 1);
   for (unsigned a = 0; a < n; a++)
      dims[a] = nir_umax(b, nir_ushr(b, dims[a], abs_level), nir_imm_int(b, 1));
   nir_def *size = nir_u2f32(b, nir_vec(b, dims, n));

   nir_def *unnorm = nir_test_mask(b, nir_channel(b, psamp, 0), 1u << 15);
   nir_def *xyz = nir_trim_vector(b, coord, n);
   nir_def *t = nir_fadd_imm(b, nir_bcsel(b, unnorm, xyz, nir_fmul(b, xyz, size)), -0.5);
   if (off_idx >= 0)
      t = nir_fadd(b, t, nir_i2f32(b, nir_trim_vector(b, tex->src[off_idx].src.ssa, n)));
   nir_def *fl = nir_ffloor(b, t);
   nir_def *q = nir_fround_even(b, nir_fmul_imm(b, nir_fsub(b, t, fl), 256.0));
   nir_def *lod = nir_u2f32(b, level);
   const nir_alu_type bt = nir_alu_type_get_base_type(tex->dest_type);
   const bool average = mode->average && bt == nir_type_float;
   nir_def *neutral = mode->is_max ? xclipse_mm_neutral(b, bt, mode->is_max) : NULL;

   nir_def *acc_min[4], *acc_max[4], *acc_avg[4];
   for (unsigned k = 0; k < (1u << n); k++) {
      nir_def *excl = nir_imm_false(b);
      nir_def *weight = NULL;
      nir_def *tc[4];
      for (unsigned a = 0; a < n; a++) {
         const bool hi = (k >> a) & 1;
         nir_def *qa = nir_channel(b, q, a);
         excl = nir_ior(b, excl, nir_feq_imm(b, qa, hi ? 0.0 : 256.0));
         if (average) {
            nir_def *w = nir_fmul_imm(b, qa, 1.0 / 256.0);
            w = hi ? w : nir_fsub_imm(b, 1.0, w);
            weight = weight ? nir_fmul(b, weight, w) : w;
         }
         nir_def *c = nir_fadd_imm(b, nir_channel(b, fl, a), hi ? 1.5 : 0.5);
         tc[a] = nir_bcsel(b, unnorm, c, nir_fdiv(b, c, nir_channel(b, size, a)));
      }
      for (unsigned a = n; a < coord->num_components; a++)
         tc[a] = nir_channel(b, coord, a);
      nir_def *pc = nir_vec(b, tc, coord->num_components);

      nir_tex_instr *s = nir_tex_instr_create(b->shader, 4);
      s->op = nir_texop_txl;
      s->sampler_dim = tex->sampler_dim;
      s->is_array = tex->is_array;
      s->is_shadow = false;
      s->dest_type = tex->dest_type;
      s->texture_index = tex->texture_index;
      s->sampler_index = tex->sampler_index;
      s->texture_non_uniform = tex->texture_non_uniform;
      s->sampler_non_uniform = tex->sampler_non_uniform;
      s->coord_components = coord->num_components;
      s->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, pc);
      s->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, desc);
      s->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, psamp);
      s->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      nir_def_init(&s->instr, &s->def, tex->def.num_components, tex->def.bit_size);
      nir_builder_instr_insert(b, &s->instr);

      for (unsigned c = 0; c < 4; c++) {
         if (!(used & BITFIELD_BIT(c)))
            continue;
         nir_def *v = xclipse_mm_to32(b, bt, nir_channel(b, &s->def, c));
         if (average)
            acc_avg[c] = k ? nir_ffma(b, v, weight, acc_avg[c]) : nir_fmul(b, v, weight);
         if (!mode->is_max)
            continue;
         v = nir_bcsel(b, excl, neutral, v);
         acc_min[c] = k ? xclipse_mm_reduce(b, bt, false, acc_min[c], v) : v;
         acc_max[c] = k ? xclipse_mm_reduce(b, bt, true, acc_max[c], v) : v;
      }
   }

   nir_def *out[4];
   for (unsigned c = 0; c < 4; c++) {
      out[c] = nir_imm_int(b, 0);
      if (!(used & BITFIELD_BIT(c)))
         continue;
      nir_def *red = mode->is_max ? nir_bcsel(b, mode->is_max, acc_max[c], acc_min[c]) : NULL;
      nir_def *r = average && red ? nir_bcsel(b, mode->average, acc_avg[c], red) : average ? acc_avg[c] : red;
      out[c] = xclipse_mm_accumulate(b, bt, acc, c, r);
   }
   return nir_vec(b, out, 4);
}

/* Xclipse 920: the texture unit ignores the sampler FILTER_MODE (VK_EXT_sampler_filter_minmax)
 * on 8-bit, fp16 and packed colour formats and returns the weighted average. Redo bilinear
 * MIN/MAX samples from gathers. The sampler is read at run time behind a wave-uniform branch, so
 * a weighted-average sampler costs one scalar test. Point filters need no reduction and keep the
 * hardware result; compares and sparse samples are left alone.
 *
 * Every Xclipse also filters 16-bit UNORM/SNORM channels as nearest. The same code averages the
 * footprint of those if the sampler asks for linear.
 */
static bool
xclipse_can_lower_filter(const nir_tex_instr *tex)
{
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txl && tex->op != nir_texop_txd)
      return false;
   if (tex->is_shadow || tex->is_sparse)
      return false;
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_1D && tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_3D && tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
      return false;
   int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   int samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (tex_idx < 0 || samp_idx < 0 || coord_idx < 0 || tex->src[tex_idx].src.ssa->num_components < 8 ||
       tex->src[samp_idx].src.ssa->num_components < 4)
      return false;
   int ddx_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
   int ddy_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
   if (tex->op == nir_texop_txd &&
       (ddx_idx < 0 || ddy_idx < 0 ||
        (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && tex->src[ddx_idx].src.ssa->num_components != 2)))
      return false;

   return true;
}

/* Whether the sampler may have one of these bits. Only the bits of an immutable sampler are known. */
static bool
xclipse_sampler_may_have(const nir_tex_instr *tex, unsigned word, uint32_t bits)
{
   const int samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   nir_scalar s = nir_scalar_resolved(tex->src[samp_idx].src.ssa, word);
   return !nir_scalar_is_const(s) || (nir_scalar_as_uint(s) & bits);
}

#define XCLIPSE_SAMPLER_REDUCE (0x3u << 29)              /* word 0: FILTER_MODE */
#define XCLIPSE_SAMPLER_LINEAR ((1u << 20) | (1u << 22)) /* word 2: linear XY_MAG_FILTER, XY_MIN_FILTER */

static bool
xclipse_can_lower_minmax(const nir_tex_instr *tex)
{
   return xclipse_can_lower_filter(tex) && xclipse_sampler_may_have(tex, 0, XCLIPSE_SAMPLER_REDUCE);
}

/* 3D textures have a pass of their own (radv_nir_lower_xclipse_filter.c). */
static bool
xclipse_can_lower_filter16(const nir_tex_instr *tex)
{
   return xclipse_can_lower_filter(tex) && tex->sampler_dim != GLSL_SAMPLER_DIM_3D &&
          nir_alu_type_get_base_type(tex->dest_type) == nir_type_float &&
          xclipse_sampler_may_have(tex, 2, XCLIPSE_SAMPLER_LINEAR);
}

/* Bit 0 of the result: the T# has 16-bit UNORM/SNORM channels. The other bits are garbage. */
static nir_def *
xclipse_is_format16(nir_builder *b, enum amd_gfx_level desc_gfx_level, nir_def *desc)
{
   static const enum pipe_format formats[] = {
      PIPE_FORMAT_R16_UNORM,    PIPE_FORMAT_R16_SNORM,          PIPE_FORMAT_R16G16_UNORM,
      PIPE_FORMAT_R16G16_SNORM, PIPE_FORMAT_R16G16B16A16_UNORM, PIPE_FORMAT_R16G16B16A16_SNORM,
   };
   const struct gfx10_format *table = ac_get_gfx10_format_table(desc_gfx_level);
   nir_def *w1 = nir_channel(b, desc, 1);

   uint64_t mask[2] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(formats); i++) {
      const unsigned img_format = table[formats[i]].img_format;
      assert(img_format < 128);
      mask[img_format / 64] |= 1ull << (img_format % 64);
   }

   /* The shift takes the low 6 bits of the format. Bit 6 picks the mask, bits 7 and 8 rule out the
    * rest, ASTC 5x5 for one. */
   nir_def *fmt = nir_ushr_imm(b, w1, 20);
   nir_def *lut = nir_imm_int64(b, mask[0]);
   if (mask[1])
      lut = nir_bcsel(b, nir_test_mask(b, w1, 1u << 26), nir_imm_int64(b, mask[1]), lut);
   nir_def *hit = nir_u2u32(b, nir_ushr(b, lut, fmt));
   nir_def *miss = nir_ior(b, nir_ushr_imm(b, w1, 27), nir_ushr_imm(b, w1, 28));
   if (!mask[1])
      miss = nir_ior(b, miss, nir_ushr_imm(b, w1, 26));
   return nir_iand(b, hit, nir_inot(b, miss));
}

/* Apply the reduction mode of the sampler, or the linear filter that a 16-bit format does not get from
 * the hardware, to a texture instruction. This goes before the instruction,
 * so that the emulation does not have to keep the hardware result in registers. The instruction itself
 * only runs if some invocation keeps the hardware result. */
static nir_def *
xclipse_emit_filter(nir_builder *b, nir_tex_instr *tex, nir_component_mask_t used, bool minmax, bool filter16,
                    enum amd_gfx_level desc_gfx_level)
{
   const int ddx_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
   const int ddy_idx = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
   const nir_alu_type bt = nir_alu_type_get_base_type(tex->dest_type);
   nir_def *desc = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_texture_handle)].src.ssa;
   nir_def *samp = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle)].src.ssa;

   b->cursor = nir_before_instr(&tex->instr);
   nir_def *s0 = nir_channel(b, samp, 0);
   nir_def *filter_mode = nir_ubfe_imm(b, s0, 29, 2);
   nir_def *reduce = minmax ? nir_ine_imm(b, filter_mode, 0) : NULL;
   struct xclipse_mm_mode mode = {0};
   if (filter16) {
      mode.average = nir_iand(b, nir_ieq_imm(b, filter_mode, 0),
                              nir_test_mask(b, xclipse_is_format16(b, desc_gfx_level, desc), 1));
      reduce = reduce ? nir_ior(b, reduce, mode.average) : mode.average;
   }
   nir_def *undef = nir_undef(b, 4, 32);
   nir_def *no = nir_imm_false(b);
   nir_push_if(b, nir_vote_any(b, 1, reduce));
   nir_def *res, *need;
   {
      nir_def *s1 = nir_channel(b, samp, 1);
      nir_def *s2 = nir_channel(b, samp, 2);
      nir_def *zero = nir_imm_float(b, 0.0);

      /* lambda' = lambda_base + shader bias (+ sampler bias, which the lod query includes). */
      nir_def *lambda;
      int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      int bias_idx = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      nir_def *sbias = nir_fmul_imm(b, nir_i2f32(b, nir_ibfe_imm(b, s2, 0, 14)), 1.0 / 256.0);
      if (tex->op == nir_texop_txl) {
         lambda = nir_fadd(b, nir_f2f32(b, tex->src[lod_idx].src.ssa), sbias);
      } else {
         nir_def *bias = bias_idx >= 0 ? nir_f2f32(b, tex->src[bias_idx].src.ssa) : zero;
         nir_def *base_lambda = NULL;
         if (tex->op == nir_texop_txd)
            base_lambda = xclipse_grad_lambda(b, tex, tex->src[ddx_idx].src.ssa, tex->src[ddy_idx].src.ssa);
         else if (nir_shader_supports_implicit_lod(b->shader))
            base_lambda = xclipse_query_lambda(b, tex);
         if (tex->op == nir_texop_txd || !base_lambda)
            bias = nir_fadd(b, bias, sbias);
         lambda = base_lambda ? nir_fadd(b, base_lambda, bias) : bias;
      }
      int min_idx = nir_tex_instr_src_index(tex, nir_tex_src_min_lod);
      if (min_idx >= 0)
         lambda = nir_fmax(b, lambda, nir_f2f32(b, tex->src[min_idx].src.ssa));
      nir_def *smin = nir_fmul_imm(b, nir_u2f32(b, nir_ubfe_imm(b, s1, 0, 12)), 1.0 / 256.0);
      nir_def *smax = nir_fmul_imm(b, nir_u2f32(b, nir_ubfe_imm(b, s1, 12, 12)), 1.0 / 256.0);
      lambda = nir_fmin(b, nir_fmax(b, lambda, smin), smax);

      /* Magnification at lambda <= 0; only a bilinear filter (1 or aniso 3) reduces texels. */
      nir_def *mag = nir_fge(b, zero, lambda);
      nir_def *xy = nir_bcsel(b, mag, nir_ubfe_imm(b, s2, 20, 2), nir_ubfe_imm(b, s2, 22, 2));
      need = nir_iand(b, reduce, nir_test_mask(b, xy, 1));
      if (minmax)
         mode.is_max = nir_ieq_imm(b, filter_mode, 2);

      nir_def *w3 = nir_channel(b, desc, 3);
      nir_def *nlev = nir_isub(b, nir_ubfe_imm(b, w3, 16, 4), nir_ubfe_imm(b, w3, 12, 4));
      nir_def *d = nir_fmin(b, nir_fmax(b, lambda, zero), nir_u2f32(b, nlev));
      d = nir_bcsel(b, mag, zero, d);
      nir_def *mip_linear = nir_ieq_imm(b, nir_ubfe_imm(b, s2, 26, 2), 2);
      nir_def *hi = nir_ffloor(b, d);
      nir_def *delta = nir_bcsel(b, mip_linear, nir_fsub(b, d, hi), zero);
      nir_def *near = nir_iadd_imm(b, nir_f2i32(b, nir_fceil(b, nir_fadd_imm(b, d, 0.5))), -1);
      near = nir_imin(b, nir_imax(b, near, nir_imm_int(b, 0)), nlev);
      nir_def *lvl0 = nir_bcsel(b, mip_linear, nir_f2i32(b, hi), near);

      /* Gathers take the linear-filter coordinate truncation, see get_sampler_desc. Point samples
       * (1D, 3D) get point filters, no anisotropy, no reduction, no bias and lod range [0, 15].
       */
      const bool gather = tex->sampler_dim == GLSL_SAMPLER_DIM_2D || tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
      nir_def *gsamp;
      if (gather) {
         gsamp = nir_vector_insert_imm(b, samp, nir_iand_imm(b, s0, C_008F30_TRUNC_COORD), 0);
      } else {
         nir_def *p[4] = {
            nir_iand_imm(b, s0, ~((0x7u << 9) | (0x3u << 29))),
            nir_ior_imm(b, nir_iand_imm(b, s1, ~0xffffffu), 0xf00u << 12),
            nir_ior_imm(b, nir_iand_imm(b, s2, ~0xfffffffu), 1u << 26),
            nir_channel(b, samp, 3),
         };
         gsamp = nir_vec(b, p, 4);
      }
      nir_def *second = nir_iand(b, need, nir_flt(b, zero, delta));

      /* The level of a gather goes into the T#, so each round of this loop handles the invocations that
       * want the level of the first one. The second level of a mip-linear filter is another round. */
      nir_def *level_reg = nir_decl_reg(b, 1, 32, 0);
      nir_def *blend_reg = nir_decl_reg(b, 1, 1, 0);
      nir_def *acc_reg = nir_decl_reg(b, 4, 32, 0);
      nir_store_reg(b, lvl0, level_reg);
      nir_store_reg(b, no, blend_reg);
      nir_store_reg(b, undef, acc_reg);
      nir_push_loop(b);
      {
         nir_def *level = nir_load_reg(b, level_reg);
         if (gather) {
            nir_def *first = nir_read_first_invocation(b, level);
            nir_push_if(b, nir_ieq(b, first, level));
            level = first;
         }

         const struct xclipse_mm_acc acc = {
            .acc = nir_load_reg(b, acc_reg),
            .blend = nir_load_reg(b, blend_reg),
            .delta = delta,
         };
         nir_def *v = gather ? xclipse_minmax_level(b, tex, desc, gsamp, level, &mode, used, &acc)
                             : xclipse_minmax_level_point(b, tex, desc, gsamp, level, &mode, used, &acc);
         nir_store_reg(b, v, acc_reg);

         nir_break_if(b, nir_ior(b, acc.blend, nir_inot(b, second)));
         nir_store_reg(b, nir_imin(b, nir_iadd_imm(b, level, 1), nlev), level_reg);
         nir_store_reg(b, nir_imm_true(b), blend_reg);

         if (gather)
            nir_pop_if(b, NULL);
      }
      nir_pop_loop(b, NULL);

      res = nir_load_reg(b, acc_reg);
   }
   nir_pop_if(b, NULL);
   res = nir_if_phi(b, res, undef);
   need = nir_if_phi(b, need, no);

   nir_def *hw_undef = nir_undef(b, tex->def.num_components, tex->def.bit_size);
   nir_push_if(b, nir_vote_any(b, 1, nir_inot(b, need)));
   nir_instr_move(b->cursor, &tex->instr);
   b->cursor = nir_after_instr(&tex->instr);
   nir_pop_if(b, NULL);
   nir_def *hw = nir_if_phi(b, &tex->def, hw_undef);

   nir_def *comp[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < tex->def.num_components; c++) {
      comp[c] = nir_channel(b, hw, c);
      if (c < 4 && (used & BITFIELD_BIT(c)))
         comp[c] = nir_bcsel(b, need, nir_convert_to_bit_size(b, nir_channel(b, res, c), bt, tex->def.bit_size),
                             comp[c]);
   }
   res = nir_vec(b, comp, tex->def.num_components);
   return res;
}

/* Whether the view minLod has to be applied to this instruction. */
static bool
xclipse_can_lower_view_min_lod(const nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txl:
      break;
   case nir_texop_txf:
      if (tex->is_sparse)
         return false;
      break;
   default:
      return false;
   }
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF || tex->sampler_dim == GLSL_SAMPLER_DIM_MS ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS || tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      return false;

   const int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   return tex_idx >= 0 && tex->src[tex_idx].src.ssa->num_components >= 8;
}

struct xclipse_emul_tex {
   nir_tex_instr *tex;
   nir_def *uses;
   nir_def *res;
   bool minmax;
   bool filter16;
   bool min_lod;
};

#define XCLIPSE_EMUL_MAX_TEX 16

enum {
   XCLIPSE_EMUL_EARLY,
   XCLIPSE_EMUL_TEX,
   XCLIPSE_EMUL_LATE,
};

static bool
xclipse_emul_src_is_early(nir_src *src, void *data)
{
   nir_instr *parent = nir_def_instr(src->ssa);
   return parent->block != data || parent->pass_flags == XCLIPSE_EMUL_EARLY;
}

static bool
xclipse_emul_can_hoist(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_deref:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_tex:
      return true;
   case nir_instr_type_intrinsic:
      return nir_intrinsic_can_reorder(nir_instr_as_intrinsic(instr));
   default:
      return false;
   }
}

/* Texture instructions stay above these. */
static bool
xclipse_emul_ends_group(nir_instr *instr)
{
   if (instr->type == nir_instr_type_jump || instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
      return true;
   default:
      return false;
   }
}

static nir_def *
xclipse_emul_or_channel(nir_builder *b, nir_def *acc, nir_def *vec, unsigned c)
{
   nir_def *v = nir_channel(b, vec, c);
   return acc ? nir_ior(b, acc, v) : v;
}

struct xclipse_reload {
   nir_def *old_def[16];
   nir_def *new_def[16];
   unsigned num;
};

/* Load a descriptor again at the cursor, so that the first copy does not have to stay in registers up
 * to code that rarely runs. The new load is not marked as reorderable: CSE would undo this. Returns the
 * same value if it does not come from a descriptor load. */
static nir_def *
xclipse_reload_desc(nir_builder *b, struct xclipse_reload *map, nir_def *def)
{
   for (unsigned i = 0; i < map->num; i++) {
      if (map->old_def[i] == def)
         return map->new_def[i];
   }

   nir_instr *instr = nir_def_instr(def);
   nir_def *res = def;

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
      if (load->intrinsic == nir_intrinsic_load_global && (nir_intrinsic_access(load) & ACCESS_SMEM_AMD)) {
         load = nir_instr_as_intrinsic(nir_instr_clone(b->shader, instr));
         nir_intrinsic_set_access(load, nir_intrinsic_access(load) & ~ACCESS_CAN_REORDER);
         nir_builder_instr_insert(b, &load->instr);
         res = &load->def;
      }
   } else if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      const unsigned num_srcs = nir_op_infos[alu->op].num_inputs;
      nir_def *srcs[NIR_ALU_MAX_INPUTS];
      bool changed = false;

      for (unsigned i = 0; i < num_srcs; i++) {
         srcs[i] = xclipse_reload_desc(b, map, alu->src[i].src.ssa);
         changed |= srcs[i] != alu->src[i].src.ssa;
      }

      if (changed) {
         nir_alu_instr *clone = nir_instr_as_alu(nir_instr_clone(b->shader, instr));
         nir_builder_instr_insert(b, &clone->instr);
         for (unsigned i = 0; i < num_srcs; i++)
            nir_src_rewrite(&clone->src[i].src, srcs[i]);
         res = &clone->def;
      }
   }

   if (map->num < ARRAY_SIZE(map->old_def)) {
      map->old_def[map->num] = def;
      map->new_def[map->num++] = res;
   }
   return res;
}

/* Handle the first group of texture instructions of a block. Returns the block with the rest of the
 * instructions, or NULL if there was nothing to do. */
static nir_block *
xclipse_lower_tex_emul_block(nir_builder *b, nir_block *block, const lower_descriptors_state *state)
{
   struct xclipse_emul_tex group[XCLIPSE_EMUL_MAX_TEX];
   unsigned num_tex = 0, num_components = 0;
   nir_instr *last_early = NULL;
   bool closed = false;

   nir_foreach_instr_safe (instr, block) {
      if (instr->type == nir_instr_type_phi) {
         instr->pass_flags = XCLIPSE_EMUL_EARLY;
         continue;
      }

      struct xclipse_emul_tex t = {0};
      if (!closed && instr->type == nir_instr_type_tex) {
         t.tex = nir_instr_as_tex(instr);
         t.minmax = state->xclipse_minmax_emul && xclipse_can_lower_minmax(t.tex);
         t.filter16 = state->xclipse_filter16 && xclipse_can_lower_filter16(t.tex);
         t.min_lod = state->xclipse_minlod_emul && xclipse_can_lower_view_min_lod(t.tex);
         if (nir_def_is_unused(&t.tex->def))
            t.minmax = t.filter16 = t.min_lod = false;
      }
      const bool is_emul = t.minmax || t.filter16 || t.min_lod;

      if (!num_tex && !is_emul) {
         instr->pass_flags = XCLIPSE_EMUL_EARLY;
         continue;
      }

      closed |= xclipse_emul_ends_group(instr);
      if (closed || !xclipse_emul_can_hoist(instr) || !nir_foreach_src(instr, xclipse_emul_src_is_early, block)) {
         instr->pass_flags = XCLIPSE_EMUL_LATE;
         continue;
      }

      /* Do not keep too many results live. */
      if (is_emul && num_tex &&
          (num_tex == XCLIPSE_EMUL_MAX_TEX || num_components + t.tex->def.num_components > 48)) {
         closed = true;
         instr->pass_flags = XCLIPSE_EMUL_LATE;
         continue;
      }

      if (last_early)
         nir_instr_move(nir_after_instr(last_early), instr);
      last_early = instr;

      if (is_emul) {
         instr->pass_flags = XCLIPSE_EMUL_TEX;
         num_components += t.tex->def.num_components;
         group[num_tex++] = t;
      } else {
         instr->pass_flags = XCLIPSE_EMUL_EARLY;
      }
   }

   if (!num_tex)
      return NULL;

   b->cursor = nir_after_instr(last_early);

   /* Park the uses on copies: the results are phis in a later block. */
   for (unsigned i = 0; i < num_tex; i++) {
      group[i].uses = nir_mov(b, &group[i].tex->def);
      nir_def_rewrite_uses_after(&group[i].tex->def, group[i].uses);
   }

   /* One test for all of them. The descriptors rarely need the emulation, and a branch after each
    * instruction would split the clauses and stop the scheduler. */
   nir_def *s0 = NULL, *s2 = NULL, *format16 = NULL, *w5 = NULL, *w6 = NULL;
   for (unsigned i = 0; i < num_tex; i++) {
      const nir_tex_instr *tex = group[i].tex;

      if (group[i].filter16) {
         nir_def *image = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_texture_handle)].src.ssa;
         nir_def *sampler = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle)].src.ssa;
         bool same_image = false, same_sampler = false;
         for (unsigned j = 0; j < i; j++) {
            const nir_tex_instr *prev = group[j].tex;
            if (!group[j].filter16)
               continue;
            same_image |= prev->src[nir_tex_instr_src_index(prev, nir_tex_src_texture_handle)].src.ssa == image;
            same_sampler |= prev->src[nir_tex_instr_src_index(prev, nir_tex_src_sampler_handle)].src.ssa == sampler;
         }
         if (!same_image) {
            nir_def *hit = xclipse_is_format16(b, state->desc_gfx_level, image);
            format16 = format16 ? nir_ior(b, format16, hit) : hit;
         }
         if (!same_sampler)
            s2 = xclipse_emul_or_channel(b, s2, sampler, 2);
      }
      if (group[i].minmax)
         s0 = xclipse_emul_or_channel(b, s0, tex->src[nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle)].src.ssa, 0);
      if (group[i].min_lod) {
         nir_def *image = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_texture_handle)].src.ssa;
         w5 = xclipse_emul_or_channel(b, w5, image, 5);
         w6 = xclipse_emul_or_channel(b, w6, image, 6);
      }
   }

   nir_def *bits = s0 ? nir_iand_imm(b, s0, XCLIPSE_SAMPLER_REDUCE) : NULL;
   if (s2) {
      /* Any 16-bit image and any linear sampler: the emulation looks at each pair. */
      nir_def *linear = nir_ior(b, nir_ushr_imm(b, s2, 20), nir_ushr_imm(b, s2, 22));
      nir_def *filter_bits = nir_iand_imm(b, nir_iand(b, format16, linear), 1);
      bits = bits ? nir_ior(b, bits, filter_bits) : filter_bits;
   }
   if (w5) {
      nir_def *min_lod_bits = nir_ior(b, nir_iand_imm(b, w5, 0x1fu << 27), nir_iand_imm(b, w6, 0x7f));
      bits = bits ? nir_ior(b, bits, min_lod_bits) : min_lod_bits;
   }

   nir_push_if(b, nir_vote_any(b, 1, nir_ine_imm(b, bits, 0)));
   for (unsigned i = 0; i < num_tex; i++) {
      nir_tex_instr *tex = group[i].tex;
      const nir_component_mask_t used = nir_def_components_read(group[i].uses) & 0xf;

      /* Sample again: with the results of the group dead in here, this block, which rarely runs, does
       * not raise the register demand of the shader. The flag, which nothing reads, keeps CSE from
       * merging the two. */
      tex = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      tex->backend_flags = 1;
      nir_builder_instr_insert(b, &tex->instr);

      b->cursor = nir_before_instr(&tex->instr);
      struct xclipse_reload reload = {0};
      for (unsigned s = 0; s < tex->num_srcs; s++) {
         if (tex->src[s].src_type == nir_tex_src_texture_handle || tex->src[s].src_type == nir_tex_src_sampler_handle)
            nir_src_rewrite(&tex->src[s].src, xclipse_reload_desc(b, &reload, tex->src[s].src.ssa));
      }
      b->cursor = nir_after_instr(&tex->instr);
      group[i].res = &tex->def;

      if (group[i].min_lod) {
         nir_def *image = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_texture_handle)].src.ssa;

         group[i].res = nir_mov(b, &tex->def);
         b->cursor = nir_before_instr(&tex->instr);
         xclipse_apply_view_min_lod(b, tex, image);
         xclipse_lower_min_lod_instr(b, &tex->instr, NULL);
         b->cursor = nir_after_instr(nir_def_instr(group[i].res));
      }

      if ((group[i].minmax || group[i].filter16) && used) {
         if (group[i].min_lod)
            nir_instr_remove(nir_def_instr(group[i].res));
         group[i].res =
            xclipse_emit_filter(b, tex, used, group[i].minmax, group[i].filter16, state->desc_gfx_level);
      }
   }
   nir_pop_if(b, NULL);

   for (unsigned i = 0; i < num_tex; i++)
      group[i].res = nir_if_phi(b, group[i].res, &group[i].tex->def);

   nir_block *rest = nir_cursor_current_block(b->cursor);
   for (unsigned i = 0; i < num_tex; i++)
      nir_def_rewrite_uses(group[i].uses, group[i].res);

   return rest;
}

/* Emulate the view minLod, the sampler reduction modes and the linear filters that the hardware ignores. */
static bool
xclipse_lower_tex_emul(nir_shader *shader, const lower_descriptors_state *state)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block_safe (block, impl) {
         nir_block *rest = block;
         while ((rest = xclipse_lower_tex_emul_block(&b, rest, state)))
            impl_progress = true;
      }

      progress |= nir_progress(impl_progress, impl, nir_metadata_none);
   }

   if (progress)
      NIR_PASS(_, shader, nir_lower_reg_intrinsics_to_ssa);

   return progress;
}

bool
radv_nir_lower_descriptors(nir_shader *shader, const struct radv_compiler_info *compiler_info,
                           const struct radv_shader_stage *stage)
{
   bool progress = false;

   lower_descriptors_state state = {
      .gfx_level = compiler_info->ac->gfx_level,
      .desc_gfx_level = compiler_info->ac->desc_gfx_level,
      .address32_hi = compiler_info->hw.address32_hi,
      .sampled_image_desc_size = compiler_info->sampled_image_desc_size,
      .combined_image_sampler_desc_size = compiler_info->combined_image_sampler_desc_size,
      .combined_image_sampler_offset = compiler_info->combined_image_sampler_offset,
      .disable_aniso_single_level =
         compiler_info->key.disable_aniso_single_level && compiler_info->ac->gfx_level < GFX8,
      .has_image_load_dcc_bug = compiler_info->ac->has_image_load_dcc_bug,
      .disable_tg4_trunc_coord = !compiler_info->ac->conformant_trunc_coord && !compiler_info->key.disable_trunc_coord,
      .has_desc_resource_level = compiler_info->ac->has_desc_resource_level,
      .enable_custom_border_on_compute_queue = compiler_info->key.enable_custom_border_on_compute_queue,
      .gfx10_descriptor_alias_robust = compiler_info->key.gfx10_descriptor_alias_robust,
      .xclipse_minlod_emul = compiler_info->key.xclipse_minlod_emul,
      .xclipse_lower_min_lod = compiler_info->key.xclipse_lower_min_lod,
      .gfx11_gather_offset = (compiler_info->hw.gfx11_isa || compiler_info->ac->gfx_level >= GFX11) &&
                             !(ac_xclipse_kill() & AC_XCLIPSE_KILL_GATHER_OFF),
      .xclipse_minmax_emul = compiler_info->key.xclipse_minmax_emul,
      .xclipse_filter16 = compiler_info->key.xclipse_filter16,
      .args = &stage->args,
      .info = &stage->info,
      .layout = &stage->layout,
   };

   /* Do an early pass over intrinsics so load_ubo lowering
    * can look at the vulkan_resource_index to tell if it's
    * an inline ubo.
    */
   progress |= nir_shader_intrinsics_pass(shader, lower_descriptors_early_intrin, nir_metadata_control_flow, &state);
   progress |= nir_shader_instructions_pass(shader, lower_descriptors_instr, nir_metadata_control_flow, &state);

   if (state.xclipse_lower_min_lod)
      progress |= nir_shader_instructions_pass(shader, xclipse_lower_min_lod_instr, nir_metadata_none, NULL);
   if (state.gfx11_gather_offset)
      progress |= nir_shader_instructions_pass(shader, lower_gfx11_gather_offset_instr, nir_metadata_none, NULL);
   if (state.xclipse_minmax_emul || state.xclipse_filter16 || state.xclipse_minlod_emul)
      progress |= xclipse_lower_tex_emul(shader, &state);

   return progress;
}
