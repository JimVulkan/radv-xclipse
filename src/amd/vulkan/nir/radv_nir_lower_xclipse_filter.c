/*
 * Copyright 2026 radv-xclipse contributors
 * SPDX-License-Identifier: MIT
 */

/* Xclipse samples depth, 16-bit UNORM/SNORM and 32-bit float channels with nearest filtering even
 * when the sampler asks for linear (probe/gfx/texfx on the 920 and 960). The formats report no
 * FILTER_LINEAR, but applications that ignore that bit get nearest results: Bloodborne's colour
 * grading LUT (16x16x16 RGBA32F) snaps every channel to 16 levels, which shows as heavy banding.
 *
 * This pass filters single-level 3D textures in the shader when the bound image has one of those
 * formats and the sampler asks for linear filtering: the 8 neighbouring texels are fetched and
 * blended. The format, level range, filter and address modes are read from the descriptors at run
 * time, so every other texture keeps the hardware sample; the original sample is kept and only
 * replaced. Wrap and clamp-to-edge address modes are emulated; anything else keeps the hardware
 * result. Runs after radv_nir_lower_descriptors (texture and sampler handles are descriptors).
 */

#include "ac_gpu_info.h"
#include "amdgfxregs.h"
#include "gfx10_format_table.h"
#include "nir_builder.h"
#include "radv_nir.h"
#include "radv_shader.h"

static nir_def *
get_field(nir_builder *b, nir_def *desc, unsigned index, unsigned mask)
{
   return nir_ubfe_imm(b, nir_channel(b, desc, index), ffs(mask) - 1, util_bitcount(mask));
}

static const enum pipe_format unfilterable[] = {
   PIPE_FORMAT_R32_FLOAT,          PIPE_FORMAT_R32G32_FLOAT,       PIPE_FORMAT_R32G32B32_FLOAT,
   PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_R16_UNORM,          PIPE_FORMAT_R16G16_UNORM,
   PIPE_FORMAT_R16G16B16A16_UNORM, PIPE_FORMAT_R16_SNORM,          PIPE_FORMAT_R16G16_SNORM,
   PIPE_FORMAT_R16G16B16A16_SNORM,
};

/* idx is wrapped (WRAP) or clamped (CLAMP_LAST_TEXEL) into [0, size). */
static nir_def *
address(nir_builder *b, nir_def *idx, nir_def *size, nir_def *wrap)
{
   nir_def *wrapped = nir_imod(b, idx, size);
   nir_def *clamped = nir_imin(b, nir_imax(b, idx, nir_imm_int(b, 0)), nir_iadd_imm(b, size, -1));
   return nir_bcsel(b, wrap, wrapped, clamped);
}

static nir_def *
lerp(nir_builder *b, nir_def *x, nir_def *y, nir_def *t)
{
   return nir_ffma(b, nir_fsub(b, y, x), t, x);
}

static nir_def *
fetch(nir_builder *b, nir_tex_instr *tex, nir_def *desc, nir_def *coord)
{
   nir_tex_instr *f = nir_tex_instr_create(b->shader, 3);
   f->op = nir_texop_txf;
   f->sampler_dim = GLSL_SAMPLER_DIM_3D;
   f->dest_type = tex->dest_type;
   f->coord_components = 3;
   f->texture_non_uniform = tex->texture_non_uniform;
   f->can_speculate = tex->can_speculate;
   f->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, desc);
   f->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   f->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&f->instr, &f->def, 4, 32);
   nir_builder_instr_insert(b, &f->instr);
   return f->def.num_components == tex->def.num_components ? &f->def
                                                           : nir_trim_vector(b, &f->def, tex->def.num_components);
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct radv_compiler_info *compiler_info = data;

   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txl &&
       tex->op != nir_texop_txd)
      return false;
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_3D || tex->is_shadow || tex->is_array || tex->is_sparse ||
       nir_alu_type_get_base_type(tex->dest_type) != nir_type_float || tex->def.bit_size != 32)
      return false;

   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int tex_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   const int samp_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   if (coord_idx < 0 || tex_idx < 0 || samp_idx < 0 || nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0)
      return false;

   nir_def *desc = tex->src[tex_idx].src.ssa;
   nir_def *samp = tex->src[samp_idx].src.ssa;
   nir_def *coord = tex->src[coord_idx].src.ssa;
   if (desc->num_components < 8 || samp->num_components < 4 || coord->num_components != 3 ||
       coord->bit_size != 32)
      return false;

   b->cursor = nir_after_instr(&tex->instr);

   /* Format: one of the formats the texture unit filters as nearest. */
   const struct gfx10_format *table = ac_get_gfx10_format_table(compiler_info->ac->desc_gfx_level);
   nir_def *fmt = get_field(b, desc, 1, ~C_00A004_FORMAT_GFX10);
   nir_def *bad_fmt = nir_imm_false(b);
   for (unsigned i = 0; i < ARRAY_SIZE(unfilterable); i++)
      bad_fmt = nir_ior(b, bad_fmt, nir_ieq_imm(b, fmt, table[unfilterable[i]].img_format));
   bad_fmt = nir_ior(b, bad_fmt,
                     nir_ieq_imm(b, fmt,
                                 compiler_info->ac->desc_gfx_level >= GFX11 ? V_008F0C_GFX11_FORMAT_32_FLOAT_CLAMP
                                                                            : V_008F0C_GFX10_FORMAT_32_FLOAT_CLAMP));

   /* One level: no mip selection to emulate. */
   nir_def *base_level = get_field(b, desc, 3, ~C_00A00C_BASE_LEVEL);
   nir_def *single = nir_ieq(b, base_level, get_field(b, desc, 3, ~C_00A00C_LAST_LEVEL_GFX10));

   /* Linear (or anisotropic linear) magnification or minification. */
   nir_def *filter = nir_ior(b, get_field(b, samp, 2, ~C_008F38_XY_MAG_FILTER),
                             get_field(b, samp, 2, ~C_008F38_XY_MIN_FILTER));
   nir_def *linear = nir_ine_imm(b, nir_iand_imm(b, filter, 1), 0);

   /* Address modes: WRAP or CLAMP_LAST_TEXEL on every axis. */
   nir_def *clamp[3] = {get_field(b, samp, 0, ~C_008F30_CLAMP_X), get_field(b, samp, 0, ~C_008F30_CLAMP_Y),
                        get_field(b, samp, 0, ~C_008F30_CLAMP_Z)};
   nir_def *wrap[3];
   nir_def *modes_ok = nir_imm_true(b);
   for (unsigned i = 0; i < 3; i++) {
      wrap[i] = nir_ieq_imm(b, clamp[i], V_008F30_SQ_TEX_WRAP);
      modes_ok = nir_iand(b, modes_ok, nir_ior(b, wrap[i], nir_ieq_imm(b, clamp[i], V_008F30_SQ_TEX_CLAMP_LAST_TEXEL)));
   }

   /* Plain weighted average only: min/max reduction samplers keep the hardware result. */
   nir_def *blend = nir_ieq_imm(b, get_field(b, samp, 0, ~C_008F30_FILTER_MODE), 0);
   modes_ok = nir_iand(b, modes_ok, blend);

   nir_def *cond = nir_iand(b, nir_iand(b, bad_fmt, single), nir_iand(b, linear, modes_ok));

   nir_def *filtered;
   nir_push_if(b, cond);
   {
      /* Size of the single level. */
      nir_def *width = nir_iadd(b, get_field(b, desc, 1, ~C_00A004_WIDTH_LO),
                                nir_ishl_imm(b, get_field(b, desc, 2, ~C_00A008_WIDTH_HI), 2));
      nir_def *height = get_field(b, desc, 2, ~C_00A008_HEIGHT);
      nir_def *depth = get_field(b, desc, 4, ~C_00A010_DEPTH_GFX10);
      nir_def *size = nir_vec3(b, width, height, depth);
      size = nir_iadd_imm(b, size, 1);
      size = nir_umax(b, nir_ushr(b, size, base_level), nir_imm_ivec3(b, 1, 1, 1));

      /* Texel space; texel centres at integer + 0.5. */
      nir_def *p = nir_fadd_imm(b, nir_fmul(b, coord, nir_i2f32(b, size)), -0.5);
      nir_def *pf = nir_ffloor(b, p);
      nir_def *frac = nir_fsub(b, p, pf);
      nir_def *i0 = nir_f2i32(b, pf);

      nir_def *lo[3], *hi[3];
      for (unsigned c = 0; c < 3; c++) {
         nir_def *s = nir_channel(b, size, c);
         nir_def *i = nir_channel(b, i0, c);
         lo[c] = address(b, i, s, wrap[c]);
         hi[c] = address(b, nir_iadd_imm(b, i, 1), s, wrap[c]);
      }

      nir_def *t[8];
      for (unsigned n = 0; n < 8; n++)
         t[n] = fetch(b, tex, desc, nir_vec3(b, n & 1 ? hi[0] : lo[0], n & 2 ? hi[1] : lo[1], n & 4 ? hi[2] : lo[2]));

      const unsigned n = tex->def.num_components;
      nir_def *fx = nir_replicate(b, nir_channel(b, frac, 0), n);
      nir_def *fy = nir_replicate(b, nir_channel(b, frac, 1), n);
      nir_def *fz = nir_replicate(b, nir_channel(b, frac, 2), n);
      nir_def *x00 = lerp(b, t[0], t[1], fx), *x10 = lerp(b, t[2], t[3], fx);
      nir_def *x01 = lerp(b, t[4], t[5], fx), *x11 = lerp(b, t[6], t[7], fx);
      nir_def *y0 = lerp(b, x00, x10, fy), *y1 = lerp(b, x01, x11, fy);
      filtered = lerp(b, y0, y1, fz);
   }
   nir_pop_if(b, NULL);
   nir_def *result = nir_if_phi(b, filtered, &tex->def);

   nir_foreach_use_including_if_safe(use, &tex->def) {
      if (nir_src_is_if(use) || nir_src_use_instr(use) != nir_def_instr(result))
         nir_src_rewrite(use, result);
   }
   return true;
}

bool
radv_nir_lower_xclipse_filter(nir_shader *shader, const struct radv_compiler_info *compiler_info)
{
   return nir_shader_tex_pass(shader, lower_tex, nir_metadata_none, (void *)compiler_info);
}
