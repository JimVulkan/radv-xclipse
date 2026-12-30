/*
 * Copyright 2026 JimVulkan
 *
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"
#include "radv_nir.h"

/* What a value depends on. */
enum {
   DEP_NOISE = 1 << 0,   /* fract() or a texel: likely different in each pixel */
   DEP_SCATTER = 1 << 1, /* a rotation by such a value, or a texel */
   DEP_PIXEL = 1 << 2,   /* the position of the pixel */
};

#define SCATTERED_READS 8
#define MANY_SCATTERED_READS 16

struct texture_reads {
   const void *texture;
   unsigned index;
   unsigned num_random;
   /* Different values of u and v of all the reads. */
   nir_scalar coords[2][MANY_SCATTERED_READS];
   unsigned num_coords[2];
};

static uint8_t
alu_deps(const nir_alu_instr *alu)
{
   uint8_t deps = 0;

   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
      deps |= nir_def_instr(alu->src[i].src.ssa)->pass_flags;

   switch (alu->op) {
   case nir_op_ffract:
      return deps | DEP_NOISE;
   case nir_op_fsin_normalized_2_pi:
   case nir_op_fcos_normalized_2_pi: {
      /* The lowering of sin and cos adds a fract(), which says nothing. */
      const nir_alu_instr *arg = nir_src_as_alu(alu->src[0].src);
      if (arg && arg->op == nir_op_ffract)
         deps = nir_def_instr(arg->src[0].src.ssa)->pass_flags;
      FALLTHROUGH;
   }
   case nir_op_fsin:
   case nir_op_fcos:
      return deps & DEP_NOISE ? deps | DEP_SCATTER : deps;
   default:
      return deps;
   }
}

/* The dependencies that u and v of a read have in common. A texel in one of them alone, or without a
 * position, is a lookup in a table, and those reads are close to each other. */
static uint8_t
coord_deps(const nir_tex_instr *tex, nir_scalar uv[2])
{
   const int idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);

   if (idx < 0 || tex->coord_components < 2)
      return 0;

   for (unsigned i = 0; i < 2; i++)
      uv[i] = nir_scalar_resolved(tex->src[idx].src.ssa, i);
   return nir_def_instr(uv[0].def)->pass_flags & nir_def_instr(uv[1].def)->pass_flags;
}

static void
add_coord(struct texture_reads *reads, unsigned i, nir_scalar coord)
{
   for (unsigned j = 0; j < reads->num_coords[i]; j++) {
      if (nir_scalar_equal(reads->coords[i][j], coord))
         return;
   }
   if (reads->num_coords[i] < MANY_SCATTERED_READS)
      reads->coords[i][reads->num_coords[i]++] = coord;
}

static bool
in_loop(const nir_block *block)
{
   for (const nir_cf_node *node = block->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

/* The limit for the reads of one block, 0 for none. */
static unsigned
reads_waves(const struct texture_reads *reads, unsigned num_textures, unsigned max_waves, bool fixed_patterns)
{
   unsigned num_random = 0, num_fixed = 0;

   for (unsigned i = 0; i < num_textures; i++) {
      num_random = MAX2(num_random, reads[i].num_random);
      num_fixed = MAX2(num_fixed, MIN2(reads[i].num_coords[0], reads[i].num_coords[1]));
   }

   /* With few reads per wave, fewer waves than 8 cannot keep the SIMD busy when the reads turn out to be
    * close together. */
   if (num_random >= SCATTERED_READS)
      return num_random < MANY_SCATTERED_READS ? MAX2(max_waves, 8) : max_waves;
   if (fixed_patterns && num_fixed >= SCATTERED_READS)
      return MAX2(max_waves, num_fixed < MANY_SCATTERED_READS ? 8 : 6);
   return 0;
}

/* How many waves per SIMD a shader should have that reads one texture at many places. All the waves in
 * flight compete for the texture caches, and fewer of them run such a shader faster.
 *
 * Some of these shaders read at offsets that are random in each pixel: ambient occlusion, screen space
 * reflections, soft shadows. Others, only considered with fixed_patterns, have the same offsets in all
 * pixels, in the shape of a disc or a ray. The reads of a blur along a line or in a grid share their
 * rows or columns; that is cheap for the caches, and these shaders want all their waves.
 *
 * Only reads of the same block count together. A ray march that stops at a hit has to wait for each of
 * its reads, and with fewer waves the SIMD would have nothing else to do.
 */
unsigned
radv_nir_scattered_reads_waves(nir_shader *shader, unsigned max_waves, bool fixed_patterns)
{
   struct texture_reads reads[16];
   unsigned waves = 0;

   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         unsigned num_textures = 0;

         nir_foreach_instr (instr, block) {
            instr->pass_flags = 0;

            if (instr->type == nir_instr_type_alu) {
               instr->pass_flags = alu_deps(nir_instr_as_alu(instr));
               continue;
            }

            if (instr->type == nir_instr_type_intrinsic) {
               switch (nir_instr_as_intrinsic(instr)->intrinsic) {
               case nir_intrinsic_load_input:
               case nir_intrinsic_load_interpolated_input:
               case nir_intrinsic_load_frag_coord:
               case nir_intrinsic_load_frag_coord_xy:
               case nir_intrinsic_load_pixel_coord:
               case nir_intrinsic_load_global_invocation_id:
               case nir_intrinsic_load_local_invocation_id:
               case nir_intrinsic_load_local_invocation_index:
                  instr->pass_flags = DEP_PIXEL;
                  break;
               default:
                  break;
               }
               continue;
            }

            if (instr->type != nir_instr_type_tex)
               continue;

            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (nir_tex_instr_is_query(tex))
               continue;
            instr->pass_flags = DEP_NOISE | DEP_SCATTER;

            nir_scalar uv[2];
            const uint8_t deps = coord_deps(tex, uv);
            if (!(deps & DEP_PIXEL))
               continue;

            const void *texture = NULL;
            const int deref = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
            const int handle = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
            if (deref >= 0)
               texture = nir_deref_instr_get_variable(nir_src_as_deref(tex->src[deref].src));
            else if (handle >= 0)
               texture = tex->src[handle].src.ssa;

            unsigned i = 0;
            while (i < num_textures && (reads[i].texture != texture || reads[i].index != tex->texture_index))
               i++;
            if (i == num_textures) {
               if (num_textures == ARRAY_SIZE(reads))
                  continue;
               reads[num_textures++] = (struct texture_reads){.texture = texture, .index = tex->texture_index};
            }

            /* The loops that are left are the long ones. */
            if (deps & DEP_SCATTER)
               reads[i].num_random += in_loop(block) ? MANY_SCATTERED_READS : 1;
            add_coord(&reads[i], 0, uv[0]);
            add_coord(&reads[i], 1, uv[1]);
         }

         /* The strictest limit of all blocks. */
         const unsigned limit = reads_waves(reads, num_textures, max_waves, fixed_patterns);
         if (limit)
            waves = waves ? MIN2(waves, limit) : limit;
      }
   }

   return waves;
}
