/*
 * Copyright 2026 JimVulkan
 * SPDX-License-Identifier: MIT
 */

/* Runtime unroll of counted loops whose trip count is only known when the shader runs.
 *
 * ACO waits for every load of an iteration before the next iteration issues its own, so a loop
 * like "for (i = g; i < n; i += T) s += src[i];" keeps one load in flight per wave. NIR unrolls
 * only loops with a constant trip count. On the Xclipse 920 a hand-unrolled x4 copy of such a loop
 * is 35% faster for L2-resident reads and 8% faster for texelFetch (probe/gfx/roofline, l2_rd_u4
 * and tex_point8_u4); the vendor compiler does not unroll them either.
 *
 * Shape handled (innermost loop, single exit, no other jumps):
 *
 *    loop {                                   loop {
 *       H          (header, one block)           H
 *       if (i >= n) break;                       if (i >= n) break;
 *       B          (body)               ->       if (vote_all(k - 1 more iterations cannot exit)) {
 *    }                                              B  H B  H B  H B     (k copies)
 *                                                } else {
 *                                                   B
 *                                                }
 *                                             }
 *
 * i is a header phi stepped by an invariant amount (i_next = i + step), n is invariant, and the
 * exit test is i < n or i <= n (signed or unsigned) in either polarity. The guard proves without
 * overflow that iterations 1 .. k-1 after this one pass the test, so the copies run exactly the
 * iterations the original loop would. vote_all keeps every lane on the same path: subgroup
 * operations, derivatives and implicit-LOD sampling see the same active lanes as before.
 *
 * The loop phis go through registers while cloning (like nir_opt_loop_unroll) and back to SSA at
 * the end.
 */

#include "nir.h"
#include "nir_builder.h"
#include "nir_control_flow.h"
#include "radv_nir.h"

#include <string.h>

enum rel { REL_LT, REL_GE, REL_GT, REL_LE };

struct ru_match {
   nir_loop *loop;
   nir_block *header;
   nir_if *term;
   nir_def *iv;   /* header phi */
   nir_scalar n;    /* invariant limit */
   nir_scalar step; /* invariant step */
   bool is_signed;
   bool le; /* continue while i <= n (else i < n) */
   unsigned k;
};

static bool
list_is_empty_block(struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   return node->type == nir_cf_node_block && exec_list_is_empty(&nir_cf_node_as_block(node)->instr_list);
}

static bool
list_is_only_break(struct exec_list *list)
{
   if (!exec_list_is_singular(list))
      return false;
   nir_cf_node *node = exec_node_data(nir_cf_node, exec_list_get_head(list), node);
   if (node->type != nir_cf_node_block)
      return false;
   nir_block *block = nir_cf_node_as_block(node);
   nir_instr *first = nir_block_first_instr(block);
   return first && first == nir_block_last_instr(block) && first->type == nir_instr_type_jump &&
          nir_instr_as_jump(first)->type == nir_jump_break;
}

static bool
is_invariant(nir_scalar s, nir_loop *loop)
{
   if (s.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(s))
      return true;
   return nir_def_block(s.def)->index < nir_loop_first_block(loop)->index;
}

/* A load_const inside the loop may sit after the guard; rebuild it there. */
static nir_def *
invariant_at(nir_builder *b, nir_scalar s)
{
   if (nir_scalar_is_const(s))
      return nir_imm_int(b, nir_scalar_as_uint(s));
   return nir_channel(b, s.def, s.comp);
}

static bool
is_memory_load(nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const char *name = nir_intrinsic_infos[nir_instr_as_intrinsic(instr)->intrinsic].name;
   if (!strstr(name, "load"))
      return false;
   return strstr(name, "image") || strstr(name, "ssbo") || strstr(name, "global") || strstr(name, "ubo") ||
          strstr(name, "shared") || strstr(name, "buffer");
}

/* Streaming walk detection. True if s is an affine function of the counter: built from iv by
 * add, multiply and shift with loop-invariant operands (masking or any other op breaks it). */
static bool
before_loop(nir_scalar s, nir_loop *loop)
{
   return nir_scalar_is_const(s) || nir_def_block(s.def)->index < nir_loop_first_block(loop)->index;
}

/* scale: how far s moves per unit of iv, 0 if that is not a constant. */
static bool
is_affine_in_iv(nir_scalar s, nir_def *iv, nir_loop *loop, unsigned depth, uint64_t *scale)
{
   *scale = 1;
   if (s.def == iv)
      return true;
   if (depth > 8 || !nir_scalar_is_alu(s))
      return false;
   nir_op op = nir_scalar_alu_op(s);
   if (op != nir_op_iadd && op != nir_op_imul && op != nir_op_ishl && op != nir_op_amul &&
       op != nir_op_u2u64 && op != nir_op_i2i64 && op != nir_op_mov)
      return false;
   bool found = false;
   uint64_t sum = 0, factor = 1;
   for (unsigned i = 0; i < nir_op_infos[op].num_inputs; i++) {
      nir_scalar src = nir_scalar_chase_alu_src(s, i);
      if (before_loop(src, loop)) {
         if (op == nir_op_imul || op == nir_op_amul)
            factor = nir_scalar_is_const(src) ? nir_scalar_as_uint(src) : 0;
         else if (op == nir_op_ishl)
            factor = nir_scalar_is_const(src) ? 1ull << (nir_scalar_as_uint(src) & 31) : 0;
         continue;
      }
      if ((op == nir_op_ishl && i == 1) || (found && op != nir_op_iadd))
         return false;
      uint64_t src_scale;
      if (!is_affine_in_iv(src, iv, loop, depth + 1, &src_scale))
         return false;
      sum = found && (!sum || !src_scale) ? 0 : sum + src_scale;
      found = true;
   }
   *scale = sum * factor;
   return found;
}

/* A grid-stride walk: a buffer load whose address is affine in the counter and moves by more than
 * XCLIPSE_STREAM_STRIDE bytes per iteration, or by an amount only known at run time. Unrolled, one
 * wave's loads land in rows far apart, which on the 530 halves DRAM streaming bandwidth; short
 * walks (light lists, small arrays) stay contiguous. */
#define XCLIPSE_STREAM_STRIDE 256
static bool
has_strided_stream(nir_loop *loop, nir_def *iv, nir_scalar step)
{
   const uint64_t istep = nir_scalar_is_const(step) ? llabs(nir_scalar_as_int(step)) : 0;
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic || !is_memory_load(instr))
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         const char *name = nir_intrinsic_infos[intr->intrinsic].name;
         if (strstr(name, "shared") || strstr(name, "image"))
            continue;
         for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; i++) {
            nir_def *src = intr->src[i].ssa;
            for (unsigned c = 0; c < src->num_components; c++) {
               uint64_t scale;
               if (is_affine_in_iv(nir_get_scalar(src, c), iv, loop, 0, &scale) &&
                   (!scale || !istep || scale * istep > XCLIPSE_STREAM_STRIDE))
                  return true;
            }
         }
      }
   }
   return false;
}

/* Walks the body after the terminator: no jumps, no loops. Adds up cost and looks for loads. */
static bool
scan_body(nir_cf_node *start, unsigned *cost, bool *has_load)
{
   for (nir_cf_node *node = start; node; node = nir_cf_node_next(node)) {
      if (node->type == nir_cf_node_loop)
         return false;
      nir_foreach_block_in_cf_node(block, node) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_jump || instr->type == nir_instr_type_call)
               return false;
            if (instr->type == nir_instr_type_phi || instr->type == nir_instr_type_load_const ||
                instr->type == nir_instr_type_undef)
               continue;
            *has_load |= is_memory_load(instr);
            (*cost)++;
         }
      }
   }
   return true;
}

static bool
match_loop(nir_loop *loop, unsigned max_k, unsigned max_cost, struct ru_match *m)
{
   if (loop->control == nir_loop_control_dont_unroll || loop->factor_unrolled || loop->partially_unrolled ||
       nir_loop_has_continue_construct(loop))
      return false;

   nir_cf_node *first = exec_node_data(nir_cf_node, exec_list_get_head(&loop->body), node);
   nir_cf_node *second = nir_cf_node_next(first);
   if (first->type != nir_cf_node_block || !second || second->type != nir_cf_node_if)
      return false;

   nir_block *header = nir_cf_node_as_block(first);
   nir_if *term = nir_cf_node_as_if(second);
   bool break_then;
   if (list_is_only_break(&term->then_list) && list_is_empty_block(&term->else_list))
      break_then = true;
   else if (list_is_only_break(&term->else_list) && list_is_empty_block(&term->then_list))
      break_then = false;
   else
      return false;

   /* Header: phis and plain instructions only. */
   unsigned cost = 0;
   bool has_load = false;
   nir_foreach_instr(instr, header) {
      if (instr->type == nir_instr_type_jump || instr->type == nir_instr_type_call)
         return false;
      if (instr->type == nir_instr_type_phi || instr->type == nir_instr_type_load_const)
         continue;
      has_load |= is_memory_load(instr);
      cost++;
   }
   if (!scan_body(nir_cf_node_next(second), &cost, &has_load) || !has_load || !cost)
      return false;

   unsigned k = max_k;
   while (k >= 2 && cost * k > max_cost)
      k /= 2;
   if (k < 2)
      return false;

   /* Exit test: [inot] cmp(i, n) or cmp(n, i). */
   bool negate = break_then;
   nir_def *cond = term->condition.ssa;
   nir_instr *ci = nir_def_instr(cond);
   if (ci->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(ci);
   if (alu->op == nir_op_inot) {
      negate = !negate;
      if (alu->src[0].src.ssa->num_components != 1 || nir_def_instr(alu->src[0].src.ssa)->type != nir_instr_type_alu)
         return false;
      alu = nir_instr_as_alu(nir_def_instr(alu->src[0].src.ssa));
   }

   bool is_signed;
   enum rel rel;
   switch (alu->op) {
   case nir_op_ult: is_signed = false; rel = REL_LT; break;
   case nir_op_uge: is_signed = false; rel = REL_GE; break;
   case nir_op_ilt: is_signed = true; rel = REL_LT; break;
   case nir_op_ige: is_signed = true; rel = REL_GE; break;
   default: return false;
   }
   nir_scalar a = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   nir_scalar bs = nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   if (a.def->bit_size != 32)
      return false;

   nir_def *iv;
   nir_scalar n;
   if (a.def->num_components == 1 && nir_def_instr(a.def)->type == nir_instr_type_phi &&
       nir_def_block(a.def) == header) {
      iv = a.def;
      n = bs;
   } else if (bs.def->num_components == 1 && nir_def_instr(bs.def)->type == nir_instr_type_phi &&
              nir_def_block(bs.def) == header) {
      iv = bs.def;
      n = a;
      rel = rel == REL_LT ? REL_GT : REL_LE; /* n < i  ->  i > n,  n >= i  ->  i <= n */
   } else {
      return false;
   }
   if (negate) {
      static const enum rel neg[] = {[REL_LT] = REL_GE, [REL_GE] = REL_LT, [REL_GT] = REL_LE, [REL_LE] = REL_GT};
      rel = neg[rel];
   }
   if ((rel != REL_LT && rel != REL_LE) || !is_invariant(n, loop))
      return false;

   /* i_next = iadd(i, step) on the back edge. */
   nir_phi_instr *phi = nir_instr_as_phi(nir_def_instr(iv));
   if (exec_list_length(&phi->srcs) != 2)
      return false;
   nir_def *next = NULL;
   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_foreach_phi_src(src, phi) {
      if (src->pred != pre)
         next = src->src.ssa;
   }
   if (!next || nir_def_instr(next)->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *inc = nir_instr_as_alu(nir_def_instr(next));
   if (inc->op != nir_op_iadd || inc->def.num_components != 1)
      return false;
   nir_scalar step;
   if (inc->src[0].src.ssa == iv && !inc->src[0].swizzle[0])
      step = nir_get_scalar(inc->src[1].src.ssa, inc->src[1].swizzle[0]);
   else if (inc->src[1].src.ssa == iv && !inc->src[1].swizzle[0])
      step = nir_get_scalar(inc->src[0].src.ssa, inc->src[0].swizzle[0]);
   else
      return false;
   if (!is_invariant(step, loop))
      return false;

   *m = (struct ru_match){loop, header, term, iv, n, step, is_signed, rel == REL_LE, k};
   return true;
}

static void
unroll(nir_function_impl *impl, struct ru_match *m)
{
   nir_shader *shader = impl->function->shader;
   nir_loop *loop = m->loop;
   nir_builder b = nir_builder_create(impl);

   /* Guard, at the top of the body (the exit test already passed for this iteration). */
   b.cursor = nir_after_cf_node(&m->term->cf_node);
   nir_def *n = invariant_at(&b, m->n);
   nir_def *step = invariant_at(&b, m->step);
   nir_def *span = nir_imul_imm(&b, step, m->k - 1);
   nir_def *dist = nir_isub(&b, n, m->iv); /* fits in 32 bits unsigned: i < n or i <= n */
   nir_def *ok = m->le ? nir_uge(&b, dist, span) : nir_ult(&b, span, dist);
   ok = nir_iand(&b, ok, nir_ult_imm(&b, step, 0x40000000u)); /* (k - 1) * step does not wrap */
   if (m->is_signed)
      ok = nir_iand(&b, ok, nir_ilt(&b, nir_imm_int(&b, 0), step)); /* signed: only rising counters */
   nir_def *guard = nir_vote_all(&b, 1, ok);
   nir_instr *guard_instr = nir_def_instr(guard);

   /* Loop phis to registers: copies then chain through register reads and writes. */
   nir_lower_phis_to_regs_block(m->header, true);

   nir_cf_list body;
   nir_cf_extract(&body, nir_after_instr(guard_instr), nir_after_cf_list(&loop->body));

   b.cursor = nir_after_instr(guard_instr);
   nir_if *nif = nir_push_if(&b, guard);
   for (unsigned c = 0; c < m->k; c++) {
      struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
      if (c) {
         nir_foreach_instr(instr, m->header) {
            nir_instr *copy = nir_instr_clone_deep(shader, instr, remap);
            nir_builder_instr_insert(&b, copy);
         }
      }
      nir_cf_list_clone_and_reinsert(&body, &nif->cf_node, b.cursor, remap);
      b.cursor = nir_after_cf_list(&nif->then_list);
      _mesa_hash_table_destroy(remap, NULL);
   }
   nir_push_else(&b, nif);
   nir_cf_list_clone_and_reinsert(&body, &nif->cf_node, b.cursor, NULL);
   nir_pop_if(&b, nif);
   nir_cf_delete(&body);

   loop->factor_unrolled = true;
}

static void
collect_loops(struct exec_list *list, struct util_dynarray *out, bool *has_loop)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if:
         collect_loops(&nir_cf_node_as_if(node)->then_list, out, has_loop);
         collect_loops(&nir_cf_node_as_if(node)->else_list, out, has_loop);
         break;
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         bool inner = false;
         collect_loops(&loop->body, out, &inner);
         if (!inner)
            util_dynarray_append(out, loop);
         *has_loop = true;
         break;
      }
      default:
         break;
      }
   }
}

bool
radv_nir_opt_xclipse_runtime_unroll(nir_shader *shader, unsigned max_k, unsigned max_cost, bool skip_strided_streams)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      struct util_dynarray loops;
      util_dynarray_init(&loops, NULL);
      bool has_loop = false;
      collect_loops(&impl->body, &loops, &has_loop);

      bool impl_progress = false;
      util_dynarray_foreach(&loops, nir_loop *, lp) {
         struct ru_match m;
         nir_index_blocks(impl);
         if (match_loop(*lp, max_k, max_cost, &m) &&
             !(skip_strided_streams && has_strided_stream(m.loop, m.iv, m.step))) {
            unroll(impl, &m);
            impl_progress = true;
         }
      }
      util_dynarray_fini(&loops);

      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_none);
         nir_lower_reg_intrinsics_to_ssa_impl(impl);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }
   return progress;
}
