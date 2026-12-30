/*
 * Copyright © 2017 Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include "ac_gpu_info.h"
#include "ac_xclipse_log.h"
#include "ac_shader_util.h"
#include "ac_debug.h"
#include "ac_surface.h"
#include "ac_linux_drm.h"
#include "util/u_sync_provider.h"

#include "addrlib/src/amdgpu_asic_addr.h"
#include "amd_family.h"

#include "radv_logcat.h"
#include <android/log.h>
#include "amdgfxregs.h"
#include "ac_titan_regmap.h"

/* TITAN's register remap is a global: __ac_cmdbuf_set_reg_seq() has no device pointer.
 * See ac_titan_regmap.h. */
bool ac_titan_regmap_active = false;
uint32_t ac_titan_regmap_level = 0;
bool ac_titan_regmap_suppress = true;
bool ac_titan_sh_cu_masks = false;
int ac_titan_cb_ext_slot = -1;
int ac_titan_cb_view_slot = -1;
uint32_t ac_titan_regmap_hits = 0;
uint16_t ac_titan_ctx_tab[AC_TITAN_CTX_DWORDS];
uint16_t ac_titan_sh_tab[AC_TITAN_SH_DWORDS];
bool ac_titan_runcheck_on = false;

/* Two kinds of collision:
 *   MOVED x MOVED    two entries land on the same destination: a table bug, fatal.
 *   MOVED x IDENTITY an entry lands on a slot the table leaves alone: a clobber only if the
 *                    driver writes that slot. Warn with the offset; check against an IB dump.
 * (PA_SU_SC_MODE_CNTL 0x205 -> 0x204 was the second kind and destroyed PA_CL_CLIP_CNTL.) */
static bool
ac_titan_check_space(const char *space, uint32_t n, uint32_t (*remap)(uint32_t),
                     uint16_t *src_of, uint32_t *n_moved, uint32_t *n_warn)
{
   bool fatal = false;

   memset(src_of, 0, n * sizeof(*src_of));
   *n_moved = 0;
   *n_warn = 0;

   for (uint32_t dw = 0; dw < n; dw++) {
      const uint32_t to = remap(dw);

      if (to >= n) {
         RADV_LOGI("[XCLIPSE] TITAN regmap BAD: %s 0x%03x -> 0x%03x is outside the space",
                   space, dw, to);
         fatal = true;
         continue;
      }
      if (to != dw)
         (*n_moved)++;

      if (src_of[to]) {
         const uint32_t other = src_of[to] - 1;
         const bool both_moved = (remap(other) != other) && (to != dw);

         if (both_moved) {
            RADV_LOGI("[XCLIPSE] TITAN regmap COLLISION (FATAL): %s 0x%03x and 0x%03x are "
                      "both remapped onto 0x%03x", space, other, dw, to);
            fatal = true;
         } else {
            (*n_warn)++;
            RADV_LOGI("[XCLIPSE] TITAN regmap lands on an unmapped slot: %s 0x%03x -> 0x%03x, "
                      "shared with 0x%03x. Clobbers ONLY if the driver writes 0x%03x -- check "
                      "an IB dump.",
                      space, (to != dw) ? dw : other, to, (to != dw) ? other : dw, to);
         }
      } else {
         src_of[to] = dw + 1;
      }
   }
   return !fatal;
}

bool
ac_titan_regmap_validate(void)
{
   /* Static rather than stack: 16 KB, and this runs once at device init. */
   static uint16_t src_of[AC_TITAN_CTX_DWORDS];
   uint32_t moved_ctx = 0, moved_sh = 0, warn_ctx = 0, warn_sh = 0;
   bool ok = true;

   ok &= ac_titan_check_space("ctx", AC_TITAN_CTX_DWORDS, ac_titan_ctx_dw, src_of,
                              &moved_ctx, &warn_ctx);
   ok &= ac_titan_check_space("sh", AC_TITAN_SH_DWORDS, ac_titan_sh_dw, src_of,
                              &moved_sh, &warn_sh);

   RADV_LOGI("[XCLIPSE] TITAN regmap: %u ctx + %u sh entries move, %u warnings, fatal=%s",
             moved_ctx, moved_sh, warn_ctx + warn_sh, ok ? "no" : "YES");
   return ok;
}

int ac_titan_mapovr_n = 0;
uint32_t ac_titan_mapovr_src[AC_TITAN_MAPOVR_MAX];
uint32_t ac_titan_mapovr_dst[AC_TITAN_MAPOVR_MAX];

void
ac_titan_report_split_run(uint32_t base, uint32_t dw, uint32_t num, uint32_t d0, uint32_t dk,
                          uint32_t k)
{
   /* Report each offending run once. */
   static uint32_t seen[64];
   static unsigned n_seen;
   const uint32_t key = (base << 16) ^ (dw << 4) ^ num;

   for (unsigned i = 0; i < n_seen; i++)
      if (seen[i] == key)
         return;
   if (n_seen < ARRAY_SIZE(seen))
      seen[n_seen++] = key;

   RADV_LOGI("[XCLIPSE] SPLIT-RUN base=0x%05x dw=0x%03x num=%u : dw+%u lands at 0x%03x, "
             "not 0x%03x -- this emission site must be split",
             base, dw, num, k, dk, d0 + k);
}

void
ac_titan_mapovr_parse(void)
{
   ac_titan_mapovr_n = 0;

   const char *s = getenv("RADV_XCLIPSE_MAPOVR");
   if (!s || !s[0])
      return;

   while (*s && ac_titan_mapovr_n < AC_TITAN_MAPOVR_MAX) {
      char *end;
      unsigned long src = strtoul(s, &end, 16);
      if (end == s || *end != ':')
         break;
      unsigned long dst = strtoul(end + 1, &end, 16);
      if (src > 0x3ff || dst > 0x3ff)
         break;
      ac_titan_mapovr_src[ac_titan_mapovr_n] = (uint32_t)src;
      ac_titan_mapovr_dst[ac_titan_mapovr_n] = (uint32_t)dst;
      ac_titan_mapovr_n++;
      if (*end != ',')
         break;
      s = end + 1;
   }

   for (int i = 0; i < ac_titan_mapovr_n; i++)
      RADV_LOGI("[XCLIPSE] TITAN map OVERRIDE %u/%u: ctx 0x%03x -> 0x%03x",
                i + 1, ac_titan_mapovr_n, ac_titan_mapovr_src[i], ac_titan_mapovr_dst[i]);
}

void
ac_titan_regmap_set_level(uint32_t level)
{
   /* Set the level before validating, so the validator checks the table actually used. */
   ac_titan_regmap_level = level;
   ac_titan_regmap_active = level > 0;

   /* Parse overrides before validating too; a colliding override is refused like a bad table. */
   ac_titan_mapovr_parse();

   /* The tables ac_titan_remap_dw() reads, from the same functions the validator checks. */
   for (uint32_t dw = 0; dw < AC_TITAN_CTX_DWORDS; dw++)
      ac_titan_ctx_tab[dw] = ac_titan_ctx_dw(dw);
   for (uint32_t dw = 0; dw < AC_TITAN_SH_DWORDS; dw++)
      ac_titan_sh_tab[dw] = ac_titan_sh_dw(dw);

   /* Refuse rather than half-apply: a colliding table is worse than no remap. */
   if (level > 0 && !ac_titan_regmap_validate()) {
      RADV_LOGI("[XCLIPSE] TITAN regmap REFUSED -- fix the table above; running unmapped");
      ac_titan_regmap_active = false;
      ac_titan_regmap_level = 0;
   }
   ac_titan_runcheck_on = ac_titan_regmap_active && ac_xclipse_runcheck() != 0;
}

#include "util/macros.h"
#include "util/u_math.h"
#include "util/os_misc.h"
#include "util/format/u_format.h"

#include <stdio.h>
#include <ctype.h>
#include <inttypes.h>

#include <string.h>
#include <stdlib.h>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

/* Which Xclipse is this? pci_id cannot tell: Samsung assigns 0x73A0 to every CHIP_VANGOGH_LITE.
 * Primary signal: ro.soc.model. Corroboration: chip_rev (read from mmGRBM_CHIP_REVISION):
 *
 *     s5e9925 (S22U, Xclipse 920)  chip_rev 0x00600201  gen 0 mod 0x60  kernel family 144 VGH
 *     s5e8845 (A55,  Xclipse 530)  chip_rev 0x01300100  gen 1 mod 0x30  kernel family 147 MGFX
 *     s5e9945 (S24,  Xclipse 940, MAGELLAN CARL)  chip_rev 0x02600200  gen 2 mod 0x60  kernel family 147 MGFX
 *     s5e8855 (Tab S10 FE, A56, Xclipse 540, ARIEL)  chip_rev 0x02300100  gen 2 mod 0x30  kernel family 147 MGFX
 *     s5e9955 (Z Flip7, Xclipse 950, GALILEO)  chip_rev 0x03600200  gen 3 mod 0x60  kernel family 147 MGFX
 *     s5e9965 (S26+, Xclipse 960, JUNO)  chip_rev 0x04600200  gen 4 mod 0x60  kernel family 147 MGFX
 *     s5e8865 (A57, Xclipse 550, TRITON)  chip_rev 0x03300100  gen 3 mod 0x30  kernel family 147 MGFX
 *
 * On disagreement chip_rev wins and it is logged. Reports the decision and its source. */
#define AC_MGFX_GEN(rev) (((rev) >> 24) & 0xff)
#define AC_MGFX_MOD(rev) (((rev) >> 16) & 0xff)

/* One row per chip; see struct ac_xclipse_chip. NONE (not an Xclipse) and UNKNOWN keep the
 * upstream behaviour. Only the 920 was measured to need pacing; only the 940 froze on CP DMA
 * prefetch (the 540 follows it: its vendor driver never prefetches either).
 *
 * pbb is the vendor's binner, decoded from its command stream (vspy): 64x64 bins where upstream
 * floors them at 128x128, several states per bin instead of one, the allocation budget of a
 * 1024-line parameter cache (341, where pc_lines 256 gives 85) and PA_SC_BINNER_CNTL_2, which
 * upstream never writes on GFX10.3 (bit 22 SBB_ENABLE, 23 ENABLE_PING_PONG_BIN_ORDER, 24-25 the
 * flip, 21 DISABLE_NOPCEXPORT_BREAKBATCH_CONDITION; field names from Samsung's gc_10_4_0 sh_mask
 * headers). The 920 values are on: probe/gfx/perfax measures image copies +47%, blits +95%, buffer
 * to image uploads +49%, alpha-tested fill +12% and nothing slower. Its ZPP is per draw (zpp_max
 * 3000; the vendor 920 stream has no ZPP). S22U 2026-12-05, interleaved rounds, off -> per draw
 * (every draw): zpass 0.38 -> 0.25 ms (0.25), perfgame G-buffer 0.31-0.48 -> 0.20-0.21, gdepth 0.70-0.74
 * -> 0.52-0.54, deferred 0.57-0.64 -> 0.49-0.54, geom unchanged at 1.5 (2.4), pass_small 1.94 -> 1.86,
 * zrej 2-7% slower, fill_flat and fill_dep unchanged; vktest 25/25, gfx_probe 0-18 same hashes. The cap
 * from two occluding grids (PERFAX_GEOMN), ZPP on against off by vertices per draw: geom_alu 1944 -30%,
 * 2400 -16%, 2646 -10%, 2904 -5%, 3174 -2%, 4056 -3%; flat geom costs 2-7% from 2166 up; zonly neutral.
 * The 530 values are
 * its own: 4/32 states and 1792 prims per batch, PAL's MGfx defaults. Its bins are computed: the
 * 530 has one RB and one TCC, so the upstream formula gives 64x64 for RGBA8 + depth (the vendor's
 * value) and 32x32 for two RGBA16F targets. The 530 row was off after Fenyx on the A55 measured it
 * neutral (54.9 against 55.4 ms of GPU per frame); it is on since perfax on an RTL A55 (2026-11-18,
 * two interleaved rounds): fill_tex 4.1-5.7 -> 2.9-3.0 ms, fill_dep 2.1-2.3 -> 1.43, fill_disc
 * 1.2-1.9 -> 0.69-0.76, geom 8.0-8.4 -> 5.2-5.5, blit 1.2-1.35 -> 0.74, fill_flat unchanged.
 * Its ZPP is per draw (zpp_max 4096): perfax zpass 0.94 -> 0.55 ms (vendor 0.56), perfgame G-buffer
 * 0.76 -> 0.45 (vendor 0.44), deferred 1.36 -> 1.04 (vendor 1.04), geom unchanged at 4.6 (ZPP on every
 * draw: 7.1). The win needs the occluder in the same batch of 1792 primitives: on two occluding grids
 * with an expensive shader it halves the time at 1536 vertices per draw and is gone at 6144, while
 * flat geometry pays 13% there.
 * The 540 row is the vendor's on the A56 (32x64 bins, 4/32 states, 1792 prims per batch) and is on.
 * Its CNTL_2 is 0x03e00800 (on TITAN's map CNTL_2 sits at ctx 0x313): the 530's bits plus bit 11
 * ZPP_ENABLED, the binner's depth pre-pass. ZPP is left out: it takes perfax zpass (8 back-to-front
 * depth-tested layers) from 0.95 to 0.43 ms but dense geometry from 4.7 to 7.2 ms (the vendor's
 * 7.4), and neither ZPP_OPTIMIZATION nor an area threshold keeps geometry fast, so it is per draw
 * (zpp_max 16384). Tab S10 FE+ 2026-12-23, off -> per draw (vendor): perfax zswap 5.44 -> 0.42 ms (0.44),
 * zpass 0.95 -> 0.42 (0.43), perfgame G-buffer 0.76 -> 0.42 (0.43), deferred 1.36 -> 0.98 (1.01), gdepth
 * 1.81 -> 1.15 (1.20). The cap from two occluding grids by vertices per draw: an expensive shader gains 52%
 * at 1.5k, 33% at 3.5k, 9% at 6k and 6% at 13.8k (0.4 to 3 ms), flat colour loses 11 to 16% from 3.5k up
 * (0.1 ms) and 27% at 25k. Other batch budgets (512, 1024 prims), square bins of 64 and 128 and one state
 * are level or slower. Pixel shaders of at most 160 bytes stop at 2048 vertices (zpp_max_short_ps): two flat
 * colour grids 0.76 -> 0.69 ms at 3.5k vertices per draw and 1.04 -> 0.86 at 13.8k (vendor 0.71 and 0.86),
 * while 864 vertices still gain 5% from the pre-pass (A56 2026-12-23).
 * Against upstream binning, perfax 2026-11-17: fill_disc 1.12 ->
 * 0.59 ms, fill_dep 1.33 -> 0.89, geom 6.3 -> 5.0, blit 0.95 -> 0.64, zrej 1.68 -> 1.46, fill_tex 3.18 ->
 * 2.93, msaa 11.0 -> 10.1, fill_flat 0.94 -> 0.98 (the one loss).
 * The 550 row is the vendor's on the A57 (64x64 bins, 4/32 states, 512 prims per batch, 169
 * allocations; CNTL_2 with ZPP in the vendor stream, per draw here) and is on. Against
 * upstream binning, perfax 2026-11-18 (two interleaved rounds): fill_dep 1.17 -> 0.86 ms, fill_disc
 * 0.89-0.99 -> 0.61, zpass 1.05 -> 0.60-0.64 (the vendor's 0.61 with ZPP), zrej 1.61 -> 1.49,
 * fill_tex 2.64-2.74 -> 2.44, upload 3.3-3.4 -> 0.86, blit 1.04 -> 0.69, copy 1.4 -> 1.1; geometry
 * unchanged, fill_flat and pass_small about 5% slower.
 * Its ZPP is per draw (zpp_max 16384). A57 2026-12-23, off -> per draw (vendor): perfax zswap 5.55 ->
 * 0.32 ms (0.36), zpass 0.59 -> 0.32 (0.32), pass_small 3.09 -> 2.93, perfgame G-buffer 0.45 -> 0.37-0.39
 * (0.39), gdepth 1.16 -> 1.02-1.10 (1.08), deferred 0.95 -> 0.88-0.93 (0.89-0.95). The cap from two
 * occluding grids, on against off by vertices per draw: with a short shader -7% up to 13.8k, +4% at 25k and
 * -2% at 98k; with an expensive one -5% up to 13.8k and even above; flat geom +7% at 25k and +15% at 98k.
 * 1792 prims per batch gives flat grids of 55k to 1.5M vertices 25 to 34% but slows the G-buffer by up to
 * 8%, so the batch budget stays the vendor's.
 * The 950 row is the vendor's on the S26 FE (128x128 bins, 4/8 states, 512 prims per batch, 169
 * allocations; ZPP left out) and is on. Perfax 2026-11-18, three interleaved rounds: fill_tex 0.48
 * -> 0.42-0.43 ms, fill_dep 0.33 -> 0.24-0.28, fill_disc 0.24 -> 0.18, zpass 0.27 -> 0.19 (vendor
 * 0.15 with ZPP), blit 0.36 -> 0.16, upload 0.69 -> 0.22; pass_small 2.03 -> 2.13 (vendor 2.54).
 * Its ZPP is per draw (zpp_max 4096, radv_xclipse_zpp_max): perfax zpass 0.197 -> 0.118 ms (vendor
 * 0.138), geom unchanged at 0.72 (ZPP on every draw: 1.39, the vendor's 1.39), pass_small 2.13 ->
 * 2.02, zrej 0.485 -> 0.505.
 * The 960 row is its vendor's on the S26+ (128x128 bins, 4/32 states, 512 prims per batch, CNTL_2
 * with ZPP in the vendor stream, left out here as on the 540; ZPP measured neutral on the 960). On:
 * perfax at 3840x2160, 2026-11-17: zpass 1.23 -> 0.78 ms, copy 1.64 -> 1.28, fill_tex 1.87 -> 1.63,
 * fill_dep 0.94 -> 0.83, zrej 2.0 -> 1.84, geom 2.8 -> 2.57, nothing slower. OFF by default
 * (opt in with RADV_XCLIPSE_PBB=1): at 1080p it loses (RTL S26, 2026-12-08, against stock binning):
 * zpass 0.94 -> 1.28 ms (1.10 with per-draw ZPP; the vendor's own 1.20), upload 0.78 -> 0.96-1.02,
 * pass_small 1.87 -> 1.97; fill_disc, fill_dep, blit and geom unchanged, no hang in 12 processes.
 * On fill_disc the vendor disables binning (BINNING_MODE 3); RADV reads the same either way. Both
 * S26+ incidents of 2026-11-17 (a reboot during vktest/gfx_probe, a hang during the 1080p binner
 * A/B) ran builds with it on, before mid-IB preemption with register shadowing was turned off.
 * The 940 row is the vendor's on the S25 FE (64x128 bins, 4/32 states; ZPP per draw here) except for
 * the batch budget: 512 prims and 169 allocations where the vendor has 1792 and 341. With the vendor's
 * budget a full-screen mesh of 1.5M vertices per draw costs 2.16 ms against 1.34 without these settings
 * (the vendor's own driver: 3.62); with 512 it costs 1.32. Perfax 2026-11-18, one run per arm, without
 * these settings -> with them: zpass 0.48 -> 0.32 ms, fill_disc 0.53 -> 0.30, zonly 1.18 -> 1.14,
 * perfgame G-buffer 0.26 -> 0.15, gdepth 0.59 -> 0.38, deferred 0.40 -> 0.28. 512 against 1792 at other
 * mesh sizes: 25k vertices per draw 0.43 against 0.40 ms, 393k 0.84 against 0.76, 885k 1.03 against 1.30.
 * Draws with a long pixel shader do take the vendor's budget, see radv_xclipse_big_ps().
 * The 530 row is the vendor's except for the bins, 32x32 instead of a size computed from the targets
 * (64x64 or 32x64 at 4 bytes per pixel): the texture caches of its two compute units are small, and
 * the pixels of a smaller bin sample texels that are closer together. perfax 1080p, 2026-12-24, 64x64
 * -> 32x32 -> vendor: fill_tex (8 bilinear samples) 2.90 -> 2.21 -> 2.43 ms, fill_aniso 18.3 -> 15.2 ->
 * 21.1, swap 5.76 -> 4.51 -> 4.72; worst fill_disc +5%, draws and draws_state +3 to 5%, zpass +3%.
 * perfgame and the geometry axes are level. 32x16 gives 1.56 on fill_tex but costs zpass 35%, msaa and
 * draws 8% and the G-buffer 3%. The 550 keeps the vendor's 64x64: 64x32 gives fill_tex and swap 8%, takes
 * 8% on blit and changes nothing in perfgame, 32x32 costs zpass 30% (A57 2026-12-24). */
static const struct ac_xclipse_chip ac_xclipse_chips[AC_XCLIPSE_MODEL_COUNT] = {
   /*                       name       codename         titan  rt     ctxinit nopf   pacing unstable */
   [AC_XCLIPSE_NONE]    = {"none",    NULL,            false, true,  false,  false, false, false},
   [AC_XCLIPSE_920]     = {"920",     "VANGOGHLITE",   false, true,  false,  false, true,  false,
                           {64, 3, 8, 0x03ff0154, 0x00c00000, true, 0, 3000}},
   [AC_XCLIPSE_530]     = {"530",     "TITAN",         true,  false, true,   false, false, false,
                           {32, 4, 32, 0x06ff0154, 0x03e00000, true, 0, 4096}},
   [AC_XCLIPSE_940]     = {"940",     "MAGELLAN CARL", true,  true,  true,   true,  false, false,
                           {64, 4, 32, 0x01ff00a9, 0x03e00000, true, 128, 4096, 0x06ff0154}},
   [AC_XCLIPSE_540]     = {"540",     "ARIEL",         true,  false, true,   true,  false, false,
                           {32, 4, 32, 0x06ff0154, 0x03e00000, true, 64, 16384, 0, 2048}},
   /* The 950's early vsprobe timeouts and the 960's draw timeouts were mid-IB preemption with
    * register shadowing, now off on every Xclipse (see has_kernelq_reg_shadowing). The 950's BVH
    * build hang predates that and is untested since. */
   [AC_XCLIPSE_950]     = {"950",     "GALILEO",       true,  true,  true,   true,  false, false,
                           {128, 4, 8, 0x01ff00a9, 0x03e00000, true, 0, 4096}},
   [AC_XCLIPSE_960]     = {"960",     "JUNO",          true,  true,  true,   true,  false, false,
                           {128, 4, 32, 0x01ff00a9, 0x03e00000, false, 0}},
   /* The 550 is the 540 one generation on: no RT (its vendor driver exposes none), and like the
    * other TITAN-map chips no CP DMA prefetch. */
   [AC_XCLIPSE_550]     = {"550",     "TRITON",        true,  false, true,   true,  false, false,
                           {64, 4, 32, 0x01ff00a9, 0x03e00000, true, 0, 16384}},
   [AC_XCLIPSE_UNKNOWN] = {"unknown", NULL,            false, true,  false,  false, false, false},
};

const struct ac_xclipse_chip *
ac_xclipse_chip_info(const struct radeon_info *info)
{
   const unsigned m = info->xclipse_model;
   return &ac_xclipse_chips[m < AC_XCLIPSE_MODEL_COUNT ? m : AC_XCLIPSE_UNKNOWN];
}

static int xclipse_knob_int(const char *env_name, const char *prop_name, const char **src_out);

/* RADV_XCLIPSE_PBB / debug.radv_xclipse_pbb: 0 = upstream binning, 1 = the vendor's (on chips
 * whose values are known), unset = the chip row's default. */
const struct ac_xclipse_pbb *
ac_xclipse_pbb(const struct radeon_info *info)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_int("RADV_XCLIPSE_PBB", "debug.radv_xclipse_pbb", &src);
   }
   const struct ac_xclipse_pbb *pbb = &ac_xclipse_chip_info(info)->pbb;
   if (!pbb->cntl_1 || knob == 0)
      return NULL;
   return knob > 0 || pbb->on ? pbb : NULL;
}

/* RADV_XCLIPSE_DBFLUSH / debug.radv_xclipse_dbflush: flush DB with CACHE_FLUSH_AND_INV_TS (CB and DB
 * together, as the vendor does on every Xclipse) instead of FLUSH_AND_INV_DB_DATA_TS plus
 * FLUSH_AND_INV_DB_META, which the vendor never sends. Samsung's kernel (VOYAGERSW-1566, MGFX1-3):
 * "DB has a limitation to handle concurrent z flush & request ... the problem disappears with
 * removal of DB flush cache". Default: on for the 530 (MGFX1), whose rendering broke in games when
 * t8 turned it off (2026-11-10), off elsewhere since 2026-11-09. 0 = off, 1 = on, on any Xclipse. */
bool
ac_xclipse_full_db_flush(const struct radeon_info *info)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_int("RADV_XCLIPSE_DBFLUSH", "debug.radv_xclipse_dbflush", &src);
   }
   if (info->xclipse_model == AC_XCLIPSE_NONE || knob == 0)
      return false;
   return knob > 0 || info->xclipse_model == AC_XCLIPSE_530;
}

/* RADV_XCLIPSE_MESH / debug.radv_xclipse_mesh: VK_EXT_mesh_shader, on by default; 0 hides it on
 * any Xclipse. Measured on the 920 with probe/gfx/mshp (radv-xclipse issue 23 reports the same on
 * the 940): direct mesh draws render; DISPATCH_MESH_INDIRECT_MULTI hangs the GPU with a draw count
 * of 1, as does the indirect count form with a count of 1 or 0; every draw with a task shader has
 * its submission refused by the kernel (EINVAL, no gang submit in sgpu, DRM 3.40). The vendor
 * driver exposes no mesh shaders on any Xclipse. */
bool
ac_xclipse_mesh_shaders(const struct radeon_info *info)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_int("RADV_XCLIPSE_MESH", "debug.radv_xclipse_mesh", &src);
   }
   if (info->xclipse_model == AC_XCLIPSE_NONE)
      return true;
   return knob != 0;
}

/* RADV_XCLIPSE_FMASK / debug.radv_xclipse_fmask: MSAA colour compressed with FMASK + CMASK, as the
 * vendor does (CB_COLOR0_INFO COMPRESSION, FMASK/CMASK bases at TITAN 0x31c/0x31d, ATTRIB 0x12),
 * shader reads through the FMASK T# with Xclipse's FMASK formats 96/97. 4x MSAA 1080p (perfax):
 * 960 1.70 -> 0.91 ms (vendor 0.85), 920 3.88 -> 1.90 ms (vendor 1.80); gfx_probe 19/19 and vktest
 * unchanged on both (2026-11-17). 940 (two S24 units): 3.16-3.35 -> 1.28-1.30 ms (vendor 1.19-1.23),
 * gfx_probe 19/19, vktest 25/0, MSAA edge resolves bit-exact with the vendor at 2x/4x. 530 (RTL A55):
 * 14.07 -> 6.28 ms (vendor 5.63), mse exact. 550 (RTL A57): 9.8-10.3 -> 4.43-4.45 ms (vendor 4.11),
 * mse 2x/4x hashes = vendor. 950 (RTL S26 FE): 3.03-3.10 -> 0.89-0.90 ms (vendor 0.98), mse = vendor.
 * 540 (RTL Tab S10 FE+, 2026-12-23): 9.7-9.9 -> 4.1-5.7 ms (vendor 4.3-4.6).
 * On by default on every chip but the unknown ones; 1 forces it on, 0 off, on any Xclipse. 8x stays hidden:
 * the CB and texture unit disagree on the 8x 64KB_R_X layout with or without FMASK. */
bool
ac_xclipse_fmask(const struct radeon_info *info)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_int("RADV_XCLIPSE_FMASK", "debug.radv_xclipse_fmask", &src);
   }
   if (info->xclipse_model == AC_XCLIPSE_NONE || knob == 0)
      return false;
   return knob > 0 || info->xclipse_model == AC_XCLIPSE_530 || info->xclipse_model == AC_XCLIPSE_540 ||
          info->xclipse_model == AC_XCLIPSE_550 || info->xclipse_model == AC_XCLIPSE_920 ||
          info->xclipse_model == AC_XCLIPSE_940 ||
          info->xclipse_model == AC_XCLIPSE_950 ||
          info->xclipse_model == AC_XCLIPSE_960;
}

/* RADV_XCLIPSE_SYNC263 / debug.radv_xclipse_sync263: emit barriers the Mesa 26.3 way on Xclipse
 * (ac_barrier_state::xclipse_legacy_sync). On by default on every Xclipse; 0 = upstream 27.0. */
bool
ac_xclipse_legacy_sync(const struct radeon_info *info)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_int("RADV_XCLIPSE_SYNC263", "debug.radv_xclipse_sync263", &src);
   }
   return info->xclipse_model != AC_XCLIPSE_NONE && knob != 0;
}

/* RADV_XCLIPSE_SPI11 / debug.radv_xclipse_spi11: program the SPI wave launch registers as the
 * vendor does. A bit mask, default 3, 0 = the values used before.
 *
 * Bit 0 (AC_XCLIPSE_SPI11_GS_RSRC4), chips with the 530's register map: program
 * SPI_SHADER_PGM_RSRC3_GS and RSRC4_GS at all. Before, their per-pipeline writes were suppressed
 * (at GFX10.3's offsets they hit the shader address) and stayed suppressed once the kernel's SH map
 * could place them (0x08a, 0x08b). RADV never wrote either one: both kept whatever the last vendor
 * context left there, or their reset value of 0 after the GPU lost power.
 * From MGFX1 on, SPI_SHADER_PGM_RSRC4_GS has the GFX11 layout. CU_EN is bit 0 alone, and bits 14 and 15 are
 * PH_THROTTLE_EN and SPI_THROTTLE_EN (Samsung's gc_10_4_0_sh_mask_m1.h and _m2.h; the 920's header
 * still has CU_EN in bits 0-15). The GFX10.3 value CU_EN(0xffff) therefore turned both GS wave
 * throttles on for every NGG pipeline. The vendor writes 0 in those 16 bits on the 530
 * (0x82000000, 0x84800000 against 0x0200ffff, 0x0280ffff on the 920) and its Rsrc4GsThrottleEn
 * setting defaults to 0.
 *
 * Bit 1 (AC_XCLIPSE_SPI11_PS_LDS_GROUP), every Xclipse: SPI_SHADER_PGM_RSRC3_PS.LDS_GROUP_SIZE = 1.
 * The vendor writes 0x0040ffff on the 920 and on the 530, and upstream does the same on GFX11,
 * whose pixel shaders these chips run. */
unsigned
ac_xclipse_spi11(const struct radeon_info *info)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_int("RADV_XCLIPSE_SPI11", "debug.radv_xclipse_spi11", &src);
   }
   if (info->xclipse_model == AC_XCLIPSE_NONE)
      return 0;

   unsigned mask = knob < 0 ? 3 : (unsigned)knob;
   if (!ac_xclipse_chip_info(info)->titan_regmap)
      mask &= ~AC_XCLIPSE_SPI11_GS_RSRC4;
   return mask;
}

/* Like xclipse_knob_int but accepts 0x-prefixed hex, for register-shaped values. -1 = unset. */
static int
xclipse_knob_hex(const char *env_name, const char *prop_name, const char **src_out)
{
   const char *e = getenv(env_name);
   char v[92] = {0};
   const char *t = NULL;

   if (e && e[0]) {
      t = e;
      *src_out = "env";
   }
#ifdef __ANDROID__
   if (!t && __system_property_get(prop_name, v) > 0 && v[0]) {
      t = v;
      *src_out = "prop";
   }
#endif
   if (t) {
      char *end = NULL;
      long l = strtol(t, &end, 0);
      if (end && end != t && *end == 0)
         return (int)l;
   }
   *src_out = "default";
   return -1;
}

/* RADV_XCLIPSE_GS_CU / debug.radv_xclipse_gs_cu: CU_EN for SPI_SHADER_PGM_RSRC3_GS (hex), used with
 * ac_xclipse_spi11 bit 0 to measure whether the chip honours the mask. -1 = unset. */
/* RADV_XCLIPSE_TFQ / debug.radv_xclipse_tfq: the vendor's texture filter optimisations, on by
 * default on every Xclipse. 0 = exact trilinear and anisotropic filtering on every texture. Returns
 * the sampler bits: PERF_MIP in [3:0], 0x10 = the AMD anisotropic threshold and bias. Values above 1
 * are taken as those bits, for measurements. */
unsigned
ac_xclipse_texture_filter_opt(void)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_int("RADV_XCLIPSE_TFQ", "debug.radv_xclipse_tfq", &src);
   }
   return knob < 0 || knob == 1 ? 0x1f : (unsigned)knob & 0x1f;
}

/* RADV_XCLIPSE_FILTER3D / debug.radv_xclipse_filter3d: filter single-level 3D textures of the
 * formats the texture unit samples as nearest in the shader (radv_nir_lower_xclipse_filter.c).
 * On by default; 0 = hardware sampling only. Read once per process. */
bool
ac_xclipse_filter3d(void)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_int("RADV_XCLIPSE_FILTER3D", "debug.radv_xclipse_filter3d", &src);
   }
   return knob != 0;
}

/* RADV_XCLIPSE_FILTER16 / debug.radv_xclipse_filter16: filter 1D, 2D and cube textures with 16-bit
 * UNORM/SNORM channels, which the texture unit samples as nearest, in the shader
 * (radv_nir_lower_descriptors.c). Off by default, 1 = on: the format is only known at run time, so every
 * shader that samples pays for it. On 59 game shaders it added 31% instructions to those with the min/max
 * emulation and 85% to those without, and 40% compile time. Read once per process. */
bool
ac_xclipse_filter16(void)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_int("RADV_XCLIPSE_FILTER16", "debug.radv_xclipse_filter16", &src);
   }
   return knob > 0;
}

unsigned
ac_xclipse_kill(void)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_hex("RADV_XCLIPSE_KILL", "debug.radv_xclipse_kill", &src);
   }
   return knob < 0 ? 0 : (unsigned)knob;
}

int
ac_xclipse_gs_cu_en(void)
{
   static int knob = -2;
   if (knob == -2) {
      const char *src;
      knob = xclipse_knob_hex("RADV_XCLIPSE_GS_CU", "debug.radv_xclipse_gs_cu", &src);
   }
   return knob;
}

/* Env var (only if non-empty and numeric), else Android property. -1 = not set anywhere.
 * An empty env var must not mask the property. */
static int
xclipse_knob_int(const char *env_name, const char *prop_name, const char **src_out)
{
   const char *e = getenv(env_name);

   if (e && e[0]) {
      char *end = NULL;
      long l = strtol(e, &end, 10);
      if (end && end != e && *end == 0) {
         *src_out = "env";
         return (int)l;
      }
   }
#ifdef __ANDROID__
   {
      char v[92] = {0};
      if (__system_property_get(prop_name, v) > 0 && v[0]) {
         *src_out = "prop";
         return atoi(v);
      }
   }
#endif
   *src_out = "default";
   return -1;
}

static enum ac_xclipse_model
ac_model_from_chip_rev(uint32_t chip_rev)
{
   if (AC_MGFX_GEN(chip_rev) == 0 && AC_MGFX_MOD(chip_rev) == 0x60)
      return AC_XCLIPSE_920;
   if (AC_MGFX_GEN(chip_rev) == 1 && AC_MGFX_MOD(chip_rev) == 0x30)
      return AC_XCLIPSE_530;
   if (AC_MGFX_GEN(chip_rev) == 2 && AC_MGFX_MOD(chip_rev) == 0x60)
      return AC_XCLIPSE_940;
   if (AC_MGFX_GEN(chip_rev) == 2 && AC_MGFX_MOD(chip_rev) == 0x30)
      return AC_XCLIPSE_540;
   if (AC_MGFX_GEN(chip_rev) == 3 && AC_MGFX_MOD(chip_rev) == 0x60)
      return AC_XCLIPSE_950;
   if (AC_MGFX_GEN(chip_rev) == 3 && AC_MGFX_MOD(chip_rev) == 0x30)
      return AC_XCLIPSE_550;
   if (AC_MGFX_GEN(chip_rev) == 4 && AC_MGFX_MOD(chip_rev) == 0x60)
      return AC_XCLIPSE_960;
   return AC_XCLIPSE_UNKNOWN;
}

static enum ac_xclipse_model
ac_detect_xclipse_model(uint32_t device_id, uint32_t chip_rev)
{
   enum ac_xclipse_model from_rev, model;
   const char *src = "chip_rev";
   char soc[92] = {0};

   if (device_id != 0x73a0)
      return AC_XCLIPSE_NONE;

   from_rev = ac_model_from_chip_rev(chip_rev);
   model = from_rev;

#ifdef __ANDROID__
   if (__system_property_get("ro.soc.model", soc) > 0 && soc[0])
      src = "ro.soc.model";
#endif

   if (soc[0]) {
      enum ac_xclipse_model from_soc = AC_XCLIPSE_UNKNOWN;
      if (!strcmp(soc, "s5e9925") || !strcmp(soc, "s5e9935"))
         from_soc = AC_XCLIPSE_920;
      else if (!strcmp(soc, "s5e8845"))
         from_soc = AC_XCLIPSE_530;
      else if (!strcmp(soc, "s5e9945"))
         from_soc = AC_XCLIPSE_940;
      else if (!strcmp(soc, "s5e8855"))
         from_soc = AC_XCLIPSE_540;
      else if (!strcmp(soc, "s5e9955"))
         from_soc = AC_XCLIPSE_950;
      else if (!strcmp(soc, "s5e9965"))
         from_soc = AC_XCLIPSE_960;
      else if (!strcmp(soc, "s5e8865"))
         from_soc = AC_XCLIPSE_550;

      if (from_soc != AC_XCLIPSE_UNKNOWN && from_rev != AC_XCLIPSE_UNKNOWN &&
          from_soc != from_rev) {
         RADV_LOGI("[XCLIPSE] MISMATCH: %s says model %d but chip_rev 0x%08x says %d --"
                   " trusting chip_rev", soc, from_soc, chip_rev, from_rev);
      } else if (from_soc != AC_XCLIPSE_UNKNOWN) {
         model = from_soc;
      }
   }

   RADV_LOGI("[XCLIPSE] model=%s (%s) soc='%s' (from %s) chip_rev=0x%08x gen=%u mod=0x%02x",
             ac_xclipse_chips[model].name,
             ac_xclipse_chips[model].codename ? ac_xclipse_chips[model].codename : "-",
             soc[0] ? soc : "?", src, chip_rev,
             AC_MGFX_GEN(chip_rev), AC_MGFX_MOD(chip_rev));
   return model;
}

#define AMDGPU_MI100_RANGE       0x32, 0x3C
#define AMDGPU_MI200_RANGE       0x3C, 0x46
#define AMDGPU_GFX940_RANGE      0x46, 0xFF

#define ASICREV_IS_MI100(r)      ASICREV_IS(r, MI100)
#define ASICREV_IS_MI200(r)      ASICREV_IS(r, MI200)
#define ASICREV_IS_GFX940(r)     ASICREV_IS(r, GFX940)

#ifdef _WIN32
static int drmGetCap(int fd, uint64_t capability, uint64_t *value)
{
   return -EINVAL;
}
static void drmFreeDevice(drmDevicePtr *device)
{
}
static int drmGetDevice2(int fd, uint32_t flags, drmDevicePtr *device)
{
   return -ENODEV;
}
static intptr_t readlink(const char *path, char *buf, size_t bufsiz)
{
   return -1;
}
static char *
drmGetFormatModifierName(uint64_t modifier)
{
   return NULL;
}
#else
#include <xf86drm.h>
#include <unistd.h>
#endif

#define CIK_TILE_MODE_COLOR_2D 14

static bool has_modifiers(int fd)
{
   uint64_t value;
   if (drmGetCap(fd, DRM_CAP_ADDFB2_MODIFIERS, &value))
      return false;
   return value ? true : false;
}

static uint64_t fix_vram_size(uint64_t size)
{
   /* The VRAM size is underreported, so we need to fix it, because
    * it's used to compute the number of memory modules for harvesting.
    */
   return align64(size, 256 * 1024 * 1024);
}

static void set_custom_cu_en_mask(struct radeon_info *info)
{
   info->spi_cu_en = ~0;

   const char *cu_env_var = os_get_option("AMD_CU_MASK");
   if (!cu_env_var)
      return;

   int size = strlen(cu_env_var);
   char *str = alloca(size + 1);
   memset(str, 0, size + 1);

   size = 0;

   /* Strip whitespace. */
   for (unsigned src = 0; cu_env_var[src]; src++) {
      if (cu_env_var[src] != ' ' && cu_env_var[src] != '\t' &&
          cu_env_var[src] != '\n' && cu_env_var[src] != '\r') {
         str[size++] = cu_env_var[src];
      }
   }

   /* The following syntax is used, all whitespace is ignored:
    *   ID = [0-9][0-9]*                         ex. base 10 numbers
    *   ID_list = (ID | ID-ID)[, (ID | ID-ID)]*  ex. 0,2-4,7
    *   CU_list = 0x[0-F]* | ID_list             ex. 0x337F OR 0,2-4,7
    *   AMD_CU_MASK = CU_list
    *
    * It's a CU mask within a shader array. It's applied to all shader arrays.
    */
   bool is_good_form = true;
   uint32_t spi_cu_en = 0;

   if (size > 2 && str[0] == '0' && (str[1] == 'x' || str[1] == 'X')) {
      str += 2;
      size -= 2;

      for (unsigned i = 0; i < size; i++)
         is_good_form &= isxdigit(str[i]) != 0;

      if (!is_good_form) {
         fprintf(stderr, "amd: invalid AMD_CU_MASK: ill-formed hex value\n");
      } else {
         spi_cu_en = strtol(str, NULL, 16);
      }
   } else {
      /* Parse ID_list. */
      long first = 0, last = -1;

      if (!isdigit(*str)) {
         is_good_form = false;
      } else {
         while (*str) {
            bool comma = false;

            if (isdigit(*str)) {
               first = last = strtol(str, &str, 10);
            } else if (*str == '-') {
               str++;
               /* Parse a digit after a dash. */
               if (isdigit(*str)) {
                  last = strtol(str, &str, 10);
               } else {
                  fprintf(stderr, "amd: invalid AMD_CU_MASK: expected a digit after -\n");
                  is_good_form = false;
                  break;
               }
            } else if (*str == ',') {
               comma = true;
               str++;
               if (!isdigit(*str)) {
                  fprintf(stderr, "amd: invalid AMD_CU_MASK: expected a digit after ,\n");
                  is_good_form = false;
                  break;
               }
            }

            if (comma || !*str) {
               if (first > last) {
                  fprintf(stderr, "amd: invalid AMD_CU_MASK: range not increasing (%li, %li)\n", first, last);
                  is_good_form = false;
                  break;
               }
               if (last > 31) {
                  fprintf(stderr, "amd: invalid AMD_CU_MASK: index too large (%li)\n", last);
                  is_good_form = false;
                  break;
               }

               spi_cu_en |= BITFIELD_RANGE(first, last - first + 1);
               last = -1;
            }
         }
      }
   }

   /* The mask is parsed. Now assign bits to CUs. */
   if (is_good_form) {
      bool error = false;

      /* Clear bits that have no effect. */
      spi_cu_en &= BITFIELD_MASK(info->max_good_cu_per_sa);

      if (!spi_cu_en) {
         fprintf(stderr, "amd: invalid AMD_CU_MASK: at least 1 CU in each SA must be enabled\n");
         error = true;
      }

      if (info->has_graphics) {
         uint32_t min_full_cu_mask = BITFIELD_MASK(info->min_good_cu_per_sa);

         /* The hw ignores all non-compute CU masks if any of them is 0. Disallow that. */
         if ((spi_cu_en & min_full_cu_mask) == 0) {
            fprintf(stderr, "amd: invalid AMD_CU_MASK: at least 1 CU from 0x%x per SA must be "
                            "enabled (SPI limitation)\n", min_full_cu_mask);
            error = true;
         }

         /* We usually disable 1 or 2 CUs for VS and GS, which means at last 1 other CU
          * must be enabled.
          */
         uint32_t cu_mask_ge, unused;
         ac_compute_late_alloc(info, false, false, false, &unused, &cu_mask_ge);
         cu_mask_ge &= min_full_cu_mask;

         if ((spi_cu_en & cu_mask_ge) == 0) {
            fprintf(stderr, "amd: invalid AMD_CU_MASK: at least 1 CU from 0x%x per SA must be "
                            "enabled (late alloc constraint for GE)\n", cu_mask_ge);
            error = true;
         }

         if ((min_full_cu_mask & spi_cu_en & ~cu_mask_ge) == 0) {
            fprintf(stderr, "amd: invalid AMD_CU_MASK: at least 1 CU from 0x%x per SA must be "
                            "enabled (late alloc constraint for PS)\n",
                    min_full_cu_mask & ~cu_mask_ge);
            error = true;
         }
      }

      if (!error) {
         info->spi_cu_en = spi_cu_en;
         info->spi_cu_en_has_effect = spi_cu_en & BITFIELD_MASK(info->max_good_cu_per_sa);
      }
   }
}

static bool handle_env_var_force_family(struct radeon_info *info)
{
   const char *family = debug_get_option("AMD_FORCE_FAMILY", NULL);

   if (family) {
      /* Report AMD_FORCE_FAMILY as deprecated for one or two release cycles. */
      fprintf(stderr, "AMD_FORCE_FAMILY=<family> has been removed. Please use AMDGPU drm-shim now.\n");
      return false;
   }

   return true;
}

void
ac_fill_compiler_info(struct radeon_info *info, const struct drm_amdgpu_info_device *device_info,
                      bool compat_mode)
{
   /* We use ac_compiler_info for shader cache keys, so make sure there is no padding. */
   STATIC_ASSERT(sizeof(enum amd_gfx_level) == 4);
   /* Upstream is 60; we add desc_gfx_level and scratch_wavesize_granularity (4 bytes each). This
    * struct is a shader-cache key and must stay padding-free. */
   STATIC_ASSERT(sizeof(struct ac_compiler_info) == 68);

   struct ac_compiler_info *out = &info->compiler_info;

   out->gfx_level = info->gfx_level;
   out->desc_gfx_level = info->desc_gfx_level;

   if (info->gfx_level >= GFX10_3)
      out->max_waves_per_simd = 16;
   else if (info->gfx_level == GFX10)
      out->max_waves_per_simd = 20;
   else if (info->family >= CHIP_POLARIS10 && info->family <= CHIP_VEGAM)
      out->max_waves_per_simd = 8;
   else
      out->max_waves_per_simd = 10;

   if (info->gfx_level >= GFX10) {
      out->num_physical_sgprs_per_simd = 108 * out->max_waves_per_simd;
      out->min_sgpr_alloc = 108;
      out->max_sgpr_alloc = 108; /* includes VCC, which can be treated as s[106-107] on GFX10+ */
      out->sgpr_alloc_granularity = 108;
   } else if (info->family == CHIP_TONGA || info->family == CHIP_ICELAND) {
      /* SGPRInitBug: Due to a HW bug, we always have to allocate the same amount of SGPRs. */
      out->num_physical_sgprs_per_simd = 800;
      out->min_sgpr_alloc = 96;
      out->max_sgpr_alloc = 96;
      out->sgpr_alloc_granularity = 96;
   } else if (info->gfx_level >= GFX8) {
      out->num_physical_sgprs_per_simd = 800;
      out->min_sgpr_alloc = 16;
      out->max_sgpr_alloc = 102;
      out->sgpr_alloc_granularity = 16;
   } else {
      out->num_physical_sgprs_per_simd = 512;
      out->min_sgpr_alloc = 8;
      out->max_sgpr_alloc = 104;
      out->sgpr_alloc_granularity = 8;
   }

   if (device_info && device_info->num_shader_visible_vgprs) {
      /* The Gfx10 VGPR count is in Wave32, so divide it by 2 for Wave64.
       * Gfx6-9 numbers are in Wave64. CDNA also includes Accumulation VGPRs.
       */
      if (info->gfx_level >= GFX10 || (info->gfx_level == GFX9 && info->family >= CHIP_MI100))
         out->num_physical_wave64_vgprs_per_simd = device_info->num_shader_visible_vgprs / 2;
      else
         out->num_physical_wave64_vgprs_per_simd = device_info->num_shader_visible_vgprs;
   } else {
      if (info->family == CHIP_NAVI31 || info->family == CHIP_NAVI32 ||
          info->family == CHIP_STRIX_HALO || info->gfx_level == GFX12) {
         out->num_physical_wave64_vgprs_per_simd = 768;
      } else if (info->gfx_level >= GFX10) {
         out->num_physical_wave64_vgprs_per_simd = 512;
      } else {
         out->num_physical_wave64_vgprs_per_simd = 256;
      }
   }
   if (info->gfx_level >= GFX10_3) {
      out->wave64_vgpr_alloc_granularity = out->num_physical_wave64_vgprs_per_simd / 64;
      out->wave64_vgpr_encode_granularity = 4;
   } else if (info->gfx_level == GFX9 && info->family >= CHIP_MI200) {
      out->wave64_vgpr_alloc_granularity = 8;
      out->wave64_vgpr_encode_granularity = 8;
   } else {
      out->wave64_vgpr_alloc_granularity = 4;
      out->wave64_vgpr_encode_granularity = 4;
   }
   out->min_wave64_vgpr_alloc = out->wave64_vgpr_alloc_granularity;

   /* A property of the registers, not of the ISA: Xclipse counts in 1024 bytes. */
   out->scratch_wavesize_granularity = info->gfx_level >= GFX11 ? 256 : 1024;
   out->max_vgpr_alloc = 256;

   out->num_simd_per_compute_unit = info->gfx_level >= GFX10 ? 2 : 4;

   /* LDS is 64KB per CU (4 SIMDs on GFX6-9, which is 16KB per SIMD).
    *
    * GFX10+: LDS is 128KB in WGP mode, but a workgroup can only use up to 64KB.
    * GFX7+:  Workgroups can use up to 64KB.
    * GFX6:   There is 64KB LDS per CU, but a workgroup can only use up to 32KB.
    */
   out->lds_size_per_workgroup = info->gfx_level >= GFX7 ? 64 * 1024 : 32 * 1024;

   out->hs_offchip_workgroup_dw_size = info->hs_offchip_workgroup_dw_size;

   /* Flags */
   out->has_lds_bank_count_16 = info->family == CHIP_KABINI || info->family == CHIP_STONEY;
   out->has_sram_ecc_enabled = info->family == CHIP_VEGA20 || info->family == CHIP_MI100 ||
                               info->family == CHIP_MI200 || info->family == CHIP_GFX940;
   out->has_point_sample_accel = info->family == CHIP_STRIX1 || info->family == CHIP_STRIX_HALO ||
                                 info->family == CHIP_KRACKAN1 || info->gfx_level == GFX11_7;
   out->has_fast_fma32 = info->gfx_level >= GFX9 || info->family == CHIP_TAHITI ||
                         info->family == CHIP_HAWAII || info->family == CHIP_CARRIZO;
   out->has_fma_mix = info->gfx_level >= GFX10 || info->family == CHIP_VEGA12 ||
                      info->family == CHIP_VEGA20 || info->family == CHIP_MI100 ||
                      info->family == CHIP_MI200 || info->family == CHIP_GFX940;
   out->has_mad32 =
      info->gfx_level == GFX9 ? info->family <= CHIP_MI200 : info->gfx_level < GFX10_3;
   out->has_packed_math_16bit = info->gfx_level >= GFX9;
   /* The 960 issues v_pk_* 16-bit math at well under half the rate of the scalar 16-bit and 32-bit
    * forms: perfax fill_fma_h (an f16vec4 FMA chain) 0.89 ms packed, 0.74 ms scalar, 0.68 ms for
    * the same chain in fp32 (RTL S26, 2026-12-08). Its vendor compiles the chain to scalar true16
    * v_fma_f16 / v_mul_f16 (VK_AMD_shader_info, asic MGFX4) at 0.66 ms.
    * RADV_XCLIPSE_PK16 / debug.radv_xclipse_pk16: 0 = scalar on any Xclipse, 1 = packed. */
   {
      const char *src;
      const int pk16 = xclipse_knob_int("RADV_XCLIPSE_PK16", "debug.radv_xclipse_pk16", &src);
      out->scalar_16bit_alu = info->xclipse_model != AC_XCLIPSE_NONE &&
                              (pk16 >= 0 ? pk16 == 0 : info->xclipse_model == AC_XCLIPSE_960);
   }
   out->has_accelerated_dot_product =
      info->family == CHIP_VEGA20 ||
      (info->family >= CHIP_MI100 && info->family != CHIP_NAVI10 && info->family != CHIP_GFX1013);
   /* GFX1013 is GFX10 plus ray tracing instructions */
   out->has_image_bvh_intersect_ray = info->gfx_level >= GFX10_3 || info->family == CHIP_GFX1013;
   /* Xclipse chips without ray tracing hardware (530, 540): no BVH instructions, no RT extensions. */
   if (!ac_xclipse_chip_info(info)->has_rt)
      out->has_image_bvh_intersect_ray = false;

   /* On newer chips, it is not necessary for NGG shaders to request
    * the allocation of GS space in passthrough mode, when they set
    * PRIMGEN_PASSTHRU_NO_MSG.
    */
   out->has_ngg_passthru_no_msg = info->family >= CHIP_NAVI23;

   /* The Xclipse 920 reports GFX10_3 but its SPI passes local invocation IDs the GFX11 way: packed
    * in one VGPR (x = bits 0-9, y = 10-19, z = 20-29). Without this every 2D/3D-workgroup compute
    * shader reads garbage IDs.
    */
   out->local_invocation_ids_packed =
      info->gfx_level >= GFX11 || info->gfx11_shader_core ||
      (!info->has_graphics && info->family >= CHIP_MI200);
   out->has_fmask = info->gfx_level <= GFX10_3;

   out->has_3d_cube_border_color_mipmap = info->has_graphics || info->family == CHIP_MI100;

   out->conformant_trunc_coord = device_info &&
                                 device_info->ids_flags & AMDGPU_IDS_FLAGS_CONFORMANT_TRUNC_COORD;
   /* The 530's kernel sets CONFORMANT_TRUNC_COORD, but its TA does not round the array layer
    * to nearest-even as that mode promises: every array-texture CTS case failed (2d_array
    * filtering 0/12 even with nearest, texture_functions *array* 51 fails). Xclipse takes the
    * legacy path on every model (the 920's kernel already reports 0): the shader rounds the
    * layer, and only nearest-only samplers set TRUNC_COORD, as the vendor does.
    */
   if (info->xclipse_model != AC_XCLIPSE_NONE)
      out->conformant_trunc_coord = false;

   out->has_attr_ring = info->gfx_level >= GFX11;

   /* When distributed tessellation is unsupported, switch between SEs
    * at a higher frequency to manually balance the workload between SEs.
    */
   out->smaller_tcs_workgroups = !info->has_distributed_tess && info->max_se > 1;

   out->has_gfx6_mrt_export_bug =
      info->family == CHIP_TAHITI || info->family == CHIP_PITCAIRN || info->family == CHIP_VERDE;

   /* Load balance per watt (LBPW) monitors HW utilization to determine
    * if the HW can handle the workload with fewer CUs enabled.
    * The SPI_LB_CU_MASK register directs the SPI to stop launching
    * waves to a CU so it will be clock-gated. Due to a bug, SPI applies
    * the clock-gate immediately, which causes pending LS/HS/CS waves on
    * that CU to never be launched. (A microcode fix exists for CS.)
    *
    * The workaround is to limit each LS/HS threadgroup to a single wavefront.
    * The kernel only enables LBPW on SI when VRAM is DDR3, that's when we
    * need the workaround.
    */
   out->has_lbpw_tcs_wg_bug = info->gfx_level == GFX6 && info->vram_type == AMDGPU_VRAM_TYPE_DDR3;

   out->has_vtx_format_alpha_adjust_bug = info->gfx_level <= GFX8 && info->family != CHIP_STONEY;

   /* On GFX6-7, SMEM instructions access memory when num_records == 0 or offset >= num_records,
    * which causes VM faults when reading a page that isn't mapped. To prevent the VM faults:
    * - Use a mapped VA instead of zeroes for null descriptors
    * - Make sure the offset stays within mapped VA ranges
    */
   out->has_smem_oob_access_bug = info->gfx_level <= GFX7;

   /* Whether chips are affected by the image load/sample/gather hw bug when
    * DCC is enabled (ie. WRITE_COMPRESS_ENABLE should be 0).
    */
   out->has_image_load_dcc_bug =
      info->family == CHIP_NAVI23 || info->family == CHIP_VANGOGH || info->family == CHIP_REMBRANDT;

   out->has_ls_vgpr_init_bug = info->family == CHIP_VEGA10 || info->family == CHIP_RAVEN;

   /* On GFX6 and GFX7 except Hawaii, the CB doesn't clamp outputs
    * to the range supported by the type if a channel has less
    * than 16 bits and the export format is 16_ABGR.
    * See waCbNoLt16BitIntClamp in PAL.
    */
   out->has_cb_lt16bit_int_clamp_bug = info->gfx_level <= GFX7 && info->family != CHIP_HAWAII;

   out->has_vrs_frag_pos_z_bug =
      info->family == CHIP_NAVI21 || info->family == CHIP_NAVI22 || info->family == CHIP_VANGOGH;

   /* Some GFX10 chips can hang when NGG exports zero vertices and primitives.
    * The workaround is to always export a single degenerate triangle.
    */
   out->has_ngg_fully_culled_bug = info->gfx_level == GFX10;

   /* The hw starts culling after all exports are finished,
    * not when all waves in an NGG workgroup are finished,
    * and if all primitives are culled, the hw deallocates the attribute ring
    * for the NGG workgroup and reuses it for next one while the previous NGG
    * workgroup might still be issuing attribute stores.
    * When there are 2 NGG workgroups in the system with the same attribute ring address,
    * attributes may be corrupted.
    * The workaround is to issue and wait for attribute stores before the last export.
    */
   out->has_attr_ring_wait_bug = info->gfx_level >= GFX11 && info->gfx_level < GFX12;

   out->has_primid_instancing_bug = info->gfx_level == GFX6 && info->max_se == 1;

   /* HW bug workaround when CS threadgroups > 256 threads and async compute
    * isn't used, i.e. only one compute job can run at a time.  If async
    * compute is possible, the threadgroup size must be limited to 256 threads
    * on all queues to avoid the bug.
    * Only GFX6 and certain GFX7 chips are affected.
    */
   out->has_cs_regalloc_hang_bug = info->gfx_level == GFX6 ||
                                   info->family == CHIP_BONAIRE ||
                                   info->family == CHIP_KABINI;

   /* On GFX6-8, SMEM loads on a NULL PRT page return garbage instead of zero.
    * On GFX10-12, SMEM loads on a NULL PRT page throws a VM fault and hangs the GPU.
    *
    * Only GFX9 works as expected.
    */
   out->has_smem_with_null_prt_bug = info->gfx_level <= GFX12 && info->gfx_level != GFX9 && info->family != CHIP_GFX1156;

   if (compat_mode && info->family == CHIP_REMBRANDT) {
      out->has_ngg_passthru_no_msg = false;
      out->has_vrs_frag_pos_z_bug = true;
   }

   /* GFX11 dropped RESOURCE_LEVEL, and the Xclipse texture unit is GFX11. */
   out->has_desc_resource_level = ((info->gfx_level >= GFX10 && info->gfx_level < GFX11) ||
                                   info->family == CHIP_GFX1156) &&
                                  !info->gfx11_shader_core;
}

void
ac_fill_tiling_info(struct radeon_info *info, const struct amdgpu_gpu_info *amdinfo)
{
   info->mc_arb_ramcfg = amdinfo->mc_arb_ramcfg;
   info->gb_addr_config = amdinfo->gb_addr_cfg;

   /* GB_ADDR_CONFIG override (RADV_XCLIPSE_GBCFG / debug.radv_xclipse_gbcfg, decimal or 0x hex).
    * Samsung reports 0x142 (4 pipes, 2 packers) on every Xclipse, but the 530 has one TCC block and
    * one RB. */
   {
      const char *src = "default";
      int want = xclipse_knob_hex("RADV_XCLIPSE_GBCFG", "debug.radv_xclipse_gbcfg", &src);
      if (want >= 0) {
         RADV_LOGI("[XCLIPSE] gbcfg override 0x%08x -> 0x%08x (from %s)",
                   info->gb_addr_config, (unsigned)want, src);
         info->gb_addr_config = (uint32_t)want;
      }
   }
   if (info->gfx_level >= GFX9) {
      if (!info->has_graphics && info->family >= CHIP_GFX940)
         info->gb_addr_config = 0;

      info->num_tile_pipes = 1 << G_0098F8_NUM_PIPES(info->gb_addr_config);
      assert((256 << G_0098F8_PIPE_INTERLEAVE_SIZE_GFX9(info->gb_addr_config)) ==
             AMD_MEMCHANNEL_INTERLEAVE_BYTES);
   } else {
      unsigned pipe_config = G_009910_PIPE_CONFIG(amdinfo->gb_tile_mode[CIK_TILE_MODE_COLOR_2D]);
      info->num_tile_pipes = ac_pipe_config_to_num_pipes(pipe_config);
      assert((256 << G_0098F8_PIPE_INTERLEAVE_SIZE_GFX6(info->gb_addr_config)) ==
             AMD_MEMCHANNEL_INTERLEAVE_BYTES);
   }

   memcpy(info->si_tile_mode_array, amdinfo->gb_tile_mode, sizeof(amdinfo->gb_tile_mode));

   memcpy(info->cik_macrotile_mode_array, amdinfo->gb_macro_tile_mode,
          sizeof(amdinfo->gb_macro_tile_mode));
}

static const uint32_t ac_ip_type_dw_padding_minus_1[AMD_NUM_IP_TYPES] = {
    [AMD_IP_GFX]      = 0x7,
    [AMD_IP_COMPUTE]  = 0x7,
    [AMD_IP_SDMA]     = 0xf,
    [AMD_IP_UVD]      = 0xf,
    [AMD_IP_VCE]      = 0x3f,
    [AMD_IP_UVD_ENC]  = 0x3f,
    [AMD_IP_VCN_DEC]  = 0xf,
    [AMD_IP_VCN_ENC]  = 0x3f,
    [AMD_IP_VCN_JPEG] = 0xf,
    [AMD_IP_VPE]      = 0xf,
};

bool
ac_fill_hw_ip_info(struct radeon_info *info, const struct drm_amdgpu_info_device *device_info,
                   unsigned ip_type, const struct drm_amdgpu_info_hw_ip *ip_info)
{
   if (info->userq_ip_mask & BITFIELD_BIT(ip_type)) {
      /* info[ip_type].num_queues variable is also used to describe if that ip_type is
       * supported or not. Setting this variable to 1 for userqueues.
       */
      info->ip[ip_type].num_queues = 1;
   } else if (ip_info->available_rings) {
      /* GFX1013 is known to have broken compute queue */
      if (ip_type == AMD_IP_COMPUTE && device_info->family == FAMILY_NV &&
          ASICREV_IS(device_info->external_rev, GFX1013))
         return false;

      info->ip[ip_type].num_queues = util_bitcount(ip_info->available_rings);
   }

   /* Gfx6-8 don't set ip_discovery_version. */
   if (ip_info->ip_discovery_version) {
      info->ip[ip_type].ver_major = (ip_info->ip_discovery_version >> 16) & 0xff;
      info->ip[ip_type].ver_minor = (ip_info->ip_discovery_version >> 8) & 0xff;
      info->ip[ip_type].ver_rev = ip_info->ip_discovery_version & 0xff;
   } else {
      info->ip[ip_type].ver_major = ip_info->hw_ip_version_major;
      info->ip[ip_type].ver_minor = ip_info->hw_ip_version_minor;

      if (ip_type == AMD_IP_GFX) {
         /* Fix incorrect IP versions reported by the kernel. */
         if (device_info->family == FAMILY_NV &&
               (ASICREV_IS(device_info->external_rev, NAVI10) ||
               ASICREV_IS(device_info->external_rev, NAVI12) ||
               ASICREV_IS(device_info->external_rev, NAVI14) ||
               ASICREV_IS(device_info->external_rev, GFX1013)))
            info->ip[AMD_IP_GFX].ver_minor = info->ip[AMD_IP_COMPUTE].ver_minor = 1;
         else if (device_info->family == FAMILY_NV ||
                  device_info->family == FAMILY_VGH ||
                  /* Samsung Xclipse 530: the sgpu kernel reports GFX 10.0 (FAMILY_MGFX); it is
                   * GFX10_3 like the 920 (FAMILY_VGH). Without this gfx_level resolves to GFX10_1. */
                  device_info->family == FAMILY_MGFX ||
                  device_info->family == FAMILY_RMB ||
                  device_info->family == FAMILY_RPL ||
                  device_info->family == FAMILY_MDN)
            info->ip[AMD_IP_GFX].ver_minor = info->ip[AMD_IP_COMPUTE].ver_minor = 3;
      }
   }

   /* GFX IP version override (RADV_XCLIPSE_GFXIP / debug.radv_xclipse_gfxip, as MMm: 100 = 10.0,
    * 103 = 10.3, 110 = 11.0). MGFX1 is forced to GFX10_3 by analogy with the 920; this tests it. */
   {
      const char *src = "default";
      int want = xclipse_knob_int("RADV_XCLIPSE_GFXIP", "debug.radv_xclipse_gfxip", &src);
      if (want > 0) {
         unsigned mj = (unsigned)want / 10, mn = (unsigned)want % 10;
         RADV_LOGI("[XCLIPSE] gfxip override %u.%u -> %u.%u (from %s)",
                   info->ip[AMD_IP_GFX].ver_major, info->ip[AMD_IP_GFX].ver_minor, mj, mn, src);
         info->ip[AMD_IP_GFX].ver_major = info->ip[AMD_IP_COMPUTE].ver_major = mj;
         info->ip[AMD_IP_GFX].ver_minor = info->ip[AMD_IP_COMPUTE].ver_minor = mn;
      }
   }

   /* According to the kernel, only SDMA and VPE require 256B alignment, but use it
    * for all queues because the kernel reports wrong limits for some of the queues.
    * This is only space allocation alignment, so it's OK to keep it like this even
    * when it's greater than what the queues require.
    */
   info->ip[ip_type].ib_alignment = MAX3(ip_info->ib_start_alignment,
                                         ip_info->ib_size_alignment, 256);
   info->ip[ip_type].ib_pad_dw_mask = ac_ip_type_dw_padding_minus_1[ip_type];

   if (ip_type == AMD_IP_GFX && info->ip[AMD_IP_GFX].num_queues > 0)
      info->has_graphics = true;

   return true;
}

void
ac_fill_memory_info(struct radeon_info *info, const struct drm_amdgpu_info_device *device_info,
                    const struct drm_amdgpu_memory_info *meminfo)
{
   /* Note: usable_heap_size values can be random and can't be relied on. */
   info->gart_size_kb = DIV_ROUND_UP(meminfo->gtt.total_heap_size, 1024);
   info->vram_size_kb = DIV_ROUND_UP(fix_vram_size(meminfo->vram.total_heap_size), 1024);
   info->vram_vis_size_kb = DIV_ROUND_UP(meminfo->cpu_accessible_vram.total_heap_size, 1024);
   /* Add some margin of error, though this shouldn't be needed in theory. */
   info->all_vram_visible = info->vram_size_kb * 0.9 < info->vram_vis_size_kb;

   info->high_va_offset = device_info->high_va_offset;
   info->high_va_max = device_info->high_va_max;
   info->virtual_address_max = device_info->virtual_address_max;
   info->virtual_address_alignment = device_info->virtual_address_alignment;
   /* Set which chips have dedicated VRAM. */
   info->has_dedicated_vram = !(device_info->ids_flags & AMDGPU_IDS_FLAGS_FUSION);

   /* Samsung Xclipse 920 (0x73a0): no dedicated VRAM, but keep has_dedicated_vram true for the
    * 1-heap memory topology (the APU 2-heap split breaks CS buffer writes). max_heap_size =
    * gart_size since vram_size is 0. */
   if (device_info->device_id == 0x73a0) {
      info->all_vram_visible = false;
   }

   /* The kernel can split large buffers in VRAM but not in GTT, so large
    * allocations can fail or cause buffer movement failures in the kernel.
    */
   if (info->has_dedicated_vram)
      info->max_heap_size_kb = info->vram_size_kb;
   else
      info->max_heap_size_kb = info->gart_size_kb;

   /* Xclipse 920: vram_size=0, so override max_heap_size to gart_size */
   if (device_info->device_id == 0x73a0)
      info->max_heap_size_kb = info->gart_size_kb;

   /* Build marker (logcat -s RADV_BUILD:I). Emulators cache the extracted .so, so confirm the marker
    * before trusting a run; pass -DRADV_XCLIPSE_BUILD=\"name\" in c_args to tell builds apart. */
#ifndef RADV_XCLIPSE_BUILD
#define RADV_XCLIPSE_BUILD "Mesa " PACKAGE_VERSION
#endif
   /* api= matters: ANDROID_API_LEVEL gates the AHB import and format paths in vk_android.c. */
#ifndef ANDROID_API_LEVEL
#define ANDROID_API_LEVEL 0
#endif
   AC_XCLIPSE_LOGP(ANDROID_LOG_INFO, "RADV_BUILD", "[BUILD] %s api=%d", RADV_XCLIPSE_BUILD,
                       (int)ANDROID_API_LEVEL);
   RADV_LOGI("[MEM_INFO] gfx_level=%u family=%u device_id=0x%x", info->gfx_level, info->family, device_info->device_id);
   RADV_LOGI("[MEM_INFO] vram_size=%u KB gart_size=%u KB vram_vis=%u KB", info->vram_size_kb, info->gart_size_kb, info->vram_vis_size_kb);
   RADV_LOGI("[MEM_INFO] has_dedicated_vram=%d all_vram_visible=%d max_heap_size=%u KB",
             info->has_dedicated_vram, info->all_vram_visible, info->max_heap_size_kb);
   RADV_LOGI("[MEM_INFO] vram_type=%u memory_bus_width=%u ids_flags=0x%llx",
             info->vram_type, info->memory_bus_width, (unsigned long long)device_info->ids_flags);

   info->vram_type = device_info->vram_type;
   info->memory_bus_width = device_info->vram_bit_width;

   /* Set which chips have uncached device memory. */
   info->has_l2_uncached = info->gfx_level >= GFX9;

   /* On GFX12, uncached reads and writes to the same address can execute out of order. That's
    * OK for DRI_PRIME blits, but exposure via APIs should be disallowed if general shader access
    * can occur. Alternatively, the shader compiler can add extra s_wait to enforce ordering.
    */
   info->has_out_of_order_uncached_l2 = info->gfx_level == GFX12;

   info->has_cp_dma_unaligned_copy_perf_issue = info->family <= CHIP_CARRIZO ||
                                                info->family == CHIP_STONEY;

   info->max_tcc_blocks = device_info->num_tcc_blocks;
   if (info->gfx_level >= GFX10) {
      info->tcc_cache_line_size = info->gfx_level >= GFX12 ? 256 : 128;
      info->num_tcc_blocks = info->max_tcc_blocks - util_bitcount64(device_info->tcc_disabled_mask);
   } else {
      if (!info->has_graphics && info->family >= CHIP_MI200)
         info->tcc_cache_line_size = 128;
      else
         info->tcc_cache_line_size = 64;

      info->num_tcc_blocks = info->max_tcc_blocks;
   }

   /* Samsung Xclipse 920 (0x73a0): early firmware reported num_tcc_blocks=0. It has VANGOGH's GL2
    * cache topology (4 TCC blocks); without this GL2 colour caching is disabled and images break.
    * Current kernels report it themselves (2026-10-28: 920 and 960 say 4, the 530 says 1), so this
    * only covers old firmware. The 960's 4 against its 8 GB_ADDR_CONFIG pipes changes nothing:
    * binning takes MAX2(8 RBs, tcc) and tcc_rb_non_coherent is false for any power of two. */
   if (device_info->device_id == 0x73a0 && info->max_tcc_blocks == 0) {
      info->max_tcc_blocks = 4;
      info->num_tcc_blocks = 4;
      info->tcc_cache_line_size = 128;
   }

   RADV_LOGI("[MEM_INFO] max_tcc_blocks=%u num_tcc_blocks=%u tcc_cache_line=%u (kernel: tcc %u "
             "disabled 0x%" PRIx64 " gl2c %u KB)",
             info->max_tcc_blocks, info->num_tcc_blocks, info->tcc_cache_line_size,
             device_info->num_tcc_blocks, (uint64_t)device_info->tcc_disabled_mask,
             device_info->gl2c_cache_size);

   /* Firmware wrongly reports 0 bytes of MALL being present on Navi33.
    * Work around this by manually computing cache sizes.
    *
    * Samsung's sgpu kernel does not fill gl2c_cache_size either; without the fallback a GFX11
    * classification of the 530 gets a zero-sized attribute ring. */
   if (info->gfx_level >= GFX11 && info->family != CHIP_NAVI33 &&
       device_info->gl2c_cache_size) {
      info->tcp_cache_size = device_info->tcp_cache_size * 1024;
      info->l1_cache_size = device_info->gl1c_cache_size * 1024;
      info->l2_cache_size = device_info->gl2c_cache_size * 1024;
      info->l3_cache_size_mb = DIV_ROUND_UP(device_info->mall_size, 1024 * 1024);
   } else {
      if (info->gfx_level >= GFX11) {
         info->tcp_cache_size = 32768;
         info->l1_cache_size = 256 * 1024;
      } else {
         info->tcp_cache_size = 16384;
         info->l1_cache_size = 128 * 1024;
      }

      if (info->gfx_level >= GFX10_3 && info->has_dedicated_vram) {
         info->l3_cache_size_mb = info->num_tcc_blocks *
                                  (info->family == CHIP_NAVI21 ||
                                   info->family == CHIP_NAVI22 ? 8 : 4);
      }

      switch (info->family) {
      case CHIP_TAHITI:
      case CHIP_PITCAIRN:
      case CHIP_OLAND:
      case CHIP_HAWAII:
      case CHIP_KABINI:
      case CHIP_TONGA:
      case CHIP_STONEY:
      case CHIP_RAVEN2:
         info->l2_cache_size = info->num_tcc_blocks * 64 * 1024;
         break;
      case CHIP_VERDE:
      case CHIP_HAINAN:
      case CHIP_BONAIRE:
      case CHIP_KAVERI:
      case CHIP_ICELAND:
      case CHIP_CARRIZO:
      case CHIP_FIJI:
      case CHIP_POLARIS12:
      case CHIP_VEGAM:
      case CHIP_RAPHAEL_MENDOCINO:
         info->l2_cache_size = info->num_tcc_blocks * 128 * 1024;
         break;
      default:
         info->l2_cache_size = info->num_tcc_blocks * 256 * 1024;
         break;
      case CHIP_REMBRANDT:
      case CHIP_PHOENIX:
         info->l2_cache_size = info->num_tcc_blocks * 512 * 1024;
         break;
      }
   }

   RADV_LOGI("[MEM_INFO] kernel_gl2c=%u -> l2=%u tcp=%u l1=%u l3_mb=%u",
             device_info->gl2c_cache_size, info->l2_cache_size, info->tcp_cache_size,
             info->l1_cache_size, info->l3_cache_size_mb);

   info->pte_fragment_size = device_info->pte_fragment_size;
   info->gart_page_size = device_info->gart_page_size;
}

bool
ac_identify_chip(struct radeon_info *info, const struct drm_amdgpu_info_device *device_info)
{
   /* Set chip identification. */
   info->pci_id = device_info->device_id;
   info->pci_rev_id = device_info->pci_rev;
   /* Resolve the Xclipse model before anything consults it (0x73A0 covers several parts). */
   info->xclipse_model = ac_detect_xclipse_model(device_info->device_id, device_info->chip_rev);
   info->vce_harvest_config = device_info->vce_harvest_config;

   info->family = CHIP_UNKNOWN;

#define identify_chip2(asic, chipname)                                                             \
   if (ASICREV_IS(device_info->external_rev, asic)) {                                             \
      info->family = CHIP_##chipname;                                                              \
   }
#define identify_chip(chipname) identify_chip2(chipname, chipname)

   switch (device_info->family) {
      case FAMILY_SI:
         identify_chip(TAHITI);
         identify_chip(PITCAIRN);
         identify_chip2(CAPEVERDE, VERDE);
         identify_chip(OLAND);
         identify_chip(HAINAN);
         break;
      case FAMILY_CI:
         identify_chip(BONAIRE);
         identify_chip(HAWAII);
         break;
      case FAMILY_KV:
         identify_chip2(SPECTRE, KAVERI);
         identify_chip2(SPOOKY, KAVERI);
         identify_chip2(KALINDI, KABINI);
         identify_chip2(GODAVARI, KABINI);
         break;
      case FAMILY_VI:
         identify_chip(ICELAND);
         identify_chip(TONGA);
         identify_chip(FIJI);
         identify_chip(POLARIS10);
         identify_chip(POLARIS11);
         identify_chip(POLARIS12);
         identify_chip(VEGAM);
         break;
      case FAMILY_CZ:
         identify_chip(CARRIZO);
         identify_chip(STONEY);
         break;
      case FAMILY_AI:
         identify_chip(VEGA10);
         identify_chip(VEGA12);
         identify_chip(VEGA20);
         identify_chip(MI100);
         identify_chip(MI200);
         identify_chip(GFX940);
         break;
      case FAMILY_RV:
         identify_chip(RAVEN);
         identify_chip(RAVEN2);
         identify_chip(RENOIR);
         break;
      case FAMILY_NV:
         identify_chip(NAVI10);
         identify_chip(NAVI12);
         identify_chip(NAVI14);
         identify_chip(GFX1013);
         identify_chip(NAVI21);
         identify_chip(NAVI22);
         identify_chip(NAVI23);
         identify_chip(NAVI24);
         break;
      case FAMILY_VGH:
         identify_chip(VANGOGH);
         break;
      case FAMILY_MGFX:
         /* Samsung Xclipse 530 and up: same shader core as the 920 (fewer CUs and L2 slices, both
          * read from the kernel). external_rev is 0x0A (0x80 on the 920); AMDGPU_VANGOGH_RANGE
          * (0x01..0xFF) matches both. The 940 (MGFX2) reports the raw GRBM_CHIP_REVISION instead
          * (0x02600200: the kernel's nv.c, "PAL needs raw value ... for M2"). */
         if (device_info->external_rev > 0xff)
            info->family = CHIP_VANGOGH;
         else
            identify_chip(VANGOGH);
         break;
      case FAMILY_RMB:
         identify_chip(REMBRANDT);
         break;
      case FAMILY_RPL:
         identify_chip2(RAPHAEL, RAPHAEL_MENDOCINO);
         break;
      case FAMILY_MDN:
         identify_chip2(MENDOCINO, RAPHAEL_MENDOCINO);
         break;
      case FAMILY_NV3:
         identify_chip(NAVI31);
         identify_chip(NAVI32);
         identify_chip(NAVI33);
         break;
      case FAMILY_PHX:
         identify_chip2(PHOENIX1, PHOENIX);
         identify_chip(PHOENIX2);
         identify_chip2(HAWK_POINT1, PHOENIX);
         identify_chip2(HAWK_POINT2, PHOENIX2);
         break;
      case FAMILY_STX:
         identify_chip(STRIX1);
         identify_chip(STRIX_HALO);
         identify_chip(GFX1156);
         identify_chip(KRACKAN1);
         identify_chip(GFX1153);
         break;
      case FAMILY_GFX1170:
         identify_chip(GFX1170);
         identify_chip(GFX1171);
         break;
      case FAMILY_NV4:
         if (info->ip[AMD_IP_GFX].ver_minor == 0) {
            identify_chip(GFX1200);
            identify_chip(GFX1201);
         } else if (info->ip[AMD_IP_GFX].ver_minor == 1) {
            info->family = CHIP_GFX1210;
         }
         break;
   }

   if (info->family == CHIP_UNKNOWN) {
      fprintf(stderr, "amdgpu: unknown (family_id, chip_external_rev): (%u, %u)\n",
            device_info->family, device_info->external_rev);
      return false;
   }

   if (info->ip[AMD_IP_GFX].ver_major == 12 && info->ip[AMD_IP_GFX].ver_minor == 1)
      info->gfx_level = GFX12_1;
   else if (info->ip[AMD_IP_GFX].ver_major == 12 && info->ip[AMD_IP_GFX].ver_minor == 0)
      info->gfx_level = GFX12;
   else if (info->ip[AMD_IP_GFX].ver_major == 11 && info->ip[AMD_IP_GFX].ver_minor == 7)
      info->gfx_level = GFX11_7;
   else if (info->ip[AMD_IP_GFX].ver_major == 11 && info->ip[AMD_IP_GFX].ver_minor == 5)
      info->gfx_level = GFX11_5;
   else if (info->ip[AMD_IP_GFX].ver_major == 11 && info->ip[AMD_IP_GFX].ver_minor == 0)
      info->gfx_level = GFX11;
   else if (info->ip[AMD_IP_GFX].ver_major == 10 && info->ip[AMD_IP_GFX].ver_minor == 3)
      info->gfx_level = GFX10_3;
   else if (info->ip[AMD_IP_GFX].ver_major == 10 && info->ip[AMD_IP_GFX].ver_minor == 1)
      info->gfx_level = GFX10;
   else if (info->ip[AMD_IP_GFX].ver_major == 9 || info->ip[AMD_IP_COMPUTE].ver_major == 9)
      info->gfx_level = GFX9;
   else if (info->ip[AMD_IP_GFX].ver_major == 8)
      info->gfx_level = GFX8;
   else if (info->ip[AMD_IP_GFX].ver_major == 7)
      info->gfx_level = GFX7;
   else if (info->ip[AMD_IP_GFX].ver_major == 6)
      info->gfx_level = GFX6;
   else {
      fprintf(stderr, "amdgpu: Unknown gfx version: %u.%u\n",
               info->ip[AMD_IP_GFX].ver_major, info->ip[AMD_IP_GFX].ver_minor);
      return false;
   }

   /* CHIP_TITAN: the 530 as its own family (RADV_XCLIPSE_TITAN).
    * TITAN is its AMD codename (MGFX_MOD 0x30 = AMDGPU_IS_MGFX1_MID; the 920 is MOD 0x60 GEN 0,
    * VOYAGER). Its context register map differs per block (ac_titan_regmap.h). gfx_level stays
    * GFX10_3; the GFX11 shader core is carried by gfx11_shader_core.
    *
    * The 940 (MAGELLAN CARL, MGFX2) takes the same path: the Samsung kernel's gc_10_4_0_offset_m2.h gives every
    * register it shares with gc_10_4_0_offset_m1.h (3740 of them, all 670 context registers) the
    * same offset. Its 12 names of its own are privileged (RLC, GL2C, SPI reserve for CU 8/9).
    * The 540 (MGFX2_MID) is built with the same m2 header: only the privileged GL2ACEM LLC
    * registers move, and every field layout matches the 940's. */
   if (ac_xclipse_chip_info(info)->titan_regmap) {
      const char *tsrc = "default";
      int twant = xclipse_knob_int("RADV_XCLIPSE_TITAN", "debug.radv_xclipse_titan", &tsrc);

      /* Default on at level 10: level 0 wedges the GPU on the first draw. Level 10 (DB table) is
       * needed for stencil. Depth writes are still broken at both 9 and 10. Only reached on the
       * 530. 0 = off; lower levels bisect a regression to a block. */
      if (twant < 0)
         twant = 10;

      if (twant > 0) {
         const char *ssrc = "default";
         int swant = xclipse_knob_int("RADV_XCLIPSE_TITAN_SUP", "debug.radv_xclipse_titan_sup", &ssrc);
         ac_titan_regmap_suppress = swant != 0;   /* -1 = unset = on */
         info->family = CHIP_TITAN;
         ac_titan_regmap_set_level(twant);
         ac_titan_sh_cu_masks =
            ac_titan_kmap_level() >= 2 && (ac_xclipse_spi11(info) & AC_XCLIPSE_SPI11_GS_RSRC4);
         RADV_LOGI("[XCLIPSE] TITAN suppress=%d (from %s)", ac_titan_regmap_suppress, ssrc);
         {
            const char *csrc = "default";
            int cwant = xclipse_knob_int("RADV_XCLIPSE_TITAN_CBEXT", "debug.radv_xclipse_titan_cbext", &csrc);
            ac_titan_cb_ext_slot = cwant;   /* -1 = unset = keep GFX10_3's BASE_EXT array */
            RADV_LOGI("[XCLIPSE] TITAN cb_ext_slot=%d (from %s)", ac_titan_cb_ext_slot, csrc);
            const char *vsrc = "default";
            int vwant = xclipse_knob_int("RADV_XCLIPSE_TITAN_CBVIEW", "debug.radv_xclipse_titan_cbview", &vsrc);
            /* Default on. It was off because writing it cost Super Mario 3D World 25x its frame
             * rate; that was the write for MRT 2+ landing on other targets' INFO/CMASK/DCC_BASE
             * through a double remap (see radv_cmd_buffer.c). 0 leaves it unwritten. */
            ac_titan_cb_view_slot = vwant >= 0 ? vwant : 1;
            RADV_LOGI("[XCLIPSE] TITAN cb_view_slot=%d (from %s)", ac_titan_cb_view_slot, vsrc);
         }
         RADV_LOGI("[XCLIPSE] family -> CHIP_TITAN (%d), register remap LEVEL %d (from %s)",
                   CHIP_TITAN, ac_titan_regmap_level, tsrc);
      }
   }

   /* Samsung Xclipse 920 (Exynos 2200): GFX10_3 command processor and registers, GFX11 shader
    * core. Genuine Van Gogh (Steam Deck) is a real GFX10.3 part, and PCI ID 0x73a0 on its own
    * also falls in Navi 21's range, so both have to match.
    * Keyed on xclipse_model too, so CHIP_TITAN keeps the GFX11 ISA.
    */
   info->gfx11_shader_core =
      (info->family == CHIP_VANGOGH || info->xclipse_model != AC_XCLIPSE_NONE) && info->pci_id == 0x73a0;

   /* Shader core generation (RADV_XCLIPSE_SHADERCORE / debug.radv_xclipse_shadercore:
    * 0 = GFX10_3, 11 = GFX11). Decides which ISA ACO emits; established on the 920 only. */
   if (info->xclipse_model != AC_XCLIPSE_NONE) {
      const char *src = "default";
      int want = xclipse_knob_int("RADV_XCLIPSE_SHADERCORE", "debug.radv_xclipse_shadercore", &src);
      if (want == 0)
         info->gfx11_shader_core = false;
      else if (want == 11)
         info->gfx11_shader_core = true;
      if (want != -1)
         RADV_LOGI("[XCLIPSE] shadercore knob=%d (from %s) -> gfx11_shader_core=%d",
                   want, src, info->gfx11_shader_core);
   }

   info->desc_gfx_level = info->gfx11_shader_core ? GFX11 : info->gfx_level;

   /* Descriptor format (RADV_XCLIPSE_DESCGFX / debug.radv_xclipse_descgfx):
    *      unset -> inherited behaviour
    *      10    -> build descriptors at gfx_level (GFX10_3)
    *      11    -> force GFX11 descriptors
    * Logs the value and its source. */
   if (info->xclipse_model != AC_XCLIPSE_NONE) {
      const char *src = "default";
      int want = xclipse_knob_int("RADV_XCLIPSE_DESCGFX", "debug.radv_xclipse_descgfx", &src);
      if (want == 10)
         info->desc_gfx_level = info->gfx_level;
      else if (want == 11)
         info->desc_gfx_level = GFX11;
      RADV_LOGI("[XCLIPSE] descgfx knob=%d (from %s) -> desc_gfx_level=%d gfx_level=%d"
                " gfx11_shader_core=%d", want, src, info->desc_gfx_level, info->gfx_level,
                info->gfx11_shader_core);
   }


#define VCN_IP_VERSION(mj, mn, rv) (((mj) << 16) | ((mn) << 8) | (rv))

   for (unsigned i = AMD_IP_VCN_DEC; i <= AMD_IP_VCN_JPEG; ++i) {
      if (!info->ip[i].num_queues)
         continue;

      switch(VCN_IP_VERSION(info->ip[i].ver_major,
                            info->ip[i].ver_minor,
                            info->ip[i].ver_rev)) {
      case VCN_IP_VERSION(1, 0, 0):
         info->vcn_ip_version = VCN_1_0_0;
         break;
      case VCN_IP_VERSION(1, 0, 1):
         info->vcn_ip_version = VCN_1_0_1;
         break;
      case VCN_IP_VERSION(2, 0, 0):
         info->vcn_ip_version = VCN_2_0_0;
         break;
      case VCN_IP_VERSION(2, 0, 2):
         info->vcn_ip_version = VCN_2_0_2;
         break;
      case VCN_IP_VERSION(2, 0, 3):
         info->vcn_ip_version = VCN_2_0_3;
         break;
      case VCN_IP_VERSION(2, 2, 0):
         info->vcn_ip_version = VCN_2_2_0;
         break;
      case VCN_IP_VERSION(2, 5, 0):
         info->vcn_ip_version = VCN_2_5_0;
         break;
      case VCN_IP_VERSION(2, 6, 0):
         info->vcn_ip_version = VCN_2_6_0;
         break;
      case VCN_IP_VERSION(3, 0, 0):
         /* Navi24 version need to be revised if it fallbacks to the older way
	  * with default version as 3.0.0, since Navi24 has different feature
	  * sets from other VCN3 family */
         info->vcn_ip_version = (info->family != CHIP_NAVI24) ? VCN_3_0_0 : VCN_3_0_33;
         break;
      case VCN_IP_VERSION(3, 0, 2):
         info->vcn_ip_version = VCN_3_0_2;
         break;
      case VCN_IP_VERSION(3, 0, 16):
         info->vcn_ip_version = VCN_3_0_16;
         break;
      case VCN_IP_VERSION(3, 0, 33):
         info->vcn_ip_version = VCN_3_0_33;
         break;
      case VCN_IP_VERSION(3, 1, 1):
         info->vcn_ip_version = VCN_3_1_1;
         break;
      case VCN_IP_VERSION(3, 1, 2):
         info->vcn_ip_version = VCN_3_1_2;
         break;
      case VCN_IP_VERSION(4, 0, 0):
         info->vcn_ip_version = VCN_4_0_0;
         break;
      case VCN_IP_VERSION(4, 0, 2):
         info->vcn_ip_version = VCN_4_0_2;
         break;
      case VCN_IP_VERSION(4, 0, 3):
         info->vcn_ip_version = VCN_4_0_3;
         break;
      case VCN_IP_VERSION(4, 0, 4):
         info->vcn_ip_version = VCN_4_0_4;
         break;
      case VCN_IP_VERSION(4, 0, 5):
         info->vcn_ip_version = VCN_4_0_5;
         break;
      case VCN_IP_VERSION(4, 0, 6):
         info->vcn_ip_version = VCN_4_0_6;
         break;
      case VCN_IP_VERSION(5, 0, 0):
         info->vcn_ip_version = VCN_5_0_0;
         break;
      case VCN_IP_VERSION(5, 0, 1):
         info->vcn_ip_version = VCN_5_0_1;
         break;
      case VCN_IP_VERSION(5, 0, 2):
         info->vcn_ip_version = VCN_5_0_2;
         break;
      case VCN_IP_VERSION(5, 3, 0):
         info->vcn_ip_version = VCN_5_3_0;
         break;
      default:
         info->vcn_ip_version = VCN_UNKNOWN;
      }
      break;
   }

   switch(VPE_VERSION_VALUE(info->ip[AMD_IP_VPE].ver_major,
                            info->ip[AMD_IP_VPE].ver_minor,
                            info->ip[AMD_IP_VPE].ver_rev)) {
   case VPE_VERSION_VALUE(6, 1, 0):
   case VPE_VERSION_VALUE(6, 1, 3):
      info->vpe_ip_version = VPE_1_0;
      break;
   case VPE_VERSION_VALUE(6, 1, 1):
   case VPE_VERSION_VALUE(6, 1, 2):
      info->vpe_ip_version = VPE_1_1;
      break;
   case VPE_VERSION_VALUE(2, 0, 0):
      info->vpe_ip_version = VPE_2_0;
      break;
   case VPE_VERSION_VALUE(2, 2, 0):
      info->vpe_ip_version = VPE_2_2;
      break;
   default:
      info->vpe_ip_version = VPE_UNKNOWN;
      break;
   }

   /* Convert the SDMA version in the current GPU to an enum. */
   info->sdma_ip_version =
      (enum sdma_version)SDMA_VERSION_VALUE(info->ip[AMD_IP_SDMA].ver_major,
                                            info->ip[AMD_IP_SDMA].ver_minor);

   if (info->gfx_level >= GFX12)
      info->rt_ip_version = RT_3_1;
   else if (info->gfx_level >= GFX11)
      info->rt_ip_version = RT_2_0;
   else if (info->gfx_level >= GFX10_3 || info->family == CHIP_GFX1013)
      info->rt_ip_version = RT_1_1;
   if (!ac_xclipse_chip_info(info)->has_rt)
      info->rt_ip_version = RT_NONE;

   info->family_id = device_info->family;
   /* addrlib only knows AMD family ids; Samsung's 147 (AMDGPU_FAMILY_MGFX) makes Addr::Lib::Create
    * raise SIGTRAP. Use Van Gogh (same GFX10_3 addressing as the 920). chip_external_rev 0x0A is
    * inside AMDGPU_VANGOGH_RANGE. Other family_id users only compare against FAMILY_AI. */
   if (info->family_id == FAMILY_MGFX)
      info->family_id = FAMILY_VGH;
   info->chip_external_rev = device_info->external_rev;
   /* addrlib checks the revision against the family's range too: give the 940 the 530's. */
   if (device_info->family == FAMILY_MGFX && info->chip_external_rev > 0xff)
      info->chip_external_rev = 0x0a;
   info->chip_rev = device_info->chip_rev;

   return true;
}

void ac_fill_bug_info(struct radeon_info *info)
{
   info->has_sqtt_rb_harvest_bug = (info->family == CHIP_NAVI23 ||
                                    info->family == CHIP_NAVI24 ||
                                    info->family == CHIP_REMBRANDT ||
                                    info->family == CHIP_VANGOGH) &&
                                   util_bitcount64(info->enabled_rb_mask) !=
                                   info->max_render_backends;

   /* On GFX10.3, the polarity of AUTO_FLUSH_MODE is inverted. */
   info->has_sqtt_auto_flush_mode_bug = info->gfx_level == GFX10_3;

   info->has_gfx9_scissor_bug = info->family == CHIP_VEGA10 || info->family == CHIP_RAVEN;

   /* Stencil texturing with HTILE doesn't work with mipmapping on Navi10-14. */
   info->has_htile_stencil_mipmap_bug = info->gfx_level == GFX10;

   /* When drawing, if all samples covered in a cleared tile in HTILE are discarded (by the fragment
    * shader, alpha to coverage, etc.), the tile stays cleared, but on the chips with this bug, the
    * Z range in the tile still gets expanded by the depth test, and that may flip the upper bit of
    * the HTILE encoding (of the maximum Z without stencil, or the base Z with stencil), inverting
    * the clear value that texture reads will use for the tile.
    *
    * has_htile_tc_z_clear_bug_without/with_stencil indicate whether the TILE_STENCIL_DISABLE =
    * 1 and 0 HTILE encodings respectively are subject to this bug.
    *
    * One possible workaround is to use the depth/stencil HTILE that encodes the Z range as base and
    * delta, setting ZRANGE_PRECISION to 0 (base Z is min Z) when the depth is cleared to 0, and to
    * 1 (base Z is max Z) when it's cleared to 1, so the Z delta gets expanded, but the base Z,
    * which contains the TC clear value bit, stays the same.
    * See DepthStencilView::UpdateZRangePrecision in PAL.
    *
    * Affects dEQP-VK.dynamic_state.*.discard.depth on has_htile_tc_z_clear_bug_without_stencil = 1
    * chips as of the CTS commit 698abf5f6b7073562cc951617a58e5803c7ead3f (clearing a depth-only
    * image to 0, drawing geometry with Z = 1 to it discarding all fragments in the shader, then
    * reading it in vkCmdCopyImageToBuffer fetching 1 where 0 is supposed to be).
    */
   info->has_htile_tc_z_clear_bug_without_stencil = info->gfx_level == GFX8 ||
                                                    info->family == CHIP_GFX1013;
   info->has_htile_tc_z_clear_bug_with_stencil = info->has_htile_tc_z_clear_bug_without_stencil ||
                                                 info->gfx_level == GFX9;

   info->has_small_prim_filter_sample_loc_bug =
      (info->family >= CHIP_POLARIS10 && info->family <= CHIP_POLARIS12) ||
      info->family == CHIP_VEGA10 || info->family == CHIP_RAVEN;

   /* DB_DFSM_CONTROL.POPS_DRAIN_PS_ON_OVERLAP must be enabled for 8 or more coverage or
    * depth/stencil samples with POPS (PAL waMiscPopsMissedOverlap).
    */
   info->has_pops_missed_overlap_bug = info->family == CHIP_VEGA10 || info->family == CHIP_RAVEN;

   /* Whether FORCE_STENCIL_VALID must be forced to 1 when a MSAA
    * depth/stencil image is bound and that ZPASS/ZFAIL differs.
    */
   info->has_db_force_stencil_valid_bug = info->gfx_level == GFX12;

   /* GFX6 hw bug when the IBO addr is 0 which causes invalid clamping (underflow).
    * Setting the IB addr to 2 or higher solves this issue.
    * See waMiscNullIb in PAL.
    *
    * Drawing from 0-sized index buffers causes hangs on gfx10.
    */
   info->has_zero_index_buffer_bug = info->gfx_level == GFX6 || info->gfx_level == GFX10;

   /* DB has a bug when ITERATE_256 is set to 1 that can cause a hang. The
    * workaround is to set DECOMPRESS_ON_Z_PLANES to 2 for 4X MSAA D/S images.
    */
   info->has_two_planes_iterate256_bug = info->gfx_level == GFX10;

   /* GFX10+Navi21: NGG->legacy transitions require VGT_FLUSH. */
   info->has_vgt_flush_ngg_legacy_bug = info->gfx_level == GFX10 ||
                                        info->family == CHIP_NAVI21;

   /* GFX10-GFX10.3 (tested on NAVI10, NAVI21 and NAVI24 but likely all) are
    * affected by a hw bug when primitive restart is updated and no context
    * registers are written between draws. One workaround is to emit
    * SQ_NON_EVENT(0) which is a NOP packet that adds a small delay and seems
    * to fix it reliably.
    */
   info->has_prim_restart_sync_bug = info->gfx_level == GFX10 ||
                                     info->gfx_level == GFX10_3;

   /* First Navi2x chips have a hw bug that doesn't allow to write
    * depth/stencil from a FS for multi-pixel fragments.
    */
   info->has_vrs_ds_export_bug = info->family == CHIP_NAVI21 ||
                                 info->family == CHIP_NAVI22 ||
                                 /* The Xclipse 920 is a CHIP_VANGOGH here, but it has no such bug and shades these
                                  * at the coarse rate, as the vendor driver reports. */
                                 (info->family == CHIP_VANGOGH && info->xclipse_model == AC_XCLIPSE_NONE);

   /* GFX12 is affected by random GPU hangs when VRS rates are exported by the
    * last VGT stage under some conditions that are unclear. One possible
    * workaround is to emit BOP events after every draw that exports VRS
    * rates.
    */
   info->has_vrs_export_bug = info->gfx_level == GFX12;

   /* HW bug workaround with async compute dispatches when threadgroup > 4096.
    * The workaround is to change the "threadgroup" dimension mode to "thread"
    * dimension mode.
    */
   info->has_async_compute_threadgroup_bug = info->family == CHIP_ICELAND ||
                                             info->family == CHIP_TONGA;

   /* GFX7 CP requires 32 bytes alignment for the indirect buffer arguments on
    * the compute queue.
    */
   info->has_async_compute_align32_bug = info->gfx_level == GFX7;

   /* Firmware bug with DISPATCH_TASKMESH_INDIRECT_MULTI_ACE packets.
    * On old MEC FW versions, it hangs the GPU when indirect count is zero.
    */
   if (info->gfx_level == GFX10_3) {
      if (info->family == CHIP_RAPHAEL_MENDOCINO) {
         info->has_taskmesh_indirect0_bug = info->mec_fw_version < 18;
      } else {
         /* All other GFX10.3 chips, including dGPUs, Vangogh and Rembrandt
          * have been fixed in MEC 100.
          */
         info->has_taskmesh_indirect0_bug = info->mec_fw_version < 100;
      }
   }

   info->has_export_conflict_bug = info->gfx_level == GFX11;

   /* When LLVM is fixed to handle multiparts shaders, this value will depend
    * on the known good versions of LLVM. Until then, enable the equivalent WA
    * in the nir -> llvm backend.
    */
   info->needs_llvm_wait_wa = info->gfx_level == GFX11;

   info->never_stop_sq_perf_counters = info->gfx_level == GFX10 ||
                                       info->gfx_level == GFX10_3;
   info->never_send_perfcounter_stop = info->gfx_level == GFX11;

   /* A partially out-of-bounds SMEM load seems to hang if the out-of-bounds
    * part is unmapped. This was observed on vega10, but not renoir or raven2.
    * As far as I know, this bug isn't documented anywhere else.
    */
   info->has_smem_partial_oob_access_bug = info->gfx_level == GFX9 &&
                                           info->family != CHIP_RENOIR &&
                                           info->family != CHIP_RAVEN2;

   info->has_streamout_vgt_hang_bug = info->family == CHIP_HAWAII ||
                                      info->family == CHIP_TONGA ||
                                      info->family == CHIP_FIJI;

   /* The GE can compute an incorrect number of indices for back-to-back
    * opaque draws (DrawTransformFeedback) if the DRAW_OPAQUE registers are
    * updated within 5 cycles on different contexts. 3 SQ_NON_EVENTs are
    * required after the DRAW_OPAQUE packet to work around it.
    *
    * See drawOpaqueSqNonEvents in PAL.
    */
   info->has_draw_opaque_ge_bug = info->gfx_level >= GFX11_5 &&
                                  info->gfx_level <= GFX12;
}

void ac_fill_feature_info(struct radeon_info *info, const struct drm_amdgpu_info_device *device_info)
{
   info->r600_has_virtual_memory = true;

   /* The kernels of the Xclipse 530, 540 and 550 refuse every host pointer (EINVAL): these GPUs do not snoop
    * the CPU caches, so FORCE_WRITECOMBINE makes all buffers write-combined and rejects cached pages
    * (measured with probe/gfx/userptr_probe and hostcoh). The vendor drivers have no
    * VK_EXT_external_memory_host there. */
   info->has_userptr = !info->is_virtio && info->xclipse_model != AC_XCLIPSE_530 &&
                       info->xclipse_model != AC_XCLIPSE_540 && info->xclipse_model != AC_XCLIPSE_550;
   info->has_syncobj = true;
   info->has_fence_to_handle = true;

   info->has_eqaa_surface_allocator = info->gfx_level < GFX11;

   info->cpdma_prefetch_writes_memory = info->gfx_level <= GFX8;

   /* On GFX8-9, CP DMA doesn't support NULL PRT pages:
    * it doesn't read 0 and doesn't discard writes, causing GPU hangs.
    */
   info->cp_dma_supports_sparse = info->gfx_level >= GFX10;

   /* Sparse is supported on all generations, but the feature set varies.
    * Memory controller support:
    * - GFX6-8: sparse is supported through the PRT aperture
    * - GFX9+: sparse is supported through the PRT page table entry flag
    * Tiling support:
    * - GFX6: no sparse-specific tiling modes (thus unaligned mip size)
    * - GFX7+: standard block size for 2D images, non-standard for 3D images
    * - GFX9+: standard block size for 2D and 3D images
    *
    * TODO: figure out VK CTS test failures on GFX6 and GFX7-8 APUs.
    */
   info->has_sparse = info->gfx_level >= GFX7 &&
                      info->family != CHIP_STONEY &&
                      info->family != CHIP_CARRIZO &&
                      info->family != CHIP_KABINI &&
                      info->family != CHIP_KAVERI;
   info->has_sparse_image_3d = info->gfx_level >= GFX7;
   info->has_sparse_image_standard_3d = info->gfx_level >= GFX9;
   info->has_sparse_unaligned_mip_size = info->gfx_level >= GFX7;

   info->has_tmz_support = device_info->ids_flags & AMDGPU_IDS_FLAGS_TMZ;

   /* Samsung Xclipse 920 (0x73a0): the kernel reports TMZ, but there is no PSP / secure memory.
    * Any RADEON_FLAG_ENCRYPTED allocation panics the sgpu driver. Force TMZ off. */
   if (device_info->device_id == 0x73a0)
      info->has_tmz_support = false;

   /* On GFX8, the TBA/TMA registers can be configured from the userspace.
    * On GFX9+, they are privileged registers and they need to be configured
    * from the kernel but it's not suppported yet.
    */
   info->has_trap_handler_support = info->gfx_level == GFX8;

   /* The mere presence of CLEAR_STATE in the IB causes random GPU hangs on GFX6. CLEAR_STATE
    * causes GPU hangs with the radeon kernel driver, so only enable GFX7 CLEAR_STATE on amdgpu.
    * GFX11+ supports CLEAR_STATE, but we have decided not to use it.
    */
   info->has_clear_state = info->gfx_level >= GFX7 && info->gfx_level < GFX11;

   /* CLEAR_STATE override (RADV_XCLIPSE_HAS_CLEARSTATE / debug.radv_xclipse_has_clearstate:
    * 0 = off). With it RADV skips PA_SC_VPORT_SCISSOR_*, ZMIN/ZMAX and PA_SC_EDGERULE (radv_queue.c);
    * PAL never uses CLEAR_STATE and writes them all explicitly. */
   if (info->pci_id == 0x73a0) {
      const char *src = "default";
      int want = xclipse_knob_int("RADV_XCLIPSE_HAS_CLEARSTATE",
                                  "debug.radv_xclipse_has_clearstate", &src);
      if (want == 0 || want == 1) {
         RADV_LOGI("[XCLIPSE] has_clear_state %d -> %d (from %s)",
                   info->has_clear_state, want, src);
         info->has_clear_state = want == 1;
      }
   }

   info->has_distributed_tess =
      info->gfx_level >= GFX10 || (info->gfx_level >= GFX8 && info->max_se >= 2);

   info->has_dcc_constant_encode =
      info->family == CHIP_RAVEN2 || info->family == CHIP_RENOIR || info->gfx_level >= GFX10;

   /* TC-compat HTILE is only available on GFX8-GFX11.5.
    *
    * There are issues with TC-compatible HTILE on Tonga (and Iceland is the same design), and
    * documented bug workarounds don't help. For example, this fails:
    *   piglit/bin/tex-miplevel-selection 'texture()' 2DShadow -auto
    */
   info->has_tc_compatible_htile = info->gfx_level >= GFX8 && info->gfx_level < GFX12 &&
                                   info->family != CHIP_TONGA && info->family != CHIP_ICELAND;

   info->has_etc_support = info->family == CHIP_STONEY || info->family == CHIP_VEGA10 ||
                           info->family == CHIP_RAVEN || info->family == CHIP_RAVEN2;

   info->has_rbplus = info->family == CHIP_STONEY || info->gfx_level >= GFX9;

   /* Some chips have RB+ registers, but don't support RB+. Those must
    * always disable it.
    */
   info->rbplus_allowed =
      info->has_rbplus &&
      (info->family == CHIP_STONEY || info->family == CHIP_VEGA12 || info->family == CHIP_RAVEN ||
       info->family == CHIP_RAVEN2 || info->family == CHIP_RENOIR || info->gfx_level >= GFX10_3);

   info->has_out_of_order_rast =
      info->gfx_level >= GFX8 && info->gfx_level <= GFX9 && info->max_se >= 2;

   info->has_load_ctx_reg_pkt =
      info->gfx_level >= GFX9 || (info->gfx_level >= GFX8 && info->me_fw_feature >= 41);

   /* Support for GFX10.3 was added with F32_ME_FEATURE_VERSION_31 but the
    * feature version wasn't bumped.
    */
   info->has_32bit_predication = info->gfx_level >= GFX11 ||
                                 (info->gfx_level >= GFX10 &&
                                  info->me_fw_feature >= 32) ||
                                 (info->gfx_level == GFX9 &&
                                  info->me_fw_feature >= 52);

   /* SDMA v1.0-3.x (GFX6-8) can't ignore page faults on unmapped sparse resources. */
   info->sdma_supports_sparse = info->sdma_ip_version >= SDMA_4_0;

   /* SDMA v5.0+ (GFX10+) supports DCC and HTILE, but Navi 10 has issues with it according to PAL. */
   info->sdma_supports_compression = info->sdma_ip_version >= SDMA_5_0 && info->family != CHIP_NAVI10 && info->family != CHIP_GFX1013;

   /* GFX6 supports IB2, but not chaining inside IB2. See waCpIb2ChainingUnsupported in PAL */
   info->can_chain_ib2 = info->gfx_level >= GFX7;

   /* CDNA starting with GFX940 shouldn't use CP DMA. */
   info->has_cp_dma = info->has_graphics || info->family < CHIP_GFX940;

   /* AMDGPU always enables DCC compressed writes when a BO is moved back to
    * VRAM until .60.
    */
   info->gfx12_supports_dcc_write_compress_disable = info->gfx_level >= GFX12 && info->drm_minor >= 60;

   info->has_image_opcodes = debug_get_bool_option("AMD_IMAGE_OPCODES",
                                                   info->has_graphics || info->family < CHIP_GFX940);

   /* WARNING: Register shadowing decreases performance by up to 50% on GFX11 with current FW. */
   info->has_kernelq_reg_shadowing = device_info->ids_flags & AMDGPU_IDS_FLAGS_PREEMPTION &&
                                     info->gfx_level < GFX11 &&
                                     !(info->userq_ip_mask & (1 << AMD_IP_GFX));

   /* Xclipse: never shadow registers. With shadowing on, every GFX IB is submitted preemptible
    * and the CP restores state after a mid-IB preemption from the shadowed ranges, which are
    * upstream's GFX10.3 offsets: the TITAN map moves hundreds of registers, so part of the state
    * is not restored and the resumed job runs on whatever the preempting process left. The sgpu
    * kernels of the 950 and 960 enable MCBP by default (amdgpu_mcbp = 2) and report PREEMPTION,
    * and those two chips timed out intermittently; the 940 and 530 here never reported it. */
   if (info->xclipse_model != AC_XCLIPSE_NONE)
      info->has_kernelq_reg_shadowing = false;

   if (info->gfx_level >= GFX12) {
      info->has_set_context_pairs = true;
      info->has_set_sh_pairs = true;
      info->has_set_uconfig_pairs = true;
   } else if (info->gfx_level >= GFX11 && info->has_dedicated_vram) {
      info->has_set_context_pairs_packed = true;
      info->has_set_sh_pairs_packed = info->has_kernelq_reg_shadowing;
   }
}

void ac_fill_hw_info(struct radeon_info *info, const struct drm_amdgpu_info_device *device_info)
{
   /* convert the shader/memory clocks from KHz to MHz */
   info->max_gpu_freq_mhz = device_info->max_engine_clock / 1000;
   info->memory_freq_mhz_effective = info->memory_freq_mhz = device_info->max_memory_clock / 1000;
   info->max_se = device_info->num_shader_engines;
   info->max_sa_per_se = device_info->num_shader_arrays_per_engine;
   info->num_cu_per_sh = device_info->num_cu_per_sh;
   info->enabled_rb_mask = device_info->enabled_rb_pipes_mask;
   info->enabled_rb_mask |= (uint64_t)device_info->enabled_rb_pipes_mask_hi << 32;

   info->memory_freq_mhz_effective *= ac_memory_ops_per_clock(info->vram_type);

   info->pa_sc_tile_steering_override = device_info->pa_sc_tile_steering_override;
   info->max_render_backends = device_info->num_rb_pipes;
   /* The value returned by the kernel driver was wrong. */
   if (info->family == CHIP_KAVERI)
      info->max_render_backends = 2;

   info->clock_crystal_freq = device_info->gpu_counter_freq;
   if (!info->clock_crystal_freq) {
      fprintf(stderr, "amdgpu: clock crystal frequency is 0, timestamps will be wrong\n");
      info->clock_crystal_freq = 1;
   }

   info->tcc_rb_non_coherent = info->gfx_level < GFX12 &&
                               !util_is_power_of_two_or_zero(info->num_tcc_blocks) &&
                               info->num_rb != info->num_tcc_blocks;
   info->cp_sdma_ge_use_system_memory_scope = info->gfx_level == GFX12;
   info->cp_dma_use_L2 = info->gfx_level >= GFX7 && !info->cp_sdma_ge_use_system_memory_scope;

   info->sqc_inst_cache_size = device_info->sqc_inst_cache_size * 1024;
   info->sqc_scalar_cache_size = device_info->sqc_data_cache_size * 1024;
   info->num_sqc_per_wgp = device_info->num_sqc_per_wgp;

   /* Get the number of good compute units. */
   info->num_cu = 0;
   for (int i = 0; i < info->max_se; i++) {
      for (int j = 0; j < info->max_sa_per_se; j++) {
         if (info->gfx_level >= GFX11) {
            assert(info->max_sa_per_se <= 2);
            info->cu_mask[i][j] = device_info->cu_bitmap[i % 4][(i / 4) * 2 + j];
         } else if (info->family == CHIP_MI100) {
            /* The CU bitmap in amd gpu info structure is
             * 4x4 size array, and it's usually suitable for Vega
             * ASICs which has 4*2 SE/SA layout.
             * But for MI100, SE/SA layout is changed to 8*1.
             * To mostly reduce the impact, we make it compatible
             * with current bitmap array as below:
             *    SE4 --> cu_bitmap[0][1]
             *    SE5 --> cu_bitmap[1][1]
             *    SE6 --> cu_bitmap[2][1]
             *    SE7 --> cu_bitmap[3][1]
             */
            assert(info->max_sa_per_se == 1);
            info->cu_mask[i][0] = device_info->cu_bitmap[i % 4][i / 4];
         } else {
            info->cu_mask[i][j] = device_info->cu_bitmap[i][j];
         }
         info->num_cu += util_bitcount(info->cu_mask[i][j]);
      }
   }

   if (info->gfx_level >= GFX10_3 && info->max_se > 1) {
      uint32_t enabled_se_mask = 0;

      /* Derive the enabled SE mask from the CU mask. */
      for (unsigned se = 0; se < info->max_se; se++) {
         for (unsigned sa = 0; sa < info->max_sa_per_se; sa++) {
            if (info->cu_mask[se][sa]) {
               enabled_se_mask |= BITFIELD_BIT(se);
               break;
            }
         }
      }
      info->num_se = util_bitcount(enabled_se_mask);

      /* Trim the number of enabled RBs based on the number of enabled SEs because the RB mask
       * might include disabled SEs.
       */
      if (info->gfx_level >= GFX12) {
         unsigned num_rb_per_se = info->max_render_backends / info->max_se;

         for (unsigned se = 0; se < info->max_se; se++) {
            if (!(BITFIELD_BIT(se) & enabled_se_mask))
               info->enabled_rb_mask &= ~(BITFIELD_MASK(num_rb_per_se) << (se * num_rb_per_se));
         }
      }
   } else {
      /* GFX10 and older always enable all SEs because they don't support SE harvesting. */
      info->num_se = info->max_se;
   }

   info->num_rb = util_bitcount64(info->enabled_rb_mask);

   /* On GFX10, only whole WGPs (in units of 2 CUs) can be disabled,
    * and max - min <= 2.
    */
   unsigned cu_group = info->gfx_level >= GFX10 ? 2 : 1;
   info->max_good_cu_per_sa =
      DIV_ROUND_UP(info->num_cu, (info->num_se * info->max_sa_per_se * cu_group)) *
      cu_group;
   info->min_good_cu_per_sa =
      (info->num_cu / (info->num_se * info->max_sa_per_se * cu_group)) * cu_group;

   info->gfx_ib_pad_with_type2 = info->gfx_level == GFX6;

   if (info->gfx_level >= GFX11 && info->gfx_level < GFX12) {
      /* With num_cu = 4 in gfx11 measured power for idle, video playback and observed
       * power savings, hence enable dcc with retile for gfx11 with num_cu >= 4.
       */
       info->use_display_dcc_with_retile_blit = info->num_cu >= 4;
   } else if (info->gfx_level == GFX10_3) {
      /* Displayable DCC with retiling is known to increase power consumption on Raphael
       * and Mendocino, so disable it on the smallest APUs. We need a proof that
       * displayable DCC doesn't regress bigger chips in the same way.
       */
      info->use_display_dcc_with_retile_blit = info->num_cu > 4;
   } else if (info->gfx_level == GFX9 && !info->has_dedicated_vram) {
      if (info->max_render_backends == 1) {
         info->use_display_dcc_unaligned = true;
      } else {
         /* there may be power increase for small APUs with less num_cu. */
         info->use_display_dcc_with_retile_blit = info->num_cu > 4;
      }
   }

   if (info->gfx_level >= GFX12) {
      /* Gfx12 doesn't use pc_lines and pbb_max_alloc_count. */
   } else if (info->gfx_level >= GFX11) {
      info->pc_lines = 1024;
      info->pbb_max_alloc_count = 16; /* minimum is 2, maximum is 256 */
   } else if (info->gfx_level >= GFX9 && info->has_graphics) {
      unsigned pc_lines = 0;

      switch (info->family) {
      case CHIP_VEGA10:
      case CHIP_VEGA12:
      case CHIP_VEGA20:
         pc_lines = 2048;
         break;
      case CHIP_RAVEN:
      case CHIP_RAVEN2:
      case CHIP_RENOIR:
      case CHIP_NAVI10:
      case CHIP_NAVI12:
      case CHIP_GFX1013:
      case CHIP_NAVI21:
      case CHIP_NAVI22:
      case CHIP_NAVI23:
         pc_lines = 1024;
         break;
      case CHIP_NAVI14:
      case CHIP_NAVI24:
         pc_lines = 512;
         break;
      case CHIP_VANGOGH:
      case CHIP_TITAN:
      case CHIP_REMBRANDT:
      case CHIP_RAPHAEL_MENDOCINO:
         pc_lines = 256;
         break;
      default:
         assert(0);
      }

      info->pc_lines = pc_lines;

      if (info->gfx_level >= GFX10) {
         info->pbb_max_alloc_count = pc_lines / 3;
      } else {
         info->pbb_max_alloc_count = MIN2(128, pc_lines / (4 * info->max_se));
      }
   }
}

void ac_fill_tess_info(struct radeon_info *info)
{
   /* This is the size of all TCS outputs in memory per workgroup.
    * Hawaii can't handle num_workgroups > 256 with 8K per workgroup, so use 4K.
    */
   unsigned max_hs_out_vram_dwords_per_wg = info->family == CHIP_HAWAII ? 4096 : 8192;
   unsigned max_hs_out_vram_dwords_enum;
   unsigned max_workgroups_per_se;

   switch (max_hs_out_vram_dwords_per_wg) {
   case 8192:
      max_hs_out_vram_dwords_enum = V_03093C_X_8K_DWORDS;
      break;
   case 4096:
      max_hs_out_vram_dwords_enum = V_03093C_X_4K_DWORDS;
      break;
   case 2048:
      max_hs_out_vram_dwords_enum = V_03093C_X_2K_DWORDS;
      break;
   case 1024:
      max_hs_out_vram_dwords_enum = V_03093C_X_1K_DWORDS;
      break;
   default:
      UNREACHABLE("invalid TCS workgroup size");
   }

   /* Vega10 should limit num_workgroups to 508 (127 per SE)
    * Gfx7 should limit num_workgroups to 508 (127 per SE)
    * Gfx6 should limit num_workgroups to 126 (63 per SE)
    */
   if (info->gfx_level >= GFX11) {
      max_workgroups_per_se = 256;
   } else if (info->gfx_level >= GFX10 ||
              info->family == CHIP_VEGA12 || info->family == CHIP_VEGA20) {
      max_workgroups_per_se = 128;
   } else if (info->gfx_level >= GFX7 && info->family != CHIP_CARRIZO && info->family != CHIP_STONEY) {
      max_workgroups_per_se = 127;
   } else {
      max_workgroups_per_se = 63;
   }

   /* Limit to 4 workgroups per CU for TCS, which exhausts LDS if each workgroup occupies 16KB.
    * Note that the offchip allocation isn't deallocated until the corresponding TES waves finish.
    */
   unsigned num_offchip_wg_per_cu = 4;
   unsigned num_workgroups_per_se = MIN2(num_offchip_wg_per_cu * info->max_good_cu_per_sa *
                                         info->max_sa_per_se, max_workgroups_per_se);
   unsigned num_workgroups = num_workgroups_per_se * info->max_se;

   if (info->gfx_level >= GFX11) {
      /* OFFCHIP_BUFFERING is per SE. */
      info->hs_offchip_param = S_03093C_OFFCHIP_BUFFERING_GFX103(num_workgroups_per_se - 1) |
                               S_03093C_OFFCHIP_GRANULARITY_GFX103(max_hs_out_vram_dwords_enum);
   } else if (info->gfx_level >= GFX10_3) {
      info->hs_offchip_param = S_03093C_OFFCHIP_BUFFERING_GFX103(num_workgroups - 1) |
                               S_03093C_OFFCHIP_GRANULARITY_GFX103(max_hs_out_vram_dwords_enum);
   } else if (info->gfx_level >= GFX7) {
      info->hs_offchip_param = S_03093C_OFFCHIP_BUFFERING_GFX7(num_workgroups -
                                                               (info->gfx_level >= GFX8 ? 1 : 0)) |
                               S_03093C_OFFCHIP_GRANULARITY_GFX7(max_hs_out_vram_dwords_enum);
   } else {
      info->hs_offchip_param = S_0089B0_OFFCHIP_BUFFERING(num_workgroups) |
                               S_0089B0_OFFCHIP_GRANULARITY(max_hs_out_vram_dwords_enum);
   }

   /* The typical size of tess factors of 1 TCS workgroup if all patches are triangles. */
   unsigned typical_tess_factor_size_per_wg = (192 / 3) * 16;
   unsigned num_tess_factor_wg_per_cu = 3;

   info->hs_offchip_workgroup_dw_size = max_hs_out_vram_dwords_per_wg;
   info->tess_offchip_ring_size = num_workgroups * max_hs_out_vram_dwords_per_wg * 4;
   info->tess_factor_ring_size = typical_tess_factor_size_per_wg * num_tess_factor_wg_per_cu *
                                 info->max_good_cu_per_sa * info->max_sa_per_se * info->max_se;
   info->total_tess_ring_size = info->tess_offchip_ring_size + info->tess_factor_ring_size;
}

bool
ac_query_gpu_info(int fd, void *dev_p, struct radeon_info *info,
                  bool require_pci_bus_info, bool compiler_compat_mode)
{
   struct amdgpu_gpu_info amdinfo;
   struct drm_amdgpu_info_device device_info = {0};
   uint32_t vidip_fw_version = 0, vidip_fw_feature = 0;
   uint32_t num_instances = 0;
   int r;
   ac_drm_device *dev = dev_p;

   STATIC_ASSERT(AMDGPU_HW_IP_GFX == AMD_IP_GFX);
   STATIC_ASSERT(AMDGPU_HW_IP_COMPUTE == AMD_IP_COMPUTE);
   STATIC_ASSERT(AMDGPU_HW_IP_DMA == AMD_IP_SDMA);
   STATIC_ASSERT(AMDGPU_HW_IP_UVD == AMD_IP_UVD);
   STATIC_ASSERT(AMDGPU_HW_IP_VCE == AMD_IP_VCE);
   STATIC_ASSERT(AMDGPU_HW_IP_UVD_ENC == AMD_IP_UVD_ENC);
   STATIC_ASSERT(AMDGPU_HW_IP_VCN_DEC == AMD_IP_VCN_DEC);
   STATIC_ASSERT(AMDGPU_HW_IP_VCN_ENC == AMD_IP_VCN_ENC);
   STATIC_ASSERT(AMDGPU_HW_IP_VCN_JPEG == AMD_IP_VCN_JPEG);
   STATIC_ASSERT(AMDGPU_HW_IP_VPE == AMD_IP_VPE);

   if (!handle_env_var_force_family(info))
      return false;

   info->pci.valid = ac_drm_query_pci_bus_info(dev, info) == 0;
   if (require_pci_bus_info && !info->pci.valid) {
      fprintf(stderr, "amdgpu: ac_drm_query_pci_bus_info failed.\n");
      return false;
   }

   assert(info->drm_major == AC_AMDGPU_DRM_MAJOR);
   info->is_amdgpu = true;

   if (info->drm_minor < AC_AMDGPU_DRM_MINOR) {
      fprintf(stderr, "amdgpu: DRM version is %u.%u.%u (< %u.%u); continuing.\n",
              info->drm_major, info->drm_minor, info->drm_patchlevel,
              AC_AMDGPU_DRM_MAJOR, AC_AMDGPU_DRM_MINOR);
   }

   if (ac_drm_device_get_sync_provider(dev)->wait == NULL) {
      fprintf(stderr, "amdgpu: syncobj support is missing but is required.\n");
      return false;
   }

   /* Query hardware and driver information. */
   r = ac_drm_query_gpu_info(dev, &amdinfo);
   if (r) {
      fprintf(stderr, "amdgpu: ac_drm_query_gpu_info failed.\n");
      return false;
   }

   r = ac_drm_query_info(dev, AMDGPU_INFO_DEV_INFO, sizeof(device_info), &device_info);
   if (r) {
      fprintf(stderr, "amdgpu: ac_drm_query_info(dev_info) failed.\n");
      return false;
   }

   info->userq_ip_mask = debug_get_bool_option("AMD_USERQ", false) ? device_info.userq_ip_mask : 0;
   info->userq_ip_mask &= ~BITFIELD_BIT(AMD_IP_SDMA);

   /* Incomplete userq syncobj timeline support until .65 */
   if (info->userq_ip_mask && info->drm_minor < 65) {
      fprintf(stderr, "amdgpu: DRM version is %u.%u.%u, but userq support "
                      "requires 3.65.0 or later.\n",
              info->drm_major, info->drm_minor, info->drm_patchlevel);
      return false;
   }

   for (unsigned ip_type = 0; ip_type < AMD_NUM_IP_TYPES; ip_type++) {
      struct drm_amdgpu_info_hw_ip ip_info = {0};

      r = ac_drm_query_hw_ip_info(dev, ip_type, 0, &ip_info);
      if (r)
         continue;

      if (ac_fill_hw_ip_info(info, &device_info, ip_type, &ip_info)) {
         /* query ip count */
         if (!ac_drm_query_hw_ip_count(dev, ip_type, &num_instances))
            info->ip[ip_type].num_instances = num_instances;
      }
   }

   r = ac_drm_query_firmware_version(dev, AMDGPU_INFO_FW_GFX_ME, 0, 0, &info->me_fw_version,
                                     &info->me_fw_feature);
   if (r) {
      fprintf(stderr, "amdgpu: ac_drm_query_firmware_version(me) failed.\n");
      return false;
   }

   r = ac_drm_query_firmware_version(dev, AMDGPU_INFO_FW_GFX_MEC, 0, 0, &info->mec_fw_version,
                                     &info->mec_fw_feature);
   if (r) {
      fprintf(stderr, "amdgpu: ac_drm_query_firmware_version(mec) failed.\n");
      return false;
   }

   r = ac_drm_query_firmware_version(dev, AMDGPU_INFO_FW_GFX_PFP, 0, 0, &info->pfp_fw_version,
                                     &info->pfp_fw_feature);
   if (r) {
      fprintf(stderr, "amdgpu: ac_drm_query_firmware_version(pfp) failed.\n");
      return false;
   }

   if (info->ip[AMD_IP_VCN_DEC].num_queues || info->ip[AMD_IP_VCN_UNIFIED].num_queues) {
      r = ac_drm_query_firmware_version(dev, AMDGPU_INFO_FW_VCN, 0, 0, &vidip_fw_version, &vidip_fw_feature);
      if (r) {
         fprintf(stderr, "amdgpu: ac_drm_query_firmware_version(vcn) failed.\n");
         return false;
      } else {
         info->vcn_dec_version = (vidip_fw_version & 0x0F000000) >> 24;
         info->vcn_enc_major_version = (vidip_fw_version & 0x00F00000) >> 20;
         info->vcn_enc_minor_version = (vidip_fw_version & 0x000FF000) >> 12;
         info->vcn_fw_revision = (vidip_fw_version & 0x00000FFF);
      }
   } else {
      if (info->ip[AMD_IP_VCE].num_queues) {
         r = ac_drm_query_firmware_version(dev, AMDGPU_INFO_FW_VCE, 0, 0, &vidip_fw_version, &vidip_fw_feature);
         if (r) {
            fprintf(stderr, "amdgpu: ac_drm_query_firmware_version(vce) failed.\n");
            return false;
         } else
            info->vce_fw_version = vidip_fw_version;
      }

      if (info->ip[AMD_IP_UVD].num_queues) {
         r = ac_drm_query_firmware_version(dev, AMDGPU_INFO_FW_UVD, 0, 0, &vidip_fw_version, &vidip_fw_feature);
         if (r) {
            fprintf(stderr, "amdgpu: ac_drm_query_firmware_version(uvd) failed.\n");
            return false;
         } else
            info->uvd_fw_version = vidip_fw_version;
      }
   }

   r = ac_drm_query_sw_info(dev, amdgpu_sw_info_address32_hi, &info->address32_hi);
   if (r) {
      fprintf(stderr, "amdgpu: amdgpu_query_sw_info(address32_hi) failed.\n");
      return false;
   }

   struct drm_amdgpu_memory_info meminfo = {0};

   r = ac_drm_query_info(dev, AMDGPU_INFO_MEMORY, sizeof(meminfo), &meminfo);
   if (r) {
      fprintf(stderr, "amdgpu: ac_drm_query_info(memory) failed.\n");
      return false;
   }

   if (!ac_identify_chip(info, &device_info))
      return false;

   /* Xclipse chips that are not stable yet are refused, so the app falls back to the vendor
    * driver. MESA_XCLIPSE_UNSTABLE=1 or setprop debug.mesa_xclipse_unstable 1 accepts them. */
   if (ac_xclipse_chip_info(info)->unstable) {
      const char *src;
      if (xclipse_knob_int("MESA_XCLIPSE_UNSTABLE", "debug.mesa_xclipse_unstable", &src) <= 0) {
         RADV_LOGI("[XCLIPSE] Xclipse %s is not supported yet (MESA_XCLIPSE_UNSTABLE=1 to try it)",
                   ac_xclipse_chip_info(info)->name);
         return false;
      }
   }

   const char *marketing_name = ac_drm_get_marketing_name(dev);
   strncpy(info->marketing_name, marketing_name ? marketing_name : "AMD Unknown", sizeof(info->marketing_name));

   ac_fill_memory_info(info, &device_info, &meminfo);

   info->has_timeline_syncobj = ac_drm_device_get_sync_provider(dev)->timeline_wait != NULL;
   ac_drm_query_has_vm_always_valid(dev, info);

   ac_fill_hw_info(info, &device_info);

   ac_fill_tiling_info(info, &amdinfo);

   ac_fill_feature_info(info, &device_info);

   info->kernel_has_modifiers = has_modifiers(fd) || (info->is_virtio && fd < 0);

   ac_fill_bug_info(info);

   ac_fill_tess_info(info);

   ac_fill_compiler_info(info, &device_info, compiler_compat_mode);

   ac_fill_video_info(info, dev);

   /* BIG_PAGE is supported since gfx10.3 and requires VRAM. VRAM is only guaranteed
    * with AMDGPU_GEM_CREATE_DISCARDABLE.
    */
   info->discardable_allows_big_page = info->gfx_level >= GFX10_3 && info->gfx_level < GFX12 &&
                                       info->has_dedicated_vram;

   /* The compiler aligns to the same value. */
   info->scratch_wavesize_granularity = info->compiler_info.scratch_wavesize_granularity;
   info->scratch_wavesize_granularity_shift = util_logbase2(info->scratch_wavesize_granularity);

   /* The maximum number of scratch waves. The number is only a function of the number of CUs.
    * It should be large enough to hold at least 1 threadgroup. Use the minimum per-SA CU count.
    *
    * We can decrease the number to make it fit into the infinity cache.
    */
   const unsigned max_waves_per_tg = 32; /* 1024 threads in Wave32 */
   info->max_scratch_waves = MAX2(32 * info->max_good_cu_per_sa * info->max_sa_per_se * info->num_se,
                                  max_waves_per_tg);
   info->has_scratch_base_registers = info->gfx_level >= GFX11 ||
                                      (!info->has_graphics && info->family >= CHIP_GFX940);
   info->max_gflops = (info->gfx_level >= GFX11 ? 256 : 128) * info->num_cu * info->max_gpu_freq_mhz / 1000;
   info->memory_bandwidth_gbps = DIV_ROUND_UP(info->memory_freq_mhz_effective * info->memory_bus_width / 8, 1000);

   info->pcie_gen = device_info.pcie_gen;
   info->pcie_num_lanes = device_info.pcie_num_lanes;

   info->instr_prefetch_distance = !info->has_graphics && info->family >= CHIP_MI200 ? 16 :
                                    info->gfx_level >= GFX10 ? 3 : 0;

   /* Source: https://en.wikipedia.org/wiki/PCI_Express#History_and_revisions */
   switch (info->pcie_gen) {
   case 1:
      info->pcie_bandwidth_mbps = info->pcie_num_lanes * 0.25 * 1024;
      break;
   case 2:
      info->pcie_bandwidth_mbps = info->pcie_num_lanes * 0.5 * 1024;
      break;
   case 3:
      info->pcie_bandwidth_mbps = info->pcie_num_lanes * 0.985 * 1024;
      break;
   case 4:
      info->pcie_bandwidth_mbps = info->pcie_num_lanes * 1.970 * 1024;
      break;
   case 5:
      info->pcie_bandwidth_mbps = info->pcie_num_lanes * 3.940 * 1024;
      break;
   case 6:
      info->pcie_bandwidth_mbps = info->pcie_num_lanes * 7.563 * 1024;
      break;
   case 7:
      info->pcie_bandwidth_mbps = info->pcie_num_lanes * 15.125 * 1024;
      break;
   }

   /* The number of IBs per submit isn't infinite, it depends on the IP type
    * (ie. some initial setup needed for a submit) and the packet size.
    * It can be calculated according to the kernel source code as:
    * (ring->max_dw - emit_frame_size) / emit_ib_size
    */
   r = ac_drm_query_info(dev, AMDGPU_INFO_MAX_IBS,
                         sizeof(info->max_submitted_ibs), info->max_submitted_ibs);
   if (r) {
      /* When the number of IBs can't be queried from the kernel, we choose a
       * rough estimate that should work well (as of kernel 6.3).
       */
      for (unsigned i = 0; i < AMD_NUM_IP_TYPES; ++i)
         info->max_submitted_ibs[i] = 50;

      info->max_submitted_ibs[AMD_IP_GFX] = info->gfx_level >= GFX7 ? 192 : 144;
      info->max_submitted_ibs[AMD_IP_COMPUTE] = 124;
      info->max_submitted_ibs[AMD_IP_VCN_JPEG] = 16;
      for (unsigned i = 0; i < AMD_NUM_IP_TYPES; ++i) {
         /* Clear out max submitted IB count for IPs that have no queues. */
         if (!info->ip[i].num_queues)
            info->max_submitted_ibs[i] = 0;
      }

      /* sgpu has no AMDGPU_INFO_MAX_IBS, and its versions for Linux 6.12 (Xclipse 550 and 960) reject a
       * submission with more than 16 IBs for one queue (MAX_NO_OF_IBS). The limit is used on every
       * Xclipse because the other models can get such a kernel with an update.
       */
      if (info->xclipse_model != AC_XCLIPSE_NONE) {
         for (unsigned i = 0; i < AMD_NUM_IP_TYPES; ++i)
            info->max_submitted_ibs[i] = MIN2(info->max_submitted_ibs[i], 16);
      }
   }

   if (info->gfx_level >= GFX11) {
      unsigned num_prim_exports = 0, num_pos_exports = 0;

      if (info->gfx_level >= GFX12) {
         /* Navi48 results:
          *
          * Without NGG culling:
          * - 1024 is the best for <=4 varyings, though longer GS waves may need more (see below).
          * - 1400 is in between (a tiny bit slower for <=4 varyings, faster for >=6 varyings).
          * - 1900 is the best for >=6 varyings because smaller sizes are throttled by not enough space.
          *
          * With NGG culling:
          * - 1024 is the worst because NGG culling has longer GS waves, so it needs more space to
          *   prevent getting throttled even if it doesn't end up using it. gs_alloc_req doesn't
          *   deallocate the unused portion.
          * - 1400 is the best for <=4 varyings.
          * - 1900 is the best for >=6 varyings.
          */
         info->attribute_ring_size_per_se = 1400 * 1024;
         num_prim_exports = 16368; /* also includes gs_alloc_req */
         num_pos_exports = 16384;
      } else if (info->l3_cache_size_mb) {
         info->attribute_ring_size_per_se = 1400 * 1024;
      } else {
         assert(info->num_se == 1);

         if (info->l2_cache_size >= 2 * 1024 * 1024)
            info->attribute_ring_size_per_se = 768 * 1024;
         else
            info->attribute_ring_size_per_se = info->l2_cache_size / 2;
      }

      /* The size must be aligned to 64K per SE and must be at most 16M in total. */
      info->attribute_ring_size_per_se = align(info->attribute_ring_size_per_se, 64 * 1024);
      assert(info->attribute_ring_size_per_se * info->max_se <= 16 * 1024 * 1024);

      /* Compute the pos and prim ring sizes and offsets. */
      info->pos_ring_size_per_se = align(num_pos_exports * 16, 32);
      info->prim_ring_size_per_se = align(num_prim_exports * 4, 32);
      assert(info->gfx_level >= GFX12 ||
             (!info->pos_ring_size_per_se && !info->prim_ring_size_per_se));

      uint32_t max_se_squared = info->max_se * info->max_se;
      uint32_t attribute_ring_size = info->attribute_ring_size_per_se * info->max_se;
      uint32_t pos_ring_size = align(info->pos_ring_size_per_se * max_se_squared, 64 * 1024);
      uint32_t prim_ring_size = align(info->prim_ring_size_per_se * max_se_squared, 64 * 1024);

      info->pos_ring_offset = attribute_ring_size;
      info->prim_ring_offset = info->pos_ring_offset + pos_ring_size;
      info->total_attribute_pos_prim_ring_size = info->prim_ring_offset + prim_ring_size;
   }

   if (info->gfx_level >= GFX11 && (info->userq_ip_mask & (1 << AMD_IP_GFX))) {
      struct drm_amdgpu_info_uq_metadata fw_info;

      r = ac_drm_query_uq_fw_area_info(dev, AMDGPU_HW_IP_GFX, 0, &fw_info);
      if (r) {
         fprintf(stderr, "amdgpu: amdgpu_query_uq_fw_area_info() gfx failed.\n");
         return false;
      }

      info->fw_based_mcbp.shadow_size = fw_info.gfx.shadow_size;
      info->fw_based_mcbp.shadow_alignment = fw_info.gfx.shadow_alignment;
      info->fw_based_mcbp.csa_size = fw_info.gfx.csa_size;
      info->fw_based_mcbp.csa_alignment = fw_info.gfx.csa_alignment;
   }
   if (info->gfx_level >= GFX11 && (info->userq_ip_mask & (1 << AMD_IP_COMPUTE))) {
      struct drm_amdgpu_info_uq_metadata fw_info;

      r = ac_drm_query_uq_fw_area_info(dev, AMDGPU_HW_IP_COMPUTE, 0, &fw_info);
      if (r) {
         fprintf(stderr, "amdgpu: amdgpu_query_uq_fw_area_info() compute failed.\n");
         return false;
      }

      info->fw_based_mcbp.eop_size = fw_info.compute.eop_size;
      info->fw_based_mcbp.eop_alignment = fw_info.compute.eop_alignment;
   }
   if (info->gfx_level >= GFX11 && (info->userq_ip_mask & (1 << AMD_IP_SDMA))) {
      struct drm_amdgpu_info_uq_metadata fw_info;

      r = ac_drm_query_uq_fw_area_info(dev, AMDGPU_HW_IP_DMA, 0, &fw_info);
      if (r) {
         fprintf(stderr, "amdgpu: amdgpu_query_uq_fw_area_info() sdma failed.\n");
         return false;
      }

      info->fw_based_mcbp.sdma_csa_size = fw_info.sdma.csa_size;
      info->fw_based_mcbp.sdma_csa_alignment = fw_info.sdma.csa_alignment;
   }

   set_custom_cu_en_mask(info);

   if (info->gfx_level >= GFX9) {
      info->se_tile_repeat = 32 * info->max_se;
   } else {
      ac_get_raster_config(info, &info->pa_sc_raster_config,
                           &info->pa_sc_raster_config_1, &info->se_tile_repeat);
   }

   if (info->compiler_info.has_smem_with_null_prt_bug) {
      /* Query the PRT control bit that determines whether a VA is in the
       * "LOW" or "HIGH" address space. This is needed to implement the SMEM
       * with NULL PRT workaround.
       */
      r = ac_drm_query_sw_info(dev, amdgpu_sw_info_address_prt_wa_control_bit, &info->address_prt_wa_control_bit);
      if (r) {
         fprintf(stderr, "amdgpu: amdgpu_query_sw_info(amdgpu_sw_info_address_prt_wa_control_bit) failed.\n");
         return false;
      }
   }

   const char *ib_filename = debug_get_option("AMD_PARSE_IB", NULL);
   if (ib_filename) {
      FILE *f = fopen(ib_filename, "r");
      if (f) {
         fseek(f, 0, SEEK_END);
         size_t size = ftell(f);
         uint32_t *ib = (uint32_t *)malloc(size);
         fseek(f, 0, SEEK_SET);
         size_t n_read = fread(ib, 1, size, f);
         fclose(f);

         if (n_read != size) {
            fprintf(stderr, "failed to read %zu bytes from '%s'\n", size, ib_filename);
            exit(1);
         }

         struct ac_ib_parser ib_parser = {
            .f = stdout,
            .ib = ib,
            .num_dw = size / 4,
            .gfx_level = info->gfx_level,
            .family = info->family,
            .ip_type = AMD_IP_GFX,
         };

         ac_parse_ib(&ib_parser, "IB");
         free(ib);
         exit(0);
      }
   }
   return true;
}

void ac_compute_driver_uuid(char *uuid, size_t size)
{
   char amd_uuid[] = "AMD-MESA-DRV";

   assert(size >= sizeof(amd_uuid));

   memset(uuid, 0, size);
   strncpy(uuid, amd_uuid, size);
}

void ac_compute_device_uuid(const struct radeon_info *info, char *uuid, size_t size)
{
   uint32_t *uint_uuid = (uint32_t *)uuid;

   assert(size >= sizeof(uint32_t) * 4);

   /**
    * Use the device info directly instead of using a hash. GL/VK UUIDs
    * are 16 byte vs N bytes for a hash, and the truncation that would be
    * required would get rid of part of the little entropy we have.
    * */
   memset(uuid, 0, size);
   if (!info->pci.valid) {
      fprintf(stderr,
              "ac_compute_device_uuid's output is based on invalid pci bus info.\n");
   }
   uint_uuid[0] = info->pci.domain;
   uint_uuid[1] = info->pci.bus;
   uint_uuid[2] = info->pci.dev;
   uint_uuid[3] = info->pci.func;
}

static void ac_print_gpu_modifiers(FILE *f, const struct radeon_info *const info,
                                   const enum pipe_format format)
{
   const uint32_t bpp = util_format_get_blocksizebits(format);
   struct ac_modifier_options modifier_options = {
      .dcc = true,
      .dcc_retile = true,
   };
   uint64_t modifiers[256];
   unsigned modifier_count = ARRAY_SIZE(modifiers);

   /* Get the number of modifiers. */
   if (ac_get_supported_modifiers(info, &modifier_options, format,
                                  &modifier_count, modifiers)) {
      if (modifier_count)
         fprintf(f, "Modifiers (%u bpp):\n", bpp);

      for (unsigned i = 0; i < modifier_count; i++) {
         char *name = drmGetFormatModifierName(modifiers[i]);

         fprintf(f, "    0x%" PRIx64 " - %s\n", modifiers[i], name);
         free(name);
      }
   }
}

const char *ac_get_gpu_display_name(const struct radeon_info *info)
{
   const char *codename = ac_xclipse_chip_info(info)->codename;
   return codename ? codename : ac_get_family_name(info->family);
}

void ac_print_gpu_info(FILE *f, const struct radeon_info *info, int fd)
{
   fprintf(f, "Device info:\n");
   fprintf(f, "    name = %s\n", ac_get_family_name(info->family));
   fprintf(f, "    marketing_name = %s\n", info->marketing_name);

   char proc_fd[32];
   char dev_filename[32] = {0};
   snprintf(proc_fd, sizeof(proc_fd), "/proc/self/fd/%u", fd);
   if (readlink(proc_fd, dev_filename, sizeof(dev_filename) - 1) != -1)
      fprintf(f, "    dev_filename = %s\n", dev_filename);

   fprintf(f, "    num_se = %i\n", info->num_se);
   fprintf(f, "    num_rb = %i\n", info->num_rb);
   fprintf(f, "    num_cu = %i\n", info->num_cu);
   fprintf(f, "    max_gpu_freq = %i MHz\n", info->max_gpu_freq_mhz);
   fprintf(f, "    max_gflops = %u GFLOPS\n", info->max_gflops);

   if (info->sqc_inst_cache_size) {
      fprintf(f, "    sqc_inst_cache_size = %i KB (%u per WGP)\n",
              DIV_ROUND_UP(info->sqc_inst_cache_size, 1024), info->num_sqc_per_wgp);
   }
   if (info->sqc_scalar_cache_size) {
      fprintf(f, "    sqc_scalar_cache_size = %i KB (%u per WGP)\n",
              DIV_ROUND_UP(info->sqc_scalar_cache_size, 1024), info->num_sqc_per_wgp);
   }

   fprintf(f, "    tcp_cache_size = %i KB\n", DIV_ROUND_UP(info->tcp_cache_size, 1024));

   if (info->gfx_level >= GFX10 && info->gfx_level < GFX12)
      fprintf(f, "    l1_cache_size = %i KB\n", DIV_ROUND_UP(info->l1_cache_size, 1024));

   fprintf(f, "    l2_cache_size = %i KB\n", DIV_ROUND_UP(info->l2_cache_size, 1024));

   if (info->l3_cache_size_mb)
      fprintf(f, "    l3_cache_size = %i MB\n", info->l3_cache_size_mb);

   fprintf(f, "    memory_channels = %u (TCC blocks)\n", info->num_tcc_blocks);
   fprintf(f, "    memory_size = %u GB (%u MB)\n",
           DIV_ROUND_UP(info->vram_size_kb, (1024 * 1024)),
           DIV_ROUND_UP(info->vram_size_kb, 1024));
   fprintf(f, "    memory_freq = %u GHz\n", DIV_ROUND_UP(info->memory_freq_mhz_effective, 1000));
   fprintf(f, "    memory_bus_width = %u bits\n", info->memory_bus_width);
   fprintf(f, "    memory_bandwidth = %u GB/s\n", info->memory_bandwidth_gbps);
   fprintf(f, "    pcie_gen = %u\n", info->pcie_gen);
   fprintf(f, "    pcie_num_lanes = %u\n", info->pcie_num_lanes);
   fprintf(f, "    pcie_bandwidth = %1.1f GB/s\n", info->pcie_bandwidth_mbps / 1024.0);
   fprintf(f, "    clock_crystal_freq = %i KHz\n", info->clock_crystal_freq);

   for (unsigned i = 0; i < AMD_NUM_IP_TYPES; i++) {
      if (info->ip[i].num_queues) {
         fprintf(f, "    IP %-7s %2u.%u \tqueues:%u \talign:%u \tpad_dw:0x%x\n",
                 ac_get_ip_type_string(info, i),
                 info->ip[i].ver_major, info->ip[i].ver_minor, info->ip[i].num_queues,
                 info->ip[i].ib_alignment, info->ip[i].ib_pad_dw_mask);
      }
   }

   fprintf(f, "Identification:\n");
   if (info->pci.valid)
      fprintf(f, "    pci (domain:bus:dev.func): %04x:%02x:%02x.%x\n", info->pci.domain, info->pci.bus,
              info->pci.dev, info->pci.func);
   else
      fprintf(f, "    pci (domain:bus:dev.func): unknown\n");
   fprintf(f, "    pci_id = 0x%x\n", info->pci_id);
   fprintf(f, "    pci_rev_id = 0x%x\n", info->pci_rev_id);
   fprintf(f, "    family = %i\n", info->family);
   fprintf(f, "    gfx_level = %i\n", info->gfx_level);
   fprintf(f, "    family_id = %i\n", info->family_id);
   fprintf(f, "    chip_external_rev = %i\n", info->chip_external_rev);
   fprintf(f, "    chip_rev = %i\n", info->chip_rev);

   fprintf(f, "Flags:\n");
   fprintf(f, "    has_graphics = %i\n", info->has_graphics);
   fprintf(f, "    has_clear_state = %u\n", info->has_clear_state);
   fprintf(f, "    has_distributed_tess = %u\n", info->has_distributed_tess);
   fprintf(f, "    has_dcc_constant_encode = %u\n", info->has_dcc_constant_encode);
   fprintf(f, "    has_rbplus = %u\n", info->has_rbplus);
   fprintf(f, "    rbplus_allowed = %u\n", info->rbplus_allowed);
   fprintf(f, "    has_load_ctx_reg_pkt = %u\n", info->has_load_ctx_reg_pkt);
   fprintf(f, "    has_out_of_order_rast = %u\n", info->has_out_of_order_rast);
   fprintf(f, "    cpdma_prefetch_writes_memory = %u\n", info->cpdma_prefetch_writes_memory);
   fprintf(f, "    has_gfx9_scissor_bug = %i\n", info->has_gfx9_scissor_bug);
   fprintf(f, "    has_htile_stencil_mipmap_bug = %i\n", info->has_htile_stencil_mipmap_bug);
   fprintf(f, "    has_htile_tc_z_clear_bug_without_stencil = %i\n", info->has_htile_tc_z_clear_bug_without_stencil);
   fprintf(f, "    has_htile_tc_z_clear_bug_with_stencil = %i\n", info->has_htile_tc_z_clear_bug_with_stencil);
   fprintf(f, "    has_small_prim_filter_sample_loc_bug = %i\n", info->has_small_prim_filter_sample_loc_bug);
   fprintf(f, "    has_pops_missed_overlap_bug = %i\n", info->has_pops_missed_overlap_bug);
   fprintf(f, "    has_32bit_predication = %i\n", info->has_32bit_predication);
   fprintf(f, "    has_image_opcodes = %i\n", info->has_image_opcodes);
   fprintf(f, "    never_stop_sq_perf_counters = %i\n", info->never_stop_sq_perf_counters);
   fprintf(f, "    has_sqtt_rb_harvest_bug = %i\n", info->has_sqtt_rb_harvest_bug);
   fprintf(f, "    has_sqtt_auto_flush_mode_bug = %i\n", info->has_sqtt_auto_flush_mode_bug);
   fprintf(f, "    never_send_perfcounter_stop = %i\n", info->never_send_perfcounter_stop);
   fprintf(f, "    discardable_allows_big_page = %i\n", info->discardable_allows_big_page);
   fprintf(f, "    has_taskmesh_indirect0_bug = %i\n", info->has_taskmesh_indirect0_bug);
   fprintf(f, "    has_set_context_pairs = %i\n", info->has_set_context_pairs);
   fprintf(f, "    has_set_context_pairs_packed = %i\n", info->has_set_context_pairs_packed);
   fprintf(f, "    has_set_sh_pairs = %i\n", info->has_set_sh_pairs);
   fprintf(f, "    has_set_sh_pairs_packed = %i\n", info->has_set_sh_pairs_packed);
   fprintf(f, "    has_set_uconfig_pairs = %i\n", info->has_set_uconfig_pairs);
   fprintf(f, "    has_smem_partial_oob_access_bug = %i\n", info->has_smem_partial_oob_access_bug);
   fprintf(f, "    has_out_of_order_uncached_l2 = %i\n", info->has_out_of_order_uncached_l2);
   fprintf(f, "    has_cp_dma_unaligned_copy_perf_issue = %i\n", info->has_cp_dma_unaligned_copy_perf_issue);

   if (info->gfx_level < GFX12) {
      fprintf(f, "Display features:\n");
      fprintf(f, "    use_display_dcc_unaligned = %u\n", info->use_display_dcc_unaligned);
      fprintf(f, "    use_display_dcc_with_retile_blit = %u\n", info->use_display_dcc_with_retile_blit);
   }

   fprintf(f, "Memory info:\n");
   fprintf(f, "    pte_fragment_size = %u\n", info->pte_fragment_size);
   fprintf(f, "    gart_page_size = %u\n", info->gart_page_size);
   fprintf(f, "    gart_size = %i MB\n", (int)DIV_ROUND_UP(info->gart_size_kb, 1024));
   fprintf(f, "    vram_size = %i MB\n", (int)DIV_ROUND_UP(info->vram_size_kb, 1024));
   fprintf(f, "    vram_vis_size = %i MB\n", (int)DIV_ROUND_UP(info->vram_vis_size_kb, 1024));
   fprintf(f, "    vram_type = %i\n", info->vram_type);
   fprintf(f, "    max_heap_size_kb = %i MB\n", (int)DIV_ROUND_UP(info->max_heap_size_kb, 1024));
   fprintf(f, "    min_alloc_size = %u\n", info->min_alloc_size);
   fprintf(f, "    address32_hi = 0x%x\n", info->address32_hi);
   fprintf(f, "    has_dedicated_vram = %u\n", info->has_dedicated_vram);
   fprintf(f, "    all_vram_visible = %u\n", info->all_vram_visible);
   fprintf(f, "    high_va_offset = %" PRIx64 "\n", info->high_va_offset);
   fprintf(f, "    high_va_max = %" PRIx64 "\n", info->high_va_max);
   fprintf(f, "    virtual_address_max = %" PRIx64 "\n", info->virtual_address_max);
   fprintf(f, "    virtual_address_alignment = %" PRIx64 "\n", info->virtual_address_alignment);
   fprintf(f, "    max_tcc_blocks = %i\n", info->max_tcc_blocks);
   fprintf(f, "    tcc_cache_line_size = %u\n", info->tcc_cache_line_size);
   fprintf(f, "    tcc_rb_non_coherent = %u\n", info->tcc_rb_non_coherent);
   fprintf(f, "    cp_sdma_ge_use_system_memory_scope = %u\n", info->cp_sdma_ge_use_system_memory_scope);
   fprintf(f, "    pc_lines = %u\n", info->pc_lines);
   fprintf(f, "    lds_alloc_granularity = %i\n", ac_shader_get_lds_alloc_granularity(info->gfx_level));
   fprintf(f, "    max_memory_clock = %i MHz\n", info->memory_freq_mhz);

   fprintf(f, "CP info:\n");
   fprintf(f, "    gfx_ib_pad_with_type2 = %i\n", info->gfx_ib_pad_with_type2);
   fprintf(f, "    can_chain_ib2 = %i\n", info->can_chain_ib2);
   fprintf(f, "    has_cp_dma = %i\n", info->has_cp_dma);
   fprintf(f, "    me_fw_version = %i\n", info->me_fw_version);
   fprintf(f, "    me_fw_feature = %i\n", info->me_fw_feature);
   fprintf(f, "    mec_fw_version = %i\n", info->mec_fw_version);
   fprintf(f, "    mec_fw_feature = %i\n", info->mec_fw_feature);
   fprintf(f, "    pfp_fw_version = %i\n", info->pfp_fw_version);
   fprintf(f, "    pfp_fw_feature = %i\n", info->pfp_fw_feature);

   if (info->gfx_level >= GFX11) {
      fprintf(f, "Userqueue info:\n");
      fprintf(f, "    userq_ip_mask = %x\n", info->userq_ip_mask);
      if (info->userq_ip_mask & (1 << AMD_IP_GFX)) {
         fprintf(f, "    gfx shadow_size = %u\n", info->fw_based_mcbp.shadow_size);
         fprintf(f, "    gfx shadow_alignment = %u\n", info->fw_based_mcbp.shadow_alignment);
         fprintf(f, "    gfx csa_size = %u\n", info->fw_based_mcbp.csa_size);
         fprintf(f, "    gfx csa_alignment = %u\n", info->fw_based_mcbp.csa_alignment);
      }
      if (info->userq_ip_mask & (1 << AMD_IP_COMPUTE)) {
         fprintf(f, "    compute eop_size = %u\n", info->fw_based_mcbp.eop_size);
         fprintf(f, "    compute eop_alignment = %u\n", info->fw_based_mcbp.eop_alignment);
      }
      if (info->userq_ip_mask & (1 << AMD_IP_SDMA)) {
         fprintf(f, "    sdma csa_size = %u\n", info->fw_based_mcbp.sdma_csa_size);
         fprintf(f, "    sdma csa_alignment = %u\n", info->fw_based_mcbp.sdma_csa_alignment);
      }
   }

   fprintf(f, "Multimedia info:\n");
   if (info->ip[AMD_IP_VCN_DEC].num_queues || info->ip[AMD_IP_VCN_UNIFIED].num_queues) {
      if (info->family >= CHIP_NAVI31 || info->family == CHIP_GFX940)
         fprintf(f, "    vcn_unified = %u\n", info->ip[AMD_IP_VCN_UNIFIED].num_instances);
      else {
         fprintf(f, "    vcn_decode = %u\n", info->ip[AMD_IP_VCN_DEC].num_instances);
         fprintf(f, "    vcn_encode = %u\n", info->ip[AMD_IP_VCN_ENC].num_instances);
      }
      fprintf(f, "    vcn_enc_major_version = %u\n", info->vcn_enc_major_version);
      fprintf(f, "    vcn_enc_minor_version = %u\n", info->vcn_enc_minor_version);
      fprintf(f, "    vcn_dec_version = %u\n", info->vcn_dec_version);
   } else if (info->ip[AMD_IP_VCE].num_queues) {
      fprintf(f, "    vce_encode = %u\n", info->ip[AMD_IP_VCE].num_queues);
      fprintf(f, "    vce_fw_version = %u\n", info->vce_fw_version);
      fprintf(f, "    vce_harvest_config = %i\n", info->vce_harvest_config);
   } else if (info->ip[AMD_IP_UVD].num_queues)
      fprintf(f, "    uvd_fw_version = %u\n", info->uvd_fw_version);

   if (info->ip[AMD_IP_VCN_JPEG].num_queues)
      fprintf(f, "    jpeg_decode = %u\n", info->ip[AMD_IP_VCN_JPEG].num_instances);

   if (info->ip[AMD_IP_VPE].num_queues)
      fprintf(f, "    vpe = %u\n", info->ip[AMD_IP_VPE].num_instances);

   ac_print_video_info(f, info);

   fprintf(f, "Kernel & winsys capabilities:\n");
   fprintf(f, "    drm = %i.%i.%i\n", info->drm_major, info->drm_minor, info->drm_patchlevel);
   fprintf(f, "    has_userptr = %i\n", info->has_userptr);
   fprintf(f, "    has_timeline_syncobj = %u\n", info->has_timeline_syncobj);
   fprintf(f, "    has_vm_always_valid = %u\n", info->has_vm_always_valid);
   fprintf(f, "    has_eqaa_surface_allocator = %u\n", info->has_eqaa_surface_allocator);
   fprintf(f, "    has_sparse = %u\n", info->has_sparse);
   fprintf(f, "    has_kernelq_reg_shadowing = %u\n", info->has_kernelq_reg_shadowing);
   fprintf(f, "    has_tmz_support = %u\n", info->has_tmz_support);
   fprintf(f, "    has_trap_handler_support = %u\n", info->has_trap_handler_support);
   for (unsigned i = 0; i < AMD_NUM_IP_TYPES; i++) {
      if (info->max_submitted_ibs[i]) {
         fprintf(f, "    IP %-7s max_submitted_ibs = %u\n", ac_get_ip_type_string(info, i),
                 info->max_submitted_ibs[i]);
      }
   }
   fprintf(f, "    kernel_has_modifiers = %u\n", info->kernel_has_modifiers);

   fprintf(f, "Shader core info:\n");
   for (unsigned i = 0; i < info->max_se; i++) {
      for (unsigned j = 0; j < info->max_sa_per_se; j++) {
         fprintf(f, "    cu_mask[SE%u][SA%u] = 0x%x \t(%u)\tCU_EN = 0x%x\n", i, j,
                 info->cu_mask[i][j], util_bitcount(info->cu_mask[i][j]),
                 info->spi_cu_en & BITFIELD_MASK(util_bitcount(info->cu_mask[i][j])));
      }
   }
   fprintf(f, "    spi_cu_en_has_effect = %i\n", info->spi_cu_en_has_effect);
   fprintf(f, "    max_good_cu_per_sa = %i\n", info->max_good_cu_per_sa);
   fprintf(f, "    min_good_cu_per_sa = %i\n", info->min_good_cu_per_sa);
   fprintf(f, "    max_se = %i\n", info->max_se);
   fprintf(f, "    max_sa_per_se = %i\n", info->max_sa_per_se);
   fprintf(f, "    num_cu_per_sh = %i\n", info->num_cu_per_sh);
   fprintf(f, "    max_scratch_waves = %i\n", info->max_scratch_waves);
   fprintf(f, "    has_scratch_base_registers = %i\n", info->has_scratch_base_registers);

   fprintf(f, "Compiler info:\n");
   fprintf(f, "    max_waves_per_simd = %i\n", info->compiler_info.max_waves_per_simd);
   fprintf(f, "    num_physical_sgprs_per_simd = %i\n",
           info->compiler_info.num_physical_sgprs_per_simd);
   fprintf(f, "    num_physical_wave64_vgprs_per_simd = %i\n",
           info->compiler_info.num_physical_wave64_vgprs_per_simd);
   fprintf(f, "    num_simd_per_compute_unit = %i\n",
           info->compiler_info.num_simd_per_compute_unit);
   fprintf(f, "    min_sgpr_alloc = %i\n", info->compiler_info.min_sgpr_alloc);
   fprintf(f, "    max_sgpr_alloc = %i\n", info->compiler_info.max_sgpr_alloc);
   fprintf(f, "    sgpr_alloc_granularity = %i\n", info->compiler_info.sgpr_alloc_granularity);
   fprintf(f, "    min_wave64_vgpr_alloc = %i\n", info->compiler_info.min_wave64_vgpr_alloc);
   fprintf(f, "    max_vgpr_alloc = %i\n", info->compiler_info.max_vgpr_alloc);
   fprintf(f, "    wave64_vgpr_alloc_granularity = %i\n",
           info->compiler_info.wave64_vgpr_alloc_granularity);
   fprintf(f, "    lds_size_per_workgroup = %u\n", info->compiler_info.lds_size_per_workgroup);
   fprintf(f, "    has_lds_bank_count_16 = %i\n", info->compiler_info.has_lds_bank_count_16);
   fprintf(f, "    has_sram_ecc_enabled = %i\n", info->compiler_info.has_sram_ecc_enabled);
   fprintf(f, "    has_point_sample_accel = %i\n", info->compiler_info.has_point_sample_accel);
   fprintf(f, "    has_fast_fma32 = %i\n", info->compiler_info.has_fast_fma32);
   fprintf(f, "    has_fma_mix = %i\n", info->compiler_info.has_fma_mix);
   fprintf(f, "    has_mad32 = %i\n", info->compiler_info.has_mad32);
   fprintf(f, "    has_packed_math_16bit = %i\n", info->compiler_info.has_packed_math_16bit);
   fprintf(f, "    has_accelerated_dot_product = %i\n", info->compiler_info.has_accelerated_dot_product);
   fprintf(f, "    has_image_bvh_intersect_ray = %i\n", info->compiler_info.has_image_bvh_intersect_ray);
   fprintf(f, "    has_ngg_passthru_no_msg = %i\n", info->compiler_info.has_ngg_passthru_no_msg);
   fprintf(f, "    local_invocation_ids_packed = %i\n", info->compiler_info.local_invocation_ids_packed);
   fprintf(f, "    has_3d_cube_border_color_mipmap = %i\n", info->compiler_info.has_3d_cube_border_color_mipmap);
   fprintf(f, "    conformant_trunc_coord = %i\n", info->compiler_info.conformant_trunc_coord);
   fprintf(f, "    has_attr_ring = %i\n", info->compiler_info.has_attr_ring);
   fprintf(f, "    smaller_tcs_workgroups = %i\n", info->compiler_info.smaller_tcs_workgroups);
   fprintf(f, "    has_gfx6_mrt_export_bug = %i\n", info->compiler_info.has_gfx6_mrt_export_bug);
   fprintf(f, "    has_lbpw_tcs_wg_bug = %i\n", info->compiler_info.has_lbpw_tcs_wg_bug);
   fprintf(f, "    has_vtx_format_alpha_adjust_bug = %i\n", info->compiler_info.has_vtx_format_alpha_adjust_bug);
   fprintf(f, "    has_smem_oob_access_bug = %i\n", info->compiler_info.has_smem_oob_access_bug);
   fprintf(f, "    has_image_load_dcc_bug = %i\n", info->compiler_info.has_image_load_dcc_bug);
   fprintf(f, "    has_ls_vgpr_init_bug = %i\n", info->compiler_info.has_ls_vgpr_init_bug);
   fprintf(f, "    has_cb_lt16bit_int_clamp_bug = %i\n", info->compiler_info.has_cb_lt16bit_int_clamp_bug);
   fprintf(f, "    has_vrs_frag_pos_z_bug = %i\n", info->compiler_info.has_vrs_frag_pos_z_bug);
   fprintf(f, "    has_ngg_fully_culled_bug = %i\n", info->compiler_info.has_ngg_fully_culled_bug);
   fprintf(f, "    has_attr_ring_wait_bug = %i\n", info->compiler_info.has_attr_ring_wait_bug);
   fprintf(f, "    has_primid_instancing_bug = %i\n", info->compiler_info.has_primid_instancing_bug);
   fprintf(f, "    has_cs_regalloc_hang_bug = %i\n", info->compiler_info.has_cs_regalloc_hang_bug);
   fprintf(f, "    has_smem_with_null_prt_bug = %i\n", info->compiler_info.has_smem_with_null_prt_bug);

   fprintf(f, "Ring info:\n");
   if (info->gfx_level >= GFX11) {
      fprintf(f, "    attribute_ring_size_per_se = %u KB\n",
              DIV_ROUND_UP(info->attribute_ring_size_per_se, 1024));
      if (info->gfx_level >= GFX12) {
         fprintf(f, "    pos_ring_size_per_se = %u KB\n", DIV_ROUND_UP(info->pos_ring_size_per_se, 1024));
         fprintf(f, "    prim_ring_size_per_se = %u KB\n", DIV_ROUND_UP(info->prim_ring_size_per_se, 1024));
      }
      fprintf(f, "    total_attribute_pos_prim_ring_size = %u KB\n",
              DIV_ROUND_UP(info->total_attribute_pos_prim_ring_size, 1024));
   }
   fprintf(f, "    hs_offchip_workgroup_size = %u B\n", info->hs_offchip_workgroup_dw_size * 4);
   fprintf(f, "    tess_factor_ring_size = %u KB\n", DIV_ROUND_UP(info->tess_factor_ring_size, 1024));
   fprintf(f, "    tess_offchip_ring_size = %u KB\n", DIV_ROUND_UP(info->tess_offchip_ring_size, 1024));
   fprintf(f, "Render backend info:\n");
   fprintf(f, "    pa_sc_tile_steering_override = 0x%x\n", info->pa_sc_tile_steering_override);
   fprintf(f, "    max_render_backends = %i\n", info->max_render_backends);
   fprintf(f, "    num_tile_pipes = %i\n", info->num_tile_pipes);
   fprintf(f, "    enabled_rb_mask = 0x%" PRIx64 "\n", info->enabled_rb_mask);
   fprintf(f, "    max_alignment = %u\n", (unsigned)info->max_alignment);
   fprintf(f, "    pbb_max_alloc_count = %u\n", info->pbb_max_alloc_count);

   fprintf(f, "GB_ADDR_CONFIG: 0x%08x\n", info->gb_addr_config);
   if (info->gfx_level >= GFX12) {
      fprintf(f, "    num_pipes = %u\n", 1 << G_0098F8_NUM_PIPES(info->gb_addr_config));
      fprintf(f, "    pipe_interleave_size = %u\n",
              256 << G_0098F8_PIPE_INTERLEAVE_SIZE_GFX9(info->gb_addr_config));
      fprintf(f, "    num_pkrs = %u\n", 1 << G_0098F8_NUM_PKRS(info->gb_addr_config));
   } else if (info->gfx_level >= GFX10) {
      fprintf(f, "    num_pipes = %u\n", 1 << G_0098F8_NUM_PIPES(info->gb_addr_config));
      fprintf(f, "    pipe_interleave_size = %u\n",
              256 << G_0098F8_PIPE_INTERLEAVE_SIZE_GFX9(info->gb_addr_config));
      fprintf(f, "    max_compressed_frags = %u\n",
              1 << G_0098F8_MAX_COMPRESSED_FRAGS(info->gb_addr_config));
      if (info->gfx_level >= GFX10_3)
         fprintf(f, "    num_pkrs = %u\n", 1 << G_0098F8_NUM_PKRS(info->gb_addr_config));
   } else if (info->gfx_level == GFX9) {
      fprintf(f, "    num_pipes = %u\n", 1 << G_0098F8_NUM_PIPES(info->gb_addr_config));
      fprintf(f, "    pipe_interleave_size = %u\n",
              256 << G_0098F8_PIPE_INTERLEAVE_SIZE_GFX9(info->gb_addr_config));
      fprintf(f, "    max_compressed_frags = %u\n",
              1 << G_0098F8_MAX_COMPRESSED_FRAGS(info->gb_addr_config));
      fprintf(f, "    bank_interleave_size = %u\n",
              1 << G_0098F8_BANK_INTERLEAVE_SIZE(info->gb_addr_config));
      fprintf(f, "    num_banks = %u\n", 1 << G_0098F8_NUM_BANKS(info->gb_addr_config));
      fprintf(f, "    shader_engine_tile_size = %u\n",
              16 << G_0098F8_SHADER_ENGINE_TILE_SIZE(info->gb_addr_config));
      fprintf(f, "    num_shader_engines = %u\n",
              1 << G_0098F8_NUM_SHADER_ENGINES_GFX9(info->gb_addr_config));
      fprintf(f, "    num_gpus = %u (raw)\n", G_0098F8_NUM_GPUS_GFX9(info->gb_addr_config));
      fprintf(f, "    multi_gpu_tile_size = %u (raw)\n",
              G_0098F8_MULTI_GPU_TILE_SIZE(info->gb_addr_config));
      fprintf(f, "    num_rb_per_se = %u\n", 1 << G_0098F8_NUM_RB_PER_SE(info->gb_addr_config));
      fprintf(f, "    row_size = %u\n", 1024 << G_0098F8_ROW_SIZE(info->gb_addr_config));
      fprintf(f, "    num_lower_pipes = %u (raw)\n", G_0098F8_NUM_LOWER_PIPES(info->gb_addr_config));
      fprintf(f, "    se_enable = %u (raw)\n", G_0098F8_SE_ENABLE(info->gb_addr_config));
   } else {
      fprintf(f, "    num_pipes = %u\n", 1 << G_0098F8_NUM_PIPES(info->gb_addr_config));
      fprintf(f, "    pipe_interleave_size = %u\n",
              256 << G_0098F8_PIPE_INTERLEAVE_SIZE_GFX6(info->gb_addr_config));
      fprintf(f, "    bank_interleave_size = %u\n",
              1 << G_0098F8_BANK_INTERLEAVE_SIZE(info->gb_addr_config));
      fprintf(f, "    num_shader_engines = %u\n",
              1 << G_0098F8_NUM_SHADER_ENGINES_GFX6(info->gb_addr_config));
      fprintf(f, "    shader_engine_tile_size = %u\n",
              16 << G_0098F8_SHADER_ENGINE_TILE_SIZE(info->gb_addr_config));
      fprintf(f, "    num_gpus = %u (raw)\n", G_0098F8_NUM_GPUS_GFX6(info->gb_addr_config));
      fprintf(f, "    multi_gpu_tile_size = %u (raw)\n",
              G_0098F8_MULTI_GPU_TILE_SIZE(info->gb_addr_config));
      fprintf(f, "    row_size = %u\n", 1024 << G_0098F8_ROW_SIZE(info->gb_addr_config));
      fprintf(f, "    num_lower_pipes = %u (raw)\n", G_0098F8_NUM_LOWER_PIPES(info->gb_addr_config));
   }

   ac_print_gpu_modifiers(f, info, PIPE_FORMAT_R8G8_UNORM);
   ac_print_gpu_modifiers(f, info, PIPE_FORMAT_R8G8B8A8_UNORM);
   ac_print_gpu_modifiers(f, info, PIPE_FORMAT_R16G16B16A16_UNORM);
}

int ac_get_gs_table_depth(enum amd_gfx_level gfx_level, enum radeon_family family)
{
   if (gfx_level >= GFX9)
      return -1;

   switch (family) {
   case CHIP_OLAND:
   case CHIP_HAINAN:
   case CHIP_KAVERI:
   case CHIP_KABINI:
   case CHIP_ICELAND:
   case CHIP_CARRIZO:
   case CHIP_STONEY:
      return 16;
   case CHIP_TAHITI:
   case CHIP_PITCAIRN:
   case CHIP_VERDE:
   case CHIP_BONAIRE:
   case CHIP_HAWAII:
   case CHIP_TONGA:
   case CHIP_FIJI:
   case CHIP_POLARIS10:
   case CHIP_POLARIS11:
   case CHIP_POLARIS12:
   case CHIP_VEGAM:
      return 32;
   default:
      UNREACHABLE("Unknown GPU");
   }
}

void ac_get_raster_config(const struct radeon_info *info, uint32_t *raster_config_p,
                          uint32_t *raster_config_1_p, uint32_t *se_tile_repeat_p)
{
   unsigned raster_config, raster_config_1, se_tile_repeat;

   switch (info->family) {
   /* 1 SE / 1 RB */
   case CHIP_HAINAN:
   case CHIP_KABINI:
   case CHIP_STONEY:
      raster_config = 0x00000000;
      raster_config_1 = 0x00000000;
      break;
   /* 1 SE / 4 RBs */
   case CHIP_VERDE:
      raster_config = 0x0000124a;
      raster_config_1 = 0x00000000;
      break;
   /* 1 SE / 2 RBs (Oland is special) */
   case CHIP_OLAND:
      raster_config = 0x00000082;
      raster_config_1 = 0x00000000;
      break;
   /* 1 SE / 2 RBs */
   case CHIP_KAVERI:
   case CHIP_ICELAND:
   case CHIP_CARRIZO:
      raster_config = 0x00000002;
      raster_config_1 = 0x00000000;
      break;
   /* 2 SEs / 4 RBs */
   case CHIP_BONAIRE:
   case CHIP_POLARIS11:
   case CHIP_POLARIS12:
      raster_config = 0x16000012;
      raster_config_1 = 0x00000000;
      break;
   /* 2 SEs / 8 RBs */
   case CHIP_TAHITI:
   case CHIP_PITCAIRN:
      raster_config = 0x2a00126a;
      raster_config_1 = 0x00000000;
      break;
   /* 4 SEs / 8 RBs */
   case CHIP_TONGA:
   case CHIP_POLARIS10:
      raster_config = 0x16000012;
      raster_config_1 = 0x0000002a;
      break;
   /* 4 SEs / 16 RBs */
   case CHIP_HAWAII:
   case CHIP_FIJI:
   case CHIP_VEGAM:
      raster_config = 0x3a00161a;
      raster_config_1 = 0x0000002e;
      break;
   default:
      fprintf(stderr, "ac: Unknown GPU, using 0 for raster_config\n");
      raster_config = 0x00000000;
      raster_config_1 = 0x00000000;
      break;
   }

   /* drm/radeon on Kaveri is buggy, so disable 1 RB to work around it.
    * This decreases performance by up to 50% when the RB is the bottleneck.
    */
   if (info->family == CHIP_KAVERI && !info->is_amdgpu)
      raster_config = 0x00000000;

   /* Fiji: Old kernels have incorrect tiling config. This decreases
    * RB performance by 25%. (it disables 1 RB in the second packer)
    */
   if (info->family == CHIP_FIJI && info->cik_macrotile_mode_array[0] == 0x000000e8) {
      raster_config = 0x16000012;
      raster_config_1 = 0x0000002a;
   }

   unsigned se_width = 8 << G_028350_SE_XSEL_GFX6(raster_config);
   unsigned se_height = 8 << G_028350_SE_YSEL_GFX6(raster_config);

   /* I don't know how to calculate this, though this is probably a good guess. */
   se_tile_repeat = MAX2(se_width, se_height) * info->max_se;

   *raster_config_p = raster_config;
   *raster_config_1_p = raster_config_1;
   if (se_tile_repeat_p)
      *se_tile_repeat_p = se_tile_repeat;
}

void ac_get_harvested_configs(const struct radeon_info *info, unsigned raster_config,
                              unsigned *cik_raster_config_1_p, unsigned *raster_config_se)
{
   unsigned sh_per_se = MAX2(info->max_sa_per_se, 1);
   unsigned num_se = MAX2(info->max_se, 1);
   unsigned rb_mask = info->enabled_rb_mask;
   unsigned num_rb = MIN2(info->max_render_backends, 16);
   unsigned rb_per_pkr = MIN2(num_rb / num_se / sh_per_se, 2);
   unsigned rb_per_se = num_rb / num_se;
   unsigned se_mask[4];
   unsigned se;

   se_mask[0] = ((1 << rb_per_se) - 1) & rb_mask;
   se_mask[1] = (se_mask[0] << rb_per_se) & rb_mask;
   se_mask[2] = (se_mask[1] << rb_per_se) & rb_mask;
   se_mask[3] = (se_mask[2] << rb_per_se) & rb_mask;

   assert(num_se == 1 || num_se == 2 || num_se == 4);
   assert(sh_per_se == 1 || sh_per_se == 2);
   assert(rb_per_pkr == 1 || rb_per_pkr == 2);

   if (info->gfx_level >= GFX7) {
      unsigned raster_config_1 = *cik_raster_config_1_p;
      if ((num_se > 2) && ((!se_mask[0] && !se_mask[1]) || (!se_mask[2] && !se_mask[3]))) {
         raster_config_1 &= C_028354_SE_PAIR_MAP;

         if (!se_mask[0] && !se_mask[1]) {
            raster_config_1 |= S_028354_SE_PAIR_MAP(V_028354_RASTER_CONFIG_SE_PAIR_MAP_3);
         } else {
            raster_config_1 |= S_028354_SE_PAIR_MAP(V_028354_RASTER_CONFIG_SE_PAIR_MAP_0);
         }
         *cik_raster_config_1_p = raster_config_1;
      }
   }

   for (se = 0; se < num_se; se++) {
      unsigned pkr0_mask = ((1 << rb_per_pkr) - 1) << (se * rb_per_se);
      unsigned pkr1_mask = pkr0_mask << rb_per_pkr;
      int idx = (se / 2) * 2;

      raster_config_se[se] = raster_config;
      if ((num_se > 1) && (!se_mask[idx] || !se_mask[idx + 1])) {
         raster_config_se[se] &= C_028350_SE_MAP;

         if (!se_mask[idx]) {
            raster_config_se[se] |= S_028350_SE_MAP(V_028350_RASTER_CONFIG_SE_MAP_3);
         } else {
            raster_config_se[se] |= S_028350_SE_MAP(V_028350_RASTER_CONFIG_SE_MAP_0);
         }
      }

      pkr0_mask &= rb_mask;
      pkr1_mask &= rb_mask;
      if (rb_per_se > 2 && (!pkr0_mask || !pkr1_mask)) {
         raster_config_se[se] &= C_028350_PKR_MAP;

         if (!pkr0_mask) {
            raster_config_se[se] |= S_028350_PKR_MAP(V_028350_RASTER_CONFIG_PKR_MAP_3);
         } else {
            raster_config_se[se] |= S_028350_PKR_MAP(V_028350_RASTER_CONFIG_PKR_MAP_0);
         }
      }

      if (rb_per_se >= 2) {
         unsigned rb0_mask = 1 << (se * rb_per_se);
         unsigned rb1_mask = rb0_mask << 1;

         rb0_mask &= rb_mask;
         rb1_mask &= rb_mask;
         if (!rb0_mask || !rb1_mask) {
            raster_config_se[se] &= C_028350_RB_MAP_PKR0;

            if (!rb0_mask) {
               raster_config_se[se] |= S_028350_RB_MAP_PKR0(V_028350_RASTER_CONFIG_RB_MAP_3);
            } else {
               raster_config_se[se] |= S_028350_RB_MAP_PKR0(V_028350_RASTER_CONFIG_RB_MAP_0);
            }
         }

         if (rb_per_se > 2) {
            rb0_mask = 1 << (se * rb_per_se + rb_per_pkr);
            rb1_mask = rb0_mask << 1;
            rb0_mask &= rb_mask;
            rb1_mask &= rb_mask;
            if (!rb0_mask || !rb1_mask) {
               raster_config_se[se] &= C_028350_RB_MAP_PKR1;

               if (!rb0_mask) {
                  raster_config_se[se] |= S_028350_RB_MAP_PKR1(V_028350_RASTER_CONFIG_RB_MAP_3);
               } else {
                  raster_config_se[se] |= S_028350_RB_MAP_PKR1(V_028350_RASTER_CONFIG_RB_MAP_0);
               }
            }
         }
      }
   }
}

unsigned
ac_get_compute_resource_limits(const struct radeon_info *info, unsigned waves_per_threadgroup,
                               unsigned max_waves_per_sh, unsigned threadgroups_per_cu)
{
   unsigned compute_resource_limits = S_00B854_SIMD_DEST_CNTL(waves_per_threadgroup % 4 == 0);

   if (info->gfx_level >= GFX7) {
      unsigned num_cu_per_se = info->num_cu / info->num_se;

      /* Gfx9 should set the limit to max instead of 0 to fix high priority compute. */
      if (info->gfx_level == GFX9 && !max_waves_per_sh) {
         max_waves_per_sh = info->max_good_cu_per_sa *
                            info->compiler_info.num_simd_per_compute_unit *
                            info->compiler_info.max_waves_per_simd;
      }

      /* On GFX12+, WAVES_PER_SH means waves per SE. */
      if (info->gfx_level >= GFX12)
         max_waves_per_sh *= info->max_sa_per_se;

      /* Force even distribution on all SIMDs in CU if the workgroup
       * size is 64. This has shown some good improvements if # of CUs
       * per SE is not a multiple of 4.
       */
      if (num_cu_per_se % 4 && waves_per_threadgroup == 1)
         compute_resource_limits |= S_00B854_FORCE_SIMD_DIST(1);

      assert(threadgroups_per_cu >= 1 && threadgroups_per_cu <= 8);
      compute_resource_limits |=
         S_00B854_WAVES_PER_SH(max_waves_per_sh) | S_00B854_CU_GROUP_COUNT(threadgroups_per_cu - 1);
   } else {
      /* GFX6 */
      if (max_waves_per_sh) {
         unsigned limit_div16 = DIV_ROUND_UP(max_waves_per_sh, 16);
         compute_resource_limits |= S_00B854_WAVES_PER_SH_GFX6(limit_div16);
      }
   }
   return compute_resource_limits;
}

static uint16_t get_task_num_entries(enum radeon_family fam)
{
   /* Number of task shader ring entries. Needs to be a power of two.
    * Use a low number on smaller chips so we don't waste space,
    * but keep it high on bigger chips so it doesn't inhibit parallelism.
    *
    * TODO: should we base this decision on the number of CUs in the
    * current GPU instead of the family?
    */
   switch (fam) {
   case CHIP_VANGOGH:
   case CHIP_NAVI24:
   case CHIP_REMBRANDT:
   case CHIP_RAPHAEL_MENDOCINO:
   case CHIP_PHOENIX:
   case CHIP_PHOENIX2:
   case CHIP_STRIX1:
   case CHIP_KRACKAN1:
      return 256;
   default:
      return 1024;
   }
}

void ac_get_task_info(const struct radeon_info *info,
                      struct ac_task_info *task_info)
{
   /* Size of each payload entry in the task payload ring.
    * Spec requires minimum 16K bytes.
    *
    * Add 256B to make consecutive payloads start on different memory channels to increase memory
    * performance. (each 256B region maps to a different memory channel)
    *
    * Navi48 improvement from adding 256B to the payload entry size:
    * (using https://github.com/zeux/niagara/discussions/41 at commit 745700c)
    *
    *    With cluster culling (press K):
    *               |FPS for 16K        |FPS for 16K+256    |
    *    num_entries|(payload ring size)|(payload ring size)|diff for +256
    *    -----------|-------------------|-------------------|-------------
    *    1K         | 582 (16 MB)       | 582 (17 MB)       | +0%
    *    2K         | 587 (32 MB)       | 591 (33 MB)       | +0.7%
    *    4K         | 608 (64 MB)       | 611 (65 MB)       | +0.5%
    *    8K         | 653 (128 MB)      | 660 (130 MB)      | +1.1%
    *    16K        | 765 (256 MB)      | 789 (260 MB)      | +3.1%
    *    32K        | 880 (512 MB)      | 984 (520 MB)      | +11.8%
    *    64K        | 874 (1024 MB)     | 970 (1040 MB)     | +11%
    *
    *    Without cluster culling (don't press K):
    *    num_entries|FPS for 16K        |FPS for 16K+256    |diff for +256
    *    -----------|-------------------|-------------------|-------------
    *    1K         | 578               | 578               | +0%
    *    2K         | 578               | 578               | +0%
    *    4K         | 574               | 578               | +0.7%
    *    8K         | 573               | 578               | +0.9%
    *    16K        | 565               | 579               | +2.4%
    *    32K        | 550               | 574               | +4.3%
    *    64K        | 550               | 574               | +4.3%
    *    # Adding 256 mitigates the performance loss from increasing num_entries.
    */
   const uint32_t payload_entry_size = 16384 + AMD_MEMCHANNEL_INTERLEAVE_BYTES;
   /* Xclipse emulates the rings: an indirect draw that does not fit takes several passes. */
   const uint16_t num_entries = info->xclipse_model != AC_XCLIPSE_NONE ? 1024 : get_task_num_entries(info->family);
   const uint32_t draw_ring_bytes = num_entries * AC_TASK_DRAW_ENTRY_BYTES;
   const uint32_t payload_ring_bytes = num_entries * payload_entry_size;

   /* Ensure that the addresses of each ring are 256 byte aligned. */
   task_info->payload_entry_size = payload_entry_size;
   task_info->num_entries = num_entries;
   task_info->draw_ring_offset = align(AC_TASK_CTRLBUF_BYTES, 256);
   task_info->payload_ring_offset = align(task_info->draw_ring_offset + draw_ring_bytes, 256);
   task_info->bo_size_bytes = task_info->payload_ring_offset + payload_ring_bytes;
}

uint32_t ac_memory_ops_per_clock(uint32_t vram_type)
{
   switch (vram_type) {
   case AMDGPU_VRAM_TYPE_UNKNOWN:
   default:
      return 0;
   case AMDGPU_VRAM_TYPE_DDR2:
   case AMDGPU_VRAM_TYPE_DDR3:
   case AMDGPU_VRAM_TYPE_DDR4:
   case AMDGPU_VRAM_TYPE_LPDDR4:
   case AMDGPU_VRAM_TYPE_GDDR1:
   case AMDGPU_VRAM_TYPE_GDDR3: /* last in low-end Evergreen */
   case AMDGPU_VRAM_TYPE_GDDR4: /* last in R7xx, not used much */
   case AMDGPU_VRAM_TYPE_HBM: /* same for HBM2 and HBM3 */
   case AMDGPU_VRAM_TYPE_HBM3E:
   case AMDGPU_VRAM_TYPE_HBM4: /* higher throughput is due to a wider bus */
      return 2;
   case AMDGPU_VRAM_TYPE_DDR5:
   case AMDGPU_VRAM_TYPE_LPDDR5:
   case AMDGPU_VRAM_TYPE_GDDR5: /* last in Polaris and low-end Navi14 */
      return 4;
   case AMDGPU_VRAM_TYPE_GDDR6:
      return 16;
   }
}

uint32_t ac_gfx103_get_cu_mask_ps(const struct radeon_info *info)
{
   /* It's wasteful to enable all CUs for PS if shader arrays have a different
    * number of CUs. The reason is that the hardware sends the same number of PS
    * waves to each shader array, so the slowest shader array limits the performance.
    * Disable the extra CUs for PS in other shader arrays to save power and thus
    * increase clocks for busy CUs. In the future, we might disable or enable this
    * tweak only for certain apps.
    */
   return BITFIELD_MASK(info->min_good_cu_per_sa);
}
