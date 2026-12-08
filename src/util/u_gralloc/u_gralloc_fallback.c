/*
 * Mesa 3-D graphics library
 *
 * Copyright © 2021, Google Inc.
 * SPDX-License-Identifier: MIT
 */

#include "u_gralloc_internal.h"

#include <hardware/gralloc.h>

#include "drm-uapi/drm_fourcc.h"
#include "util/log.h"
#include <unistd.h>

#include "util/macros.h"
#include "util/u_memory.h"
#include "util/u_xclipse_log.h"

#include <dlfcn.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/dma-buf.h>
#include <inttypes.h>
#include <string.h>

struct fallback_gralloc {
   struct u_gralloc base;
   gralloc_module_t *gralloc_module;
};

/* returns # of fds, and by reference the actual fds */
static unsigned
get_native_buffer_fds(const native_handle_t *handle, int *fds, unsigned capacity)
{
   if (!handle || handle->numFds <= 0 || (unsigned)handle->numFds > capacity)
      return 0;

   /*
    * Various gralloc implementations exist, but the dma-buf fd tends
    * to be first. Access it directly to avoid a dependency on specific
    * gralloc versions.
    */
   for (int i = 0; i < handle->numFds; i++)
      fds[i] = handle->data[i];

   return handle->numFds;
}

/* The fd of a handle that holds the buffer: the largest dma-buf among its fds. Allocators do not
 * agree on where it is: MediaTek's ARM gralloc puts -1 first and the buffer second, and a small
 * shared-attribute region may follow it. Returns -1 when no fd has a size. */
static int
largest_handle_fd(const native_handle_t *handle)
{
   int fd = -1;
   off_t best = 0;
   for (int i = 0; i < handle->numFds; i++) {
      if (handle->data[i] < 0)
         continue;
      const off_t sz = lseek(handle->data[i], 0, SEEK_END);
      lseek(handle->data[i], 0, SEEK_SET);
      if (sz > best) {
         best = sz;
         fd = handle->data[i];
      }
   }
   return fd;
}

#ifdef HAS_SAMSUNG_GRALLOC
/* Samsung Exynos gralloc private handle (Xclipse devices), measured on SM-S908B. Indices are into
 * native_handle_t::data[]: the struct has a fixed fd array, so numFds does not shift them. 64-bit fields are stored as low/high int pairs.
 */
#define SEC_GRALLOC_MAGIC    0x59700795
#define SEC_HND_PLANE_INTS   10
/* Where each field sits in data[], per handle revision; the revision is found by the magic's
 * position. The fields are the same, in the same order; newer grallocs inserted ints before them. */
struct sec_hnd_layout {
   int magic;
   int width, height;
   int stride;       /* pixels */
   int alloc_format; /* HAL format actually allocated */
   int layout;       /* 1 linear, 2 compressed tiling (probe/gfx/grhandle, ahbx) */
   int num_planes;
   int num_bufs;     /* dma-bufs: plane i is in data[i] when this is > 1, else all in data[0] */
   int plane0;       /* per plane: size, offset, byte stride, alloc width, alloc height */
   /* Layout 2 (GPU-only usage on the 940, 2026-11-08 probe/gfx/ahbstride AHBDUMP): the pixels are
    * SW_4KB_R_X tiles at the pixel stride, then DCC metadata, one byte per 256 B block, from
    * data[meta_offset] (= the plane size) to data[meta_end]. Equal when there is none (linear
    * buffers). */
   int meta_end, meta_offset;
};
static const struct sec_hnd_layout sec_hnd_layouts[] = {
   /* S22 to S25 era grallocs (920, 530, 940): measured on SM-S908B and the 940. */
   {5, 30, 31, 35, 37, 38, 39, 40, 41, 81, 82},
   /* S26 (Xclipse 960, s5e9965, Android 17), 2026-12-01 HND_DUMP of a 2340x1080 RGBA8 AHB with
    * GPU-only usage: magic at 11, 2340 1080 at 54/55, stride 2432 at 59, format 1 at 61, layout 2
    * at 62, plane0 size 0xab0000 at 65 with alloc 2432x1152 at 71/73, meta 0xab0000..0xabf200 at
    * 166/165. */
   {11, 54, 55, 59, 61, 62, 63, 64, 65, 165, 166},
};

static const struct sec_hnd_layout *
sec_hnd_layout_of(const native_handle_t *handle)
{
   for (unsigned i = 0; i < sizeof(sec_hnd_layouts) / sizeof(sec_hnd_layouts[0]); i++) {
      const struct sec_hnd_layout *L = &sec_hnd_layouts[i];
      const int needed = MAX2(L->plane0 + SEC_HND_PLANE_INTS, L->meta_offset + 1);
      if (handle->numFds + handle->numInts >= needed &&
          (uint32_t)handle->data[L->magic] == SEC_GRALLOC_MAGIC)
         return L;
   }
   return NULL;
}

/* AMD modifier for a GFX10.3 SW_4KB_R_X surface without DCC (TILE 23 = ADDR_SW_4KB_R_X). The
 * pipe-xor and packer fields only have to pass validation: the hardware applies the XOR. */
#define SEC_MOD_4K_R_X                                                                             \
   (AMD_FMT_MOD | AMD_FMT_MOD_SET(TILE_VERSION, AMD_FMT_MOD_TILE_VER_GFX10_RBPLUS) |               \
    AMD_FMT_MOD_SET(TILE, 23) | AMD_FMT_MOD_SET(PIPE_XOR_BITS, 2) | AMD_FMT_MOD_SET(PACKERS, 1))
/* The 920 lays the same buffers out as SW_64KB_R_X (128x128 tiles at 4 bytes per pixel; alloc
 * width and height padded to 128, 2988x1384 -> 3072x1408; 2026-11-09 ahbstride AHBDUMP). */
#define SEC_MOD_64K_R_X                                                                            \
   (AMD_FMT_MOD | AMD_FMT_MOD_SET(TILE_VERSION, AMD_FMT_MOD_TILE_VER_GFX10_RBPLUS) |               \
    AMD_FMT_MOD_SET(TILE, AMD_FMT_MOD_TILE_GFX9_64K_R_X) | AMD_FMT_MOD_SET(PIPE_XOR_BITS, 2) |     \
    AMD_FMT_MOD_SET(PACKERS, 1))

/* Mark every block of a layout-2 buffer uncompressed (DCC key 0xFF). A fresh buffer has keys of
 * 0, which the vendor driver reads as a fast clear to black, so anything we render into it shows
 * black on the other side unless the keys say "uncompressed". We never write compressed data,
 * so this holds for as long as we are the writer. Contents the vendor compressed earlier are
 * lost; we could not read those anyway (no DCC decode for this layout). */
/* The 920 (Exynos 2200, s5e9925) lays out layout-2 buffers in 64 KB tiles, the 940 in 4 KB. */
static bool
sec_soc_is_920(void)
{
   static int cached = -1;
   if (cached < 0) {
      char v[PROP_VALUE_MAX] = "";
      __system_property_get("ro.soc.model", v);
      /* The 960 (s5e9965) pads to 128 like the 920: 2340x1080 -> 2432x1152 (2026-12-01). */
      cached = !strcmp(v, "s5e9925") || !strcmp(v, "s5e9965");
   }
   return cached;
}

static void
sec_mark_uncompressed(const struct sec_hnd_layout *L, const native_handle_t *handle)
{
   const uint64_t start = (uint32_t)handle->data[L->meta_offset];
   const uint64_t end = (uint32_t)handle->data[L->meta_end];
   const int fd = handle->data[0];
   if (end <= start || fd < 0)
      return;
   const off_t size = lseek(fd, 0, SEEK_END);
   lseek(fd, 0, SEEK_SET);
   if (size <= 0 || (uint64_t)size < end)
      return;
   uint8_t *map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
   if (map == MAP_FAILED)
      return;
   struct dma_buf_sync sync = {DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW};
   ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
   memset(map + start, 0xff, end - start);
   sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
   ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
   munmap(map, size);
}

/* Allocated formats of the YUV buffers, measured on SM-S908B with probe/gfx/grhandle.c. A
 * YCbCr_420_888 request is allocated as Exynos NV12M: Y and CbCr in two dma-bufs, each plane at
 * offset 0 of its own. P010 and YV12 keep all planes in one dma-buf at the handle's offsets. */
#define SEC_HAL_YCbCr_420_SP_M 0x105

static int
sec_yuv_fourcc(int format, int num_planes)
{
   switch (format) {
   case SEC_HAL_YCbCr_420_SP_M:
      return num_planes == 2 ? DRM_FORMAT_NV12 : -1;
   case HAL_PIXEL_FORMAT_YCBCR_P010:
      return num_planes == 2 ? DRM_FORMAT_P010 : -1;
   case HAL_PIXEL_FORMAT_YV12:
      return num_planes == 3 ? DRM_FORMAT_YVU420 : -1;
   default:
      return -1;
   }
}

static uint64_t
sec_hnd_u64(const native_handle_t *handle, int idx)
{
   return (uint64_t)(uint32_t)handle->data[idx] |
          ((uint64_t)(uint32_t)handle->data[idx + 1] << 32);
}

static int
samsung_gralloc_get_yuv_info(const struct sec_hnd_layout *L, const native_handle_t *handle, int format, int num_planes,
                             struct u_gralloc_buffer_basic_info *out)
{
   const int drm_fourcc = sec_yuv_fourcc(format, num_planes);
   const int num_bufs = handle->data[L->num_bufs];
   const uint64_t height = (uint32_t)handle->data[L->height];

   if (drm_fourcc == -1 || num_bufs < 1 || num_bufs > handle->numFds ||
       (num_bufs > 1 && num_bufs != num_planes) ||
       handle->numFds + handle->numInts < L->plane0 + num_planes * SEC_HND_PLANE_INTS) {
      mesa_loge("Samsung gralloc: unsupported format 0x%x (%d planes, %d buffers)", format,
                num_planes, num_bufs);
      return -EINVAL;
   }

   for (int i = 0; i < num_planes; i++) {
      const int p = L->plane0 + i * SEC_HND_PLANE_INTS;
      const uint64_t size = sec_hnd_u64(handle, p);
      const uint64_t offset = sec_hnd_u64(handle, p + 2);
      const uint64_t stride = sec_hnd_u64(handle, p + 4);
      /* 4:2:0 chroma planes have half the rows. */
      const uint64_t rows = i ? (height + 1) / 2 : height;

      if (stride == 0 || stride > INT32_MAX || offset > INT32_MAX || size < stride * rows) {
         mesa_loge("Samsung gralloc: inconsistent plane %d (format 0x%x, stride %" PRIu64
                   ", size %" PRIu64 ")", i, format, stride, size);
         return -EINVAL;
      }
      out->fds[i] = handle->data[num_bufs > 1 ? i : 0];
      out->offsets[i] = offset;
      out->strides[i] = stride;
   }

   out->drm_fourcc = drm_fourcc;
   out->modifier = DRM_FORMAT_MOD_LINEAR;
   out->num_planes = num_planes;

   return 0;
}

/* Returns -ENOENT when the handle is not a Samsung gralloc handle. */
static int
samsung_gralloc_get_buffer_info(struct u_gralloc_buffer_handle *hnd,
                                struct u_gralloc_buffer_basic_info *out)
{
   const native_handle_t *handle = hnd->handle;

   const struct sec_hnd_layout *L = sec_hnd_layout_of(handle);
   if (!L)
      return -ENOENT;

   const int format = handle->data[L->alloc_format];
   const int num_planes = handle->data[L->num_planes];

   /* data[38] is the layout: 1 linear, 2 the vendor's tiling (GPU-only usage on the 530 and 940,
    * composer buffers everywhere). Layout 2 is described below for 4-byte formats only; any
    * other is still imported as linear and will not match the vendor's: say so, once, with
    * debug.radv_xclipse_log >= 1. */
   if (handle->data[L->layout] != 1) {
      static bool warned;
      if (!warned) {
         warned = true;
         if (u_xclipse_log_on())
            mesa_logw("Samsung gralloc: buffer %dx%d format 0x%x with non-linear layout %d",
                      handle->data[L->width], handle->data[L->height], format,
                      handle->data[L->layout]);
      }
   }
   if (num_planes != 1 || is_hal_format_yuv(format))
      return samsung_gralloc_get_yuv_info(L, handle, format, num_planes, out);

   const int drm_fourcc = get_fourcc_from_hal_format(format);
   if (drm_fourcc == -1)
      return -EINVAL;

   const uint64_t width = (uint32_t)handle->data[L->width];
   const uint64_t height = (uint32_t)handle->data[L->height];
   const uint64_t pixel_stride = (uint32_t)handle->data[L->stride];
   const uint64_t plane_size = sec_hnd_u64(handle, L->plane0);
   const uint64_t offset = sec_hnd_u64(handle, L->plane0 + 2);
   const uint64_t alloc_w = sec_hnd_u64(handle, L->plane0 + 6);
   const uint64_t alloc_h = sec_hnd_u64(handle, L->plane0 + 8);
   uint64_t stride = sec_hnd_u64(handle, L->plane0 + 4);

   /* gralloc leaves the byte stride at 0 for some buffers (e.g. scanout): derive it from the
    * pixel stride and the bytes per pixel. */
   if (stride == 0) {
      uint64_t bpp = get_hal_format_bpp(format);
      if (!bpp && alloc_w && alloc_h && plane_size % (alloc_w * alloc_h) == 0)
         bpp = plane_size / (alloc_w * alloc_h);
      stride = pixel_stride * bpp;
   }

   /* Reject a layout that does not fit, so an unexpected handle revision fails cleanly. */
   if (!width || pixel_stride < width || stride == 0 || stride > INT32_MAX ||
       offset > INT32_MAX || plane_size < stride * height) {
      mesa_loge("Samsung gralloc: inconsistent handle (format 0x%x, %" PRIu64 "x%" PRIu64
                ", stride %" PRIu64 ", plane size %" PRIu64 ")",
                format, width, height, stride, plane_size);
      return -EINVAL;
   }

   out->drm_fourcc = drm_fourcc;
   out->modifier = DRM_FORMAT_MOD_LINEAR;
   out->num_planes = 1;
   out->fds[0] = handle->data[0];
   out->offsets[0] = offset;
   out->strides[0] = stride;

   /* Layout 2 at 4 bytes per pixel: R_X tiles at the pixel stride. The tile size is per SoC:
    * 4 KB on the 940 (alloc dims padded to 32, 2246x1080 -> 2272x1088), 64 KB on the 920 (padded
    * to 128, 2988x1384 -> 3072x1408; 2048x1152 is 64 KB too). The padding decides when it can;
    * when width and height are multiples of 128 both fit, and the SoC decides (s5e9925 = 920).
    * The DCC meta size cannot tell them apart (512x512-pixel blocks of 4 KB on both). Other
    * sizes are not measured yet and stay linear. */
   if (handle->data[L->layout] == 2 && stride == pixel_stride * 4 && pixel_stride % 32 == 0 &&
       offset == 0) {
      const bool fits_64k = pixel_stride % 128 == 0 && alloc_h % 128 == 0 && alloc_h >= height;
      const bool fits_4k = pixel_stride == ((width + 31) & ~31ull) && alloc_h == ((height + 31) & ~31ull);
      const bool tiles_64k = fits_64k && (!fits_4k || sec_soc_is_920());
      out->modifier = tiles_64k ? SEC_MOD_64K_R_X : SEC_MOD_4K_R_X;
      sec_mark_uncompressed(L, handle);
   }

   return 0;
}
#endif /* HAS_SAMSUNG_GRALLOC */

static int
fallback_gralloc_get_yuv_info(struct u_gralloc *gralloc,
                              struct u_gralloc_buffer_handle *hnd,
                              struct u_gralloc_buffer_basic_info *out)
{
   struct fallback_gralloc *gr = (struct fallback_gralloc *)gralloc;
   gralloc_module_t *gr_mod = gr->gralloc_module;
   struct android_ycbcr ycbcr;
   int num_fds = 0;
   int fds[3];
   int ret;

   num_fds = get_native_buffer_fds(hnd->handle, fds, ARRAY_SIZE(fds));
   if (num_fds == 0)
      return -EINVAL;

   if (!gr_mod || !gr_mod->lock_ycbcr) {
      return -EINVAL;
   }

   memset(&ycbcr, 0, sizeof(ycbcr));
   ret = gr_mod->lock_ycbcr(gr_mod, hnd->handle, 0, 0, 0, 0, 0, &ycbcr);
   if (ret) {
      /* HACK: See native_window_buffer_get_buffer_info() and
       * https://issuetracker.google.com/32077885.*/
      if (hnd->hal_format == HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED)
         return -EAGAIN;

      mesa_logw("gralloc->lock_ycbcr failed: %d", ret);
      return -EINVAL;
   }
   gr_mod->unlock(gr_mod, hnd->handle);

   ret = bufferinfo_from_ycbcr(&ycbcr, hnd, out);
   if (ret)
      return ret;

   /*
    * Since this is EGL_NATIVE_BUFFER_ANDROID don't assume that
    * the single-fd case cannot happen.  So handle eithe single
    * fd or fd-per-plane case:
    */
   if (num_fds == 1) {
      out->fds[1] = out->fds[0] = fds[0];
      if (out->num_planes == 3)
         out->fds[2] = fds[0];
   } else {
      /* Handles may carry more fds than planes (an attribute region after the planes). */
      if (num_fds < out->num_planes)
         return -EINVAL;
      for (unsigned i = 0; i < out->num_planes; i++)
         out->fds[i] = fds[i];
   }

   return 0;
}

/*
 * ARM's mali gralloc private handle, as the Exynos 9820 (Android 12) and 9611 (Android 13)
 * allocators hand it out behind IMapper 2.x, which offers no layout query. Measured with
 * probe/mali/ahbdump.c: indices are into native_handle_t::data[], fds included, 64-bit fields
 * as low/high int pairs. The byte stride is the allocator's own (a 65x33 buffer is 80x48), and
 * a linear buffer starts at offset 0 of the dma-buf, both confirmed by the vendor driver
 * rendering into such a buffer and the pixels read back through the dma-buf (probe/mali/vkanb.c).
 */
#define ARM_GRALLOC_MAGIC        0x03141592
/* Offsets from the magic, which is data[5] on the Exynos handles. MediaTek's allocator (Galaxy
 * A31, MT6768, Android 12: 3 fds and 18 ints of its own first) puts the same ARM handle behind a
 * prefix, magic at data[21], and has 6 more ints before plane_info. So the magic is searched for,
 * and the plane-0 {byte stride, width, height} triple is taken from the first known offset where
 * it is consistent with the buffer. */
/* MediaTek's allocator on Android 17 (Galaxy Tab S12+, MT6993) moved both again: magic still at
 * data[21], the requested width, height and format one int earlier, plane_info at magic+16. */
struct arm_hnd_layout {
   int plane0, width, height, req_format;
};
static const struct arm_hnd_layout arm_hnd_layouts[] = {
   {15, 2, 3, 4}, /* Exynos */
   {21, 2, 3, 4}, /* MediaTek */
   {16, 1, 2, 3}, /* MediaTek, Android 17 */
};
enum { ARM_HND_EXYNOS, ARM_HND_MTK, ARM_HND_MTK2 };
/* The u64 alloc format (HAL format low, AFBC and other layout bits from 32) sits 5 ints before
 * plane_info on both: magic+10 on Exynos, magic+16 on MediaTek. */
#define ARM_HND_ALLOC_FORMAT_BACK 5
#define ARM_HND_PLANE_INTS       3  /* plane_info[3] of {byte stride, width, height} */
#define ARM_HND_MIN_INTS         36
#define ARM_ALLOC_FORMAT_AFBC    (1ull << 32)
/* MediaTek's allocator gives GPU-only buffers (sampled + framebuffer, no CPU or composer usage)
 * alloc format 0x311_<hal format>, whatever the size: AFBC with 16x16 superblocks, headers tiled
 * 8x8 (so 128x128-pixel aligned), YUV transform and sparse bodies, the header at offset 0 and the
 * body right after it on a 4 KB boundary. That is the layout Mesa computes for the equivalent DRM
 * modifier, and the plane stride is the uncompressed byte stride of the aligned width, which is
 * what the AFBC import takes as its row pitch. Read off probe/mali/ahbdump.c at 16x16 to
 * 1920x1080 and checked pixel for pixel in both directions against the vendor GLES driver
 * (probe/mali/vkafbc.c). Only this combination, and only RGBA/RGBX 8888, is taken as AFBC.
 * A BGRA 8888 request is stored as RGBA AFBC (alloc format 0x311_00000001), so it is reported
 * as RGBA, which is also the Vulkan format the vendor driver gives such a buffer. */
#define ARM_MTK_AFBC_ALLOC_BITS  0x311u
/* Exynos's allocator (Galaxy S10e, Android 12) makes the same GPU-only buffers AFBC with alloc
 * format 0x1_<hal format>: 16x16 superblocks, untiled headers, no YUV transform, the plane stride
 * that of the 16-aligned width. Its body starts at the header size rounded up to 4 KB where Mesa
 * uses 128 bytes; readers follow the header's offsets and Mesa's body ends inside the buffer, so
 * that does not matter. Checked like the MediaTek layout (probe/mali/vkafbc.c): 16x16 + sparse
 * passes both directions, with YUV transform every pixel is wrong. A BGRA 8888 buffer is stored in
 * RGBA component order here too (alloc format 0x1_00000005), as the vendor driver reports it. */
#define ARM_EXYNOS_AFBC_ALLOC_BITS 0x1u
/* MediaTek's allocator on Android 17 (Tab S12+) no longer sets bit 32 on AFBC buffers. Its
 * IMapper5 reports the modifier of the two alloc formats GPU-only buffers get: 0x0c410000_<hal>
 * (usage 0x300, 0xa00) is 16x16 tiled, YUV transform, sparse, solid color; 0x0c310000_<hal>
 * (usage 0xb00) is 32x8 split, YUV transform, sparse. Both checked against the vendor GLES driver
 * with probe/mali/vkafbc.c at 32x16 to 1920x1080. CPU-usage buffers have alloc format 0. */
#define ARM_MTK2_AFBC_16X16_BITS 0x0c410000u
#define ARM_MTK2_AFBC_32X8_BITS  0x0c310000u

/* Returns -ENOENT when the handle is not an ARM gralloc handle. */
static int
arm_gralloc_get_buffer_info(struct u_gralloc_buffer_handle *hnd,
                            struct u_gralloc_buffer_basic_info *out)
{
   const native_handle_t *handle = hnd->handle;

   const int total = handle->numFds + handle->numInts;
   if (total < ARM_HND_MIN_INTS)
      return -ENOENT;

   int m = handle->numFds;
   while (m < total && (uint32_t)handle->data[m] != ARM_GRALLOC_MAGIC)
      m++;
   if (m + ARM_HND_MIN_INTS - 5 > total)
      return -ENOENT;

   const int *h = &handle->data[m];
   int format = 0, layout = -1, plane0 = -1;
   uint32_t width = 0, height = 0, bpp = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(arm_hnd_layouts) && plane0 < 0; i++) {
      const struct arm_hnd_layout *l = &arm_hnd_layouts[i];
      const int o = l->plane0;
      if (m + o + 2 * ARM_HND_PLANE_INTS > total)
         continue;
      format = h[l->req_format];
      width = h[l->width];
      height = h[l->height];
      bpp = get_hal_format_bpp(format);
      const uint32_t ps = h[o], pw = h[o + 1], ph = h[o + 2];
      if (bpp && width && ps >= width * bpp && ps <= INT32_MAX && pw >= width && ph >= height &&
          ps >= pw * bpp) {
         plane0 = o;
         layout = i;
      }
   }
   if (plane0 < 0) {
      /* An ARM handle of a layout not measured here (another allocator version: a Helio G90's
       * Mali-G76 did not match either). Refusing it made every AHardwareBuffer import fail, and
       * with it the swapchain of every Winlator-style wrapper. Take the buffer as linear, with
       * the stride the allocator reported to the app, and log the handle once so its layout can
       * be added. ARM's allocator only compresses GPU-only buffers, and the wrappers' and the
       * swapchain's buffers carry CPU or composer usage, so they are linear. */
      static bool dumped;
      if (!dumped) {
         dumped = true;
         char ints[512] = "";
         for (int i = handle->numFds; i < total && strlen(ints) < sizeof(ints) - 12; i++)
            snprintf(ints + strlen(ints), sizeof(ints) - strlen(ints), " %x",
                     (unsigned)handle->data[i]);
         mesa_logw("ARM gralloc: unknown handle layout (%d fds, %d ints, magic at %d, request "
                   "format 0x%x stride %d); taken as linear. ints:%s",
                   handle->numFds, handle->numInts, m, hnd->hal_format, hnd->pixel_stride, ints);
      }
      const uint32_t req_bpp = get_hal_format_bpp(hnd->hal_format);
      const int req_fourcc = get_fourcc_from_hal_format(hnd->hal_format);
      const int req_fd = largest_handle_fd(handle);
      if (!req_bpp || req_fourcc == -1 || hnd->pixel_stride <= 0 || req_fd < 0 ||
          is_hal_format_yuv(hnd->hal_format))
         return -EINVAL;
      out->drm_fourcc = req_fourcc;
      out->modifier = DRM_FORMAT_MOD_LINEAR;
      out->num_planes = 1;
      out->fds[0] = req_fd;
      out->offsets[0] = 0;
      out->strides[0] = hnd->pixel_stride * req_bpp;
      return 0;
   }
   const uint32_t stride = h[plane0];
   const int af = plane0 - ARM_HND_ALLOC_FORMAT_BACK;
   const uint64_t alloc_format =
      (uint64_t)(uint32_t)h[af] | ((uint64_t)(uint32_t)h[af + 1] << 32);

   if (is_hal_format_yuv(format) || h[plane0 + ARM_HND_PLANE_INTS]) {
      mesa_loge("ARM gralloc: multi-planar format 0x%x is not handled", format);
      return -EINVAL;
   }

   /* Other AFBC layouts are the allocator's, and nothing here describes them, so such a buffer
    * is refused rather than read as linear. Swapchain images and the driver's own
    * AHardwareBuffers avoid AFBC by asking for MALI_GRALLOC_USAGE_NO_AFBC and composer usage. */
   uint64_t modifier = DRM_FORMAT_MOD_LINEAR;
   int stored_format = format;
   const uint32_t alloc_hal = (uint32_t)alloc_format;
   const bool mtk2_afbc = layout == ARM_HND_MTK2 &&
                          ((alloc_format >> 32) == ARM_MTK2_AFBC_16X16_BITS ||
                           (alloc_format >> 32) == ARM_MTK2_AFBC_32X8_BITS) &&
                          ((alloc_hal == (uint32_t)format &&
                            (format == HAL_PIXEL_FORMAT_RGBA_8888 ||
                             format == HAL_PIXEL_FORMAT_RGBX_8888)) ||
                           (alloc_hal == HAL_PIXEL_FORMAT_RGBA_8888 &&
                            format == HAL_PIXEL_FORMAT_BGRA_8888));
   if (mtk2_afbc) {
      modifier = (alloc_format >> 32) == ARM_MTK2_AFBC_16X16_BITS
                    ? DRM_FORMAT_MOD_ARM_AFBC(AFBC_FORMAT_MOD_BLOCK_SIZE_16x16 |
                                              AFBC_FORMAT_MOD_TILED | AFBC_FORMAT_MOD_YTR |
                                              AFBC_FORMAT_MOD_SPARSE | AFBC_FORMAT_MOD_SC)
                    : DRM_FORMAT_MOD_ARM_AFBC(AFBC_FORMAT_MOD_BLOCK_SIZE_32x8 |
                                              AFBC_FORMAT_MOD_YTR | AFBC_FORMAT_MOD_SPLIT |
                                              AFBC_FORMAT_MOD_SPARSE);
      stored_format = alloc_hal;
   } else if (alloc_format & ARM_ALLOC_FORMAT_AFBC) {
      const bool mtk_afbc = layout == ARM_HND_MTK &&
                            (alloc_format >> 32) == ARM_MTK_AFBC_ALLOC_BITS &&
                            ((alloc_hal == (uint32_t)format &&
                              (format == HAL_PIXEL_FORMAT_RGBA_8888 ||
                               format == HAL_PIXEL_FORMAT_RGBX_8888)) ||
                             (alloc_hal == HAL_PIXEL_FORMAT_RGBA_8888 &&
                              format == HAL_PIXEL_FORMAT_BGRA_8888));
      const bool exy_afbc = layout == ARM_HND_EXYNOS &&
                            (alloc_format >> 32) == ARM_EXYNOS_AFBC_ALLOC_BITS &&
                            alloc_hal == (uint32_t)format &&
                            (format == HAL_PIXEL_FORMAT_RGBA_8888 ||
                             format == HAL_PIXEL_FORMAT_RGBX_8888 ||
                             format == HAL_PIXEL_FORMAT_BGRA_8888);
      if (!mtk_afbc && !exy_afbc) {
         mesa_loge("ARM gralloc: AFBC buffer (alloc format 0x%" PRIx64 ") is not handled",
                   alloc_format);
         return -EINVAL;
      }
      if (mtk_afbc) {
         modifier = DRM_FORMAT_MOD_ARM_AFBC(AFBC_FORMAT_MOD_BLOCK_SIZE_16x16 |
                                            AFBC_FORMAT_MOD_TILED | AFBC_FORMAT_MOD_YTR |
                                            AFBC_FORMAT_MOD_SPARSE);
         stored_format = alloc_hal;
      } else {
         modifier = DRM_FORMAT_MOD_ARM_AFBC(AFBC_FORMAT_MOD_BLOCK_SIZE_16x16 |
                                            AFBC_FORMAT_MOD_SPARSE);
         stored_format = format == HAL_PIXEL_FORMAT_BGRA_8888 ? HAL_PIXEL_FORMAT_RGBA_8888
                                                              : format;
      }
   }

   const int drm_fourcc = get_fourcc_from_hal_format(stored_format);
   if (drm_fourcc == -1 || !bpp || !width || stride < width * bpp || stride > INT32_MAX) {
      mesa_loge("ARM gralloc: inconsistent handle (format 0x%x, %ux%u, stride %u)", format,
                width, height, stride);
      return -EINVAL;
   }

   /* The buffer's dma-buf: the first fd big enough to hold it. Exynos puts it first; MediaTek's
    * handle carries 3 fds and the first is not one (lseek gives no size). */
   int fd = -1;
   off_t fd_size = 0;
   for (int i = 0; i < handle->numFds && fd < 0; i++) {
      const off_t sz = lseek(handle->data[i], 0, SEEK_END);
      lseek(handle->data[i], 0, SEEK_SET);
      if (sz > 0 && (uint64_t)sz >= (uint64_t)stride * height) {
         fd = handle->data[i];
         fd_size = sz;
      }
   }
   if (fd < 0) {
      mesa_loge("ARM gralloc: no fd of the handle holds %u bytes", stride * height);
      return -EINVAL;
   }

   out->drm_fourcc = drm_fourcc;
   out->modifier = modifier;
   out->num_planes = 1;
   out->fds[0] = fd;
   out->offsets[0] = 0;
   out->strides[0] = stride;
   /* The whole dma-buf: an AFBC import bounds its plane by it, since the allocator's body can
    * sit further out than the driver's own layout puts it. */
   out->alloc_size = fd_size;

   return 0;
}

static int
fallback_gralloc_get_buffer_info(struct u_gralloc *gralloc,
                                 struct u_gralloc_buffer_handle *hnd,
                                 struct u_gralloc_buffer_basic_info *out)
{
   int num_planes = 0;
   int drm_fourcc = 0;
   int stride = 0;

   if (hnd->handle->numFds == 0)
      return -EINVAL;

#ifdef HAS_SAMSUNG_GRALLOC
   int sec_ret = samsung_gralloc_get_buffer_info(hnd, out);
   if (sec_ret != -ENOENT)
      return sec_ret;
#endif
   int arm_ret = arm_gralloc_get_buffer_info(hnd, out);
   if (arm_ret != -ENOENT)
      return arm_ret;

   if (is_hal_format_yuv(hnd->hal_format)) {
      int ret = fallback_gralloc_get_yuv_info(gralloc, hnd, out);
      /*
       * HACK: https://issuetracker.google.com/32077885
       * There is no API available to properly query the
       * IMPLEMENTATION_DEFINED format. As a workaround we rely here on
       * gralloc allocating either an arbitrary YCbCr 4:2:0 or RGBX_8888, with
       * the latter being recognized by lock_ycbcr failing.
       */
      if (ret != -EAGAIN)
         return ret;
   }

   /*
    * Non-YUV formats could *also* have multiple planes, such as ancillary
    * color compression state buffer, but the rest of the code isn't ready
    * yet to deal with modifiers:
    */
   num_planes = 1;

   drm_fourcc = get_fourcc_from_hal_format(hnd->hal_format);
   if (drm_fourcc == -1) {
      mesa_loge("Failed to get drm_fourcc");
      return -EINVAL;
   }

   stride = hnd->pixel_stride * get_hal_format_bpp(hnd->hal_format);
   if (stride == 0) {
      mesa_loge("Failed to calcuulate stride");
      return -EINVAL;
   }

   out->drm_fourcc = drm_fourcc;
   out->modifier = DRM_FORMAT_MOD_INVALID;
   out->num_planes = num_planes;
   out->fds[0] = largest_handle_fd(hnd->handle);
   if (out->fds[0] < 0)
      out->fds[0] = hnd->handle->data[0];
   out->strides[0] = stride;

#ifdef HAS_FREEDRENO
   uint32_t gmsm = ('g' << 24) | ('m' << 16) | ('s' << 8) | 'm';
   if (hnd->handle->numInts >= 2 && hnd->handle->data[hnd->handle->numFds] == gmsm) {
      /* This UBWC flag was introduced in a5xx. */
      bool ubwc = hnd->handle->data[hnd->handle->numFds + 1] & 0x08000000;
      out->modifier = ubwc ? DRM_FORMAT_MOD_QCOM_COMPRESSED : DRM_FORMAT_MOD_LINEAR;
   }
#endif

   return 0;
}

static int
destroy(struct u_gralloc *gralloc)
{
   struct fallback_gralloc *gr = (struct fallback_gralloc *)gralloc;
   if (gr->gralloc_module) {
      dlclose(gr->gralloc_module->common.dso);
   }

   FREE(gr);

   return 0;
}

struct u_gralloc *
u_gralloc_fallback_create()
{
   struct fallback_gralloc *gr = CALLOC_STRUCT(fallback_gralloc);
   int err = 0;

   err = hw_get_module(GRALLOC_HARDWARE_MODULE_ID,
                       (const hw_module_t **)&gr->gralloc_module);

   if (err) {
      mesa_logw(
         "No gralloc hwmodule detected (video buffers won't be supported)");
   } else if (!gr->gralloc_module->lock_ycbcr) {
      mesa_logw("Gralloc doesn't support lock_ycbcr (video buffers won't be "
                "supported)");
   }

   gr->base.ops.get_buffer_basic_info = fallback_gralloc_get_buffer_info;
   gr->base.ops.destroy = destroy;

   mesa_logi("Using fallback gralloc implementation");

   return &gr->base;
}
