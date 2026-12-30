/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2026 Advanced Micro Devices, Inc.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "radv_image.h"
#include "ac_xclipse_log.h"
#ifdef __ANDROID__
#include <android/log.h>
#endif
#include "tools/radv_debug.h"
#include "tools/radv_rmv.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "ac_drm_fourcc.h"
#include "ac_formats.h"
#include "radv_android.h"
#include "radv_buffer.h"
#include "radv_buffer_view.h"
#include "radv_device_memory.h"
#include "radv_entrypoints.h"
#include "radv_formats.h"
#include "radv_image_view.h"
#include "radv_logcat.h"
#include "radv_radeon_winsys.h"
#include "radv_video.h"
#include "radv_wsi.h"
#include "vk_android.h"
#include "vk_debug_utils.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_render_pass.h"
#include "vk_util.h"

static unsigned
radv_choose_tiling(struct radv_device *device, const struct radv_image *image, VkFormat format)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (image->vk.tiling == VK_IMAGE_TILING_LINEAR) {
      assert(image->vk.samples <= 1);
      return RADEON_SURF_MODE_LINEAR_ALIGNED;
   }

   if (pdev->info.vcn_ip_version < VCN_2_0_0 &&
       image->vk.usage & (VK_IMAGE_USAGE_2_VIDEO_DECODE_DPB_BIT_KHR | VK_IMAGE_USAGE_2_VIDEO_ENCODE_DPB_BIT_KHR |
                          VK_IMAGE_USAGE_2_VIDEO_DECODE_DST_BIT_KHR | VK_IMAGE_USAGE_2_VIDEO_ENCODE_SRC_BIT_KHR))
      return RADEON_SURF_MODE_LINEAR_ALIGNED;

   if (image->vk.usage & VK_IMAGE_USAGE_2_VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR)
      return RADEON_SURF_MODE_LINEAR_ALIGNED;

   /* The texture unit reads the 422 (GB_GR/BG_RG) formats from linear surfaces only, as in RadeonSI. */
   if (vk_format_description(format)->layout == UTIL_FORMAT_LAYOUT_SUBSAMPLED)
      return RADEON_SURF_MODE_LINEAR_ALIGNED;

   /* MSAA resources must be 2D tiled. */
   if (image->vk.samples > 1)
      return RADEON_SURF_MODE_2D;

   if (!vk_format_is_compressed(format) && !vk_format_is_depth_or_stencil(format) && pdev->info.gfx_level <= GFX8) {
      /* this causes hangs in some VK CTS tests on GFX9. */
      /* Textures with a very small height are recommended to be linear. */
      if (image->vk.image_type == VK_IMAGE_TYPE_1D ||
          /* Only very thin and long 2D textures should benefit from
           * linear_aligned. */
          (image->vk.extent.width > 8 && image->vk.extent.height <= 2))
         return RADEON_SURF_MODE_LINEAR_ALIGNED;
   }

   return RADEON_SURF_MODE_2D;
}

static bool
radv_use_tc_compat_htile_for_image(struct radv_device *device, const struct radv_image *image, VkFormat format)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (!pdev->info.has_tc_compatible_htile)
      return false;

   if (image->vk.tiling == VK_IMAGE_TILING_LINEAR)
      return false;

   /* Do not enable TC-compatible HTILE if the image isn't readable by a
    * shader because no texture fetches will happen.
    */
   if (!(image->vk.usage & (VK_IMAGE_USAGE_2_SAMPLED_BIT_KHR | VK_IMAGE_USAGE_2_INPUT_ATTACHMENT_BIT_KHR |
                            VK_IMAGE_USAGE_2_TRANSFER_SRC_BIT_KHR)))
      return false;

   if (pdev->info.gfx_level < GFX9) {
      /* TC-compat HTILE for MSAA depth/stencil images is broken
       * on GFX8 because the tiling doesn't match.
       */
      if (image->vk.samples >= 2 && format == VK_FORMAT_D32_SFLOAT_S8_UINT)
         return false;

      /* GFX9+ supports compression for both 32-bit and 16-bit depth
       * surfaces, while GFX8 only supports 32-bit natively. Though,
       * the driver allows TC-compat HTILE for 16-bit depth surfaces
       * with no Z planes compression.
       */
      if (format != VK_FORMAT_D32_SFLOAT_S8_UINT && format != VK_FORMAT_D32_SFLOAT && format != VK_FORMAT_D16_UNORM)
         return false;

      /* TC-compat HTILE for layered images can have interleaved slices (see sliceInterleaved flag
       * in addrlib).  radv_clear_htile does not work.
       */
      if (image->vk.array_layers > 1)
         return false;
   }

   /* GFX9 has issues when the sample count is 4 and the format is D16 */
   if (pdev->info.gfx_level == GFX9 && image->vk.samples == 4 && format == VK_FORMAT_D16_UNORM)
      return false;

   return true;
}

static bool
radv_surface_has_scanout(struct radv_device *device, const struct radv_image_create_info *info)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (info->bo_metadata) {
      if (pdev->info.gfx_level >= GFX12) {
         return info->bo_metadata->u.gfx12.scanout;
      } else if (pdev->info.gfx_level >= GFX9)
         return info->bo_metadata->u.gfx9.scanout;
      else
         return info->bo_metadata->u.legacy.scanout;
   }

   return info->scanout;
}

static bool
radv_image_use_fast_clear_for_image_early(const struct radv_image *image)
{
   const struct radv_device *device = container_of(image->vk.base.device, struct radv_device, vk);
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (image->vk.samples <= 1 && image->vk.extent.width * image->vk.extent.height <= 512 * 512 &&
       !pdev->xclipse_dcc_small) {
      /* Do not enable CMASK or DCC for small surfaces where the cost
       * of the eliminate pass can be higher than the benefit of fast
       * clear. RadeonSI does this, but the image threshold is
       * different.
       * Xclipse (xclipse_dcc_small): MGSV clears ~12 such targets a frame by drawing them, and
       * every clear it issues is to 0/1 values, which GFX10.3 DCC clears without an eliminate.
       */
      return false;
   }

   return !!(image->vk.usage & VK_IMAGE_USAGE_2_COLOR_ATTACHMENT_BIT_KHR);
}

bool
radv_are_formats_dcc_compatible(const struct radv_physical_device *pdev, const void *pNext, VkFormat format,
                                VkImageCreateFlags2KHR flags, bool *sign_reinterpret)
{
   if (pdev->info.gfx_level >= GFX12)
      return true;

   if (!radv_is_colorbuffer_format_supported(pdev, format))
      return false;

   if (sign_reinterpret != NULL)
      *sign_reinterpret = false;

   /* All formats are compatible on GFX11. */
   if ((flags & VK_IMAGE_CREATE_2_MUTABLE_FORMAT_BIT_KHR) && pdev->info.gfx_level < GFX11) {
      const struct VkImageFormatListCreateInfo *format_list =
         (const struct VkImageFormatListCreateInfo *)vk_find_struct_const(pNext, IMAGE_FORMAT_LIST_CREATE_INFO);

      /* We have to ignore the existence of the list if viewFormatCount = 0 */
      if (format_list && format_list->viewFormatCount) {
         /* compatibility is transitive, so we only need to check
          * one format with everything else. */
         for (unsigned i = 0; i < format_list->viewFormatCount; ++i) {
            if (format_list->pViewFormats[i] == VK_FORMAT_UNDEFINED)
               continue;

            if (!radv_dcc_formats_compatible(pdev->info.gfx_level, format, format_list->pViewFormats[i],
                                             sign_reinterpret))
               return false;
         }
      } else {
         return false;
      }
   }

   return true;
}

static bool
radv_format_is_atomic_allowed(struct radv_device *device, VkFormat format)
{
   if (format == VK_FORMAT_R32_SFLOAT && !radv_uses_image_float32_atomics(device))
      return false;

   return radv_is_atomic_format_supported(format);
}

static bool
radv_formats_is_atomic_allowed(struct radv_device *device, const void *pNext, VkFormat format, VkImageCreateFlags flags)
{
   if (radv_format_is_atomic_allowed(device, format))
      return true;

   if (flags & VK_IMAGE_CREATE_2_MUTABLE_FORMAT_BIT_KHR) {
      const struct VkImageFormatListCreateInfo *format_list =
         (const struct VkImageFormatListCreateInfo *)vk_find_struct_const(pNext, IMAGE_FORMAT_LIST_CREATE_INFO);

      /* We have to ignore the existence of the list if viewFormatCount = 0 */
      if (format_list && format_list->viewFormatCount) {
         for (unsigned i = 0; i < format_list->viewFormatCount; ++i) {
            if (radv_format_is_atomic_allowed(device, format_list->pViewFormats[i]))
               return true;
         }
      }
   }

   return false;
}

/* Why DCC was not used for the image being created (logged with debug.radv_xclipse_log >= 1, see
 * radv_image_create_layout): the field profiler shows which render targets clear by drawing, this
 * says why they have no DCC. */
static __thread const char *radv_dcc_why;

static bool
dcc_no(const char *why)
{
   radv_dcc_why = why;
   return false;
}

/* One line per colour render target at creation, with debug.radv_xclipse_log >= 1: whether it got
 * DCC, and if not the first check that refused it. */
static void
radv_log_dcc_decision(struct radv_device *device, const struct radv_image *image,
                      const VkImageCreateInfo *pCreateInfo, VkFormat format, const char *stage, const char *why)
{
#ifdef __ANDROID__
   if (ac_xclipse_log_level() < 1 || !pCreateInfo ||
       !(image->vk.usage & (VK_IMAGE_USAGE_2_COLOR_ATTACHMENT_BIT_KHR |
                            VK_IMAGE_USAGE_2_DEPTH_STENCIL_ATTACHMENT_BIT_KHR | VK_IMAGE_USAGE_2_STORAGE_BIT_KHR)))
      return;
   const VkImageFormatListCreateInfo *list =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   char fl[160] = "";
   if (list) {
      for (uint32_t i = 0; i < list->viewFormatCount && strlen(fl) < sizeof(fl) - 8; i++)
         snprintf(fl + strlen(fl), sizeof(fl) - strlen(fl), "%s%u", i ? "," : "", list->pViewFormats[i]);
   }
   __android_log_print(ANDROID_LOG_INFO, "RADV_DCC",
                       "[DCC] %s %s dcc %d htile %d tc_htile %d cmask %d fmask %d size %llu fmt %u %ux%u mips %u "
                       "layers %u samples %u usage 0x%llx flags 0x%llx sharing %s qfm 0x%x ext 0x%x list [%s]",
                       why ? "NO" : "yes", why ? why : stage, radv_image_has_dcc(image), radv_image_has_htile(image),
                       radv_image_is_tc_compat_htile(image), radv_image_has_cmask(image), radv_image_has_fmask(image),
                       (unsigned long long)image->size, format, image->vk.extent.width,
                       image->vk.extent.height, image->vk.mip_levels, image->vk.array_layers,
                       image->vk.samples, (unsigned long long)image->vk.usage,
                       (unsigned long long)image->vk.create_flags, image->exclusive ? "excl" : "CONCURRENT",
                       image->queue_family_mask, image->vk.external_handle_types, fl);
#endif
}

static bool
radv_use_dcc_for_image_early(struct radv_device *device, struct radv_image *image, const VkImageCreateInfo *pCreateInfo,
                             VkFormat format, bool *sign_reinterpret)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   /* DCC (Delta Color Compression) is only available for GFX8+. */
   if (pdev->info.gfx_level < GFX8)
      return dcc_no("gfx_level");

   if (radv_is_dcc_disabled(pdev) || image->vk.compr_flags == VK_IMAGE_COMPRESSION_DISABLED_EXT) {
      return dcc_no("disabled");
   }

   if (image->vk.external_handle_types && image->vk.tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT)
      return dcc_no("external");

   /*
    * Image stores never support DCC on GFX9 and earlier.
    *
    * Also disable DCC with atomics because even when DCC stores are
    * supported atomics will always decompress. So if we are
    * decompressing a lot anyway we might as well not have DCC.
    */
   if ((image->vk.usage & VK_IMAGE_USAGE_2_STORAGE_BIT_KHR) &&
       (pdev->info.gfx_level < GFX10 ||
        radv_formats_is_atomic_allowed(device, pCreateInfo->pNext, format, image->vk.create_flags)))
      return dcc_no("storage_atomics");

   if (image->vk.tiling == VK_IMAGE_TILING_LINEAR)
      return dcc_no("linear");

   if (vk_format_is_subsampled(format) || (pdev->info.gfx_level < GFX12 && vk_format_get_plane_count(format) > 1))
      return dcc_no("subsampled_or_planar");

   if (!radv_image_use_fast_clear_for_image_early(image) && image->vk.tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT)
      return dcc_no("fast_clear_early(small_or_no_color_attachment)");

   /* Do not enable DCC for mipmapped arrays because performance is worse. */
   if (image->vk.array_layers > 1 && image->vk.mip_levels > 1)
      return dcc_no("mip_array");

   if (pdev->info.gfx_level < GFX10) {
      /* TODO: Add support for DCC MSAA on GFX8-9. */
      if (image->vk.samples > 1 && !pdev->dcc_msaa_allowed)
         return dcc_no("msaa_gfx8_9");

      /* TODO: Add support for DCC layers/mipmaps on GFX9. */
      if ((image->vk.array_layers > 1 || image->vk.mip_levels > 1) && pdev->info.gfx_level == GFX9)
         return dcc_no("layers_mips_gfx9");
   }

   /* Force disable DCC for mips to workaround game bugs. */
   if (pdev->drirc.debug.disable_dcc_mips && image->vk.mip_levels > 1)
      return dcc_no("dcc_mips_disabled");

   /* Force disable DCC for stores to workaround game bugs. */
   if (pdev->drirc.debug.disable_dcc_stores && (image->vk.usage & VK_IMAGE_USAGE_2_STORAGE_BIT_KHR))
      return dcc_no("dcc_stores_disabled");

   /* Xclipse: no MSAA DCC even with FMASK (RADV_XCLIPSE_FMASK); the 960 vendor sets none. */
   if (image->vk.samples > 1 && pdev->info.gfx11_shader_core)
      return dcc_no("xclipse_msaa");

   /* DCC MSAA can't work on GFX10.3 and earlier without FMASK. (Xclipse 920 disables FMASK, and its
    * CB hangs on GFX10.3-style MSAA DCC anyway.) */
   if (image->vk.samples > 1 && pdev->info.gfx_level < GFX11 && !pdev->use_fmask)
      return dcc_no("msaa_no_fmask");

   if (!radv_are_formats_dcc_compatible(pdev, pCreateInfo->pNext, format, image->vk.create_flags, sign_reinterpret))
      return dcc_no("formats_incompatible(mutable_format_list)");
   return true;
}

static bool
radv_use_dcc_for_image_late(struct radv_device *device, struct radv_image *image)
{
   if (!radv_image_has_dcc(image))
      return dcc_no("late:no_dcc");

   if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT)
      return true;

   if ((image->vk.usage & VK_IMAGE_USAGE_2_STORAGE_BIT_KHR) && !radv_image_compress_dcc_on_image_stores(device, image))
      return dcc_no("late:storage_without_dcc_stores");

   return true;
}

/*
 * Whether to use a predicate to determine whether DCC is in a compressed
 * state. This can be used to avoid decompressing an image multiple times.
 */
bool
radv_image_use_dcc_predication(const struct radv_device *device, const struct radv_image *image)
{
   return radv_image_has_dcc(image) && !radv_image_compress_dcc_on_image_stores(device, image);
}

static inline bool
radv_use_fmask_for_image(const struct radv_device *device, const struct radv_image *image)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (pdev->info.gfx_level == GFX9 && image->vk.array_layers > 1) {
      /* On GFX9, FMASK can be interleaved with layers and this isn't properly supported. */
      return false;
   }

   /* Xclipse has FMASK formats for 2 and 4 samples only, and exposes 4 samples at most. */
   if (pdev->info.gfx11_shader_core && image->vk.samples > 4)
      return false;

   return pdev->use_fmask && image->vk.samples > 1 && (image->vk.usage & VK_IMAGE_USAGE_2_COLOR_ATTACHMENT_BIT_KHR);
}

static inline bool
radv_use_htile_for_image(const struct radv_device *device, const struct radv_image *image)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const enum amd_gfx_level gfx_level = pdev->info.gfx_level;

   if (!pdev->use_hiz)
      return false;

   if (image->vk.compr_flags == VK_IMAGE_COMPRESSION_DISABLED_EXT)
      return false;

   /* HTILE compression is only useful for depth/stencil attachments. */
   if (!(image->vk.usage & VK_IMAGE_USAGE_2_DEPTH_STENCIL_ATTACHMENT_BIT_KHR))
      return false;

   /* Storage isn't allowed with depth/stencil images. */
   assert(!(image->vk.usage & VK_IMAGE_USAGE_2_STORAGE_BIT_KHR));

   /* TODO:
    * - Enable on other gens.
    */
   bool use_htile_for_mips = pdev->info.gfx_level >= GFX10;

   if (pdev->info.has_htile_stencil_mipmap_bug && image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT &&
       image->vk.mip_levels > 1)
      return false;

   /* Do not enable HTILE for very small images because it seems less performant but make sure it's
    * allowed with VRS attachments because we need HTILE on GFX10.3.
    */
   if (image->vk.extent.width * image->vk.extent.height < 8 * 8 &&
       !(gfx_level == GFX10_3 && device->vk.enabled_features.attachmentFragmentShadingRate))
      return false;

   return (image->vk.mip_levels == 1 || use_htile_for_mips) && !image->vk.external_handle_types;
}

static bool
radv_use_tc_compat_cmask_for_image(struct radv_device *device, struct radv_image *image)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   /* TC-compat CMASK is only available for GFX8+. */
   if (pdev->info.gfx_level < GFX8)
      return false;

   /* GFX9 has issues when sample count is greater than 2 */
   if (pdev->info.gfx_level == GFX9 && image->vk.samples > 2)
      return false;

   if (RADV_DEBUG(instance, NO_TC_COMPAT_CMASK))
      return false;

   /* TC-compat CMASK with storage images is supported on GFX10+. */
   if ((image->vk.usage & VK_IMAGE_USAGE_2_STORAGE_BIT_KHR) && pdev->info.gfx_level < GFX10)
      return false;

   /* Do not enable TC-compatible if the image isn't readable by a shader
    * because no texture fetches will happen.
    */
   if (!(image->vk.usage & (VK_IMAGE_USAGE_2_SAMPLED_BIT_KHR | VK_IMAGE_USAGE_2_INPUT_ATTACHMENT_BIT_KHR |
                            VK_IMAGE_USAGE_2_TRANSFER_SRC_BIT_KHR)))
      return false;

   /* If the image doesn't have FMASK, it can't be fetchable. */
   if (!radv_image_has_fmask(image))
      return false;

   return true;
}

static uint32_t
radv_get_bo_metadata_word1(const struct radv_device *device)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   return (ATI_VENDOR_ID << 16) | pdev->info.pci_id;
}

static bool
radv_is_valid_opaque_metadata(const struct radv_device *device, const struct radeon_bo_metadata *md)
{
   if (md->metadata[0] != 1 || md->metadata[1] != radv_get_bo_metadata_word1(device))
      return false;

   if (md->size_metadata < 40)
      return false;

   return true;
}

static void
radv_patch_surface_from_metadata(struct radv_device *device, struct radeon_surf *surface,
                                 const struct radeon_bo_metadata *md)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   surface->flags = RADEON_SURF_CLR(surface->flags, MODE);

   if (pdev->info.gfx_level >= GFX12) {
      surface->u.gfx9.swizzle_mode = md->u.gfx12.swizzle_mode;
      surface->u.gfx9.color.dcc.max_compressed_block_size = md->u.gfx12.dcc_max_compressed_block;
      surface->u.gfx9.dcc_data_format = md->u.gfx12.dcc_data_format;
      surface->u.gfx9.dcc_number_type = md->u.gfx12.dcc_number_type;
      surface->u.gfx9.dcc_write_compress_disable = md->u.gfx12.dcc_write_compress_disable;
   } else if (pdev->info.gfx_level >= GFX9) {
      if (md->u.gfx9.swizzle_mode > 0)
         surface->flags |= RADEON_SURF_SET(RADEON_SURF_MODE_2D, MODE);
      else
         surface->flags |= RADEON_SURF_SET(RADEON_SURF_MODE_LINEAR_ALIGNED, MODE);

      surface->u.gfx9.swizzle_mode = md->u.gfx9.swizzle_mode;
   } else {
      surface->u.legacy.pipe_config = md->u.legacy.pipe_config;
      surface->u.legacy.bankw = md->u.legacy.bankw;
      surface->u.legacy.bankh = md->u.legacy.bankh;
      surface->u.legacy.tile_split = md->u.legacy.tile_split;
      surface->u.legacy.mtilea = md->u.legacy.mtilea;
      surface->u.legacy.num_banks = md->u.legacy.num_banks;

      if (md->u.legacy.macrotile == RADEON_LAYOUT_TILED)
         surface->flags |= RADEON_SURF_SET(RADEON_SURF_MODE_2D, MODE);
      else if (md->u.legacy.microtile == RADEON_LAYOUT_TILED)
         surface->flags |= RADEON_SURF_SET(RADEON_SURF_MODE_1D, MODE);
      else
         surface->flags |= RADEON_SURF_SET(RADEON_SURF_MODE_LINEAR_ALIGNED, MODE);
   }
}

static VkResult
radv_patch_image_dimensions(struct radv_device *device, struct radv_image *image,
                            const struct radv_image_create_info *create_info, struct ac_surf_info *image_info)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   unsigned width = image->vk.extent.width;
   unsigned height = image->vk.extent.height;

   /*
    * minigbm sometimes allocates bigger images which is going to result in
    * weird strides and other properties. Lets be lenient where possible and
    * fail it on GFX10 (as we cannot cope there).
    *
    * Example hack: https://chromium-review.googlesource.com/c/chromiumos/platform/minigbm/+/1457777/
    */
   if (create_info->bo_metadata && radv_is_valid_opaque_metadata(device, create_info->bo_metadata)) {
      const struct radeon_bo_metadata *md = create_info->bo_metadata;

      if (pdev->info.gfx_level >= GFX10) {
         width = G_00A004_WIDTH_LO(md->metadata[3]) + (G_00A008_WIDTH_HI(md->metadata[4]) << 2) + 1;
         height = G_00A008_HEIGHT(md->metadata[4]) + 1;
      } else {
         width = G_008F18_WIDTH(md->metadata[4]) + 1;
         height = G_008F18_HEIGHT(md->metadata[4]) + 1;
      }
   }

   if (image->vk.extent.width == width && image->vk.extent.height == height)
      return VK_SUCCESS;

   if (width < image->vk.extent.width || height < image->vk.extent.height) {
      fprintf(stderr,
              "The imported image has smaller dimensions than the internal\n"
              "dimensions. Using it is going to fail badly, so we reject\n"
              "this import.\n"
              "(internal dimensions: %d x %d, external dimensions: %d x %d)\n",
              image->vk.extent.width, image->vk.extent.height, width, height);
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   } else if (pdev->info.gfx_level >= GFX10) {
      fprintf(stderr,
              "Tried to import an image with inconsistent width on GFX10.\n"
              "As GFX10 has no separate stride fields we cannot cope with\n"
              "an inconsistency in width and will fail this import.\n"
              "(internal dimensions: %d x %d, external dimensions: %d x %d)\n",
              image->vk.extent.width, image->vk.extent.height, width, height);
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   } else {
      fprintf(stderr,
              "Tried to import an image with inconsistent width on pre-GFX10.\n"
              "As GFX10 has no separate stride fields we cannot cope with\n"
              "an inconsistency and would fail on GFX10.\n"
              "(internal dimensions: %d x %d, external dimensions: %d x %d)\n",
              image->vk.extent.width, image->vk.extent.height, width, height);
   }
   image_info->width = width;
   image_info->height = height;

   return VK_SUCCESS;
}

static VkResult
radv_patch_image_from_extra_info(struct radv_device *device, struct radv_image *image,
                                 const struct radv_image_create_info *create_info, struct ac_surf_info *image_info)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   VkResult result = radv_patch_image_dimensions(device, image, create_info, image_info);
   if (result != VK_SUCCESS)
      return result;

   for (unsigned plane = 0; plane < image->plane_count; ++plane) {
      if (create_info->bo_metadata) {
         radv_patch_surface_from_metadata(device, &image->planes[plane].surface, create_info->bo_metadata);
      }

      if (radv_surface_has_scanout(device, create_info)) {
         image->planes[plane].surface.flags |= RADEON_SURF_SCANOUT;
         if (RADV_DEBUG(instance, NO_DISPLAY_DCC))
            image->planes[plane].surface.flags |= RADEON_SURF_DISABLE_DCC;
      }

      if (create_info->prime_blit_src && !pdev->info.sdma_supports_compression) {
         /* Older SDMA hw can't handle DCC */
         image->planes[plane].surface.flags |= RADEON_SURF_DISABLE_DCC;
      }
   }
   return VK_SUCCESS;
}

static VkFormat
radv_image_get_plane_format(const struct radv_physical_device *pdev, const struct radv_image *image, unsigned plane)
{
   if (radv_is_format_emulated(pdev, image->vk.format)) {
      if (plane == 0)
         return image->vk.format;
      if (radv_format_description(image->vk.format)->layout == UTIL_FORMAT_LAYOUT_ASTC)
         return vk_texcompress_astc_emulation_format(image->vk.format);
      else if (radv_bc_emulation_format(image->vk.format) != VK_FORMAT_UNDEFINED)
         return radv_bc_emulation_format(image->vk.format);
      else
         return vk_texcompress_etc2_emulation_format(image->vk.format);
   }

   return vk_format_get_plane_format(image->vk.format, plane);
}

static uint64_t
radv_get_surface_flags(struct radv_device *device, struct radv_image *image, unsigned plane_id,
                       const VkImageCreateInfo *pCreateInfo, VkFormat image_format)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   uint64_t flags;
   unsigned array_mode = radv_choose_tiling(device, image, image_format);
   VkFormat format = radv_image_get_plane_format(pdev, image, plane_id);
   const struct util_format_description *desc = radv_format_description(format);
   const VkImageAlignmentControlCreateInfoMESA *alignment =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_ALIGNMENT_CONTROL_CREATE_INFO_MESA);
   bool is_depth, is_stencil;

   is_depth = util_format_has_depth(desc);
   is_stencil = util_format_has_stencil(desc);

   flags = RADEON_SURF_SET(array_mode, MODE);

   switch (image->vk.image_type) {
   case VK_IMAGE_TYPE_1D:
      if (image->vk.array_layers > 1)
         flags |= RADEON_SURF_SET(RADEON_SURF_TYPE_1D_ARRAY, TYPE);
      else
         flags |= RADEON_SURF_SET(RADEON_SURF_TYPE_1D, TYPE);
      break;
   case VK_IMAGE_TYPE_2D:
      if (image->vk.array_layers > 1)
         flags |= RADEON_SURF_SET(RADEON_SURF_TYPE_2D_ARRAY, TYPE);
      else
         flags |= RADEON_SURF_SET(RADEON_SURF_TYPE_2D, TYPE);
      break;
   case VK_IMAGE_TYPE_3D:
      flags |= RADEON_SURF_SET(RADEON_SURF_TYPE_3D, TYPE);
      break;
   default:
      UNREACHABLE("unhandled image type");
   }

   if (image->vk.image_type == VK_IMAGE_TYPE_3D) {
      if ((image->vk.usage & VK_IMAGE_USAGE_2_COLOR_ATTACHMENT_BIT_KHR) &&
          !(image->vk.usage & VK_IMAGE_USAGE_2_STORAGE_BIT_KHR)) {
         /* Select a 2D swizzle mode for 3D CB render targets because it's optimal regardless of the
          * access pattern (CB prefers thin tiling). This optimization isn't applied to images that
          * can be used as storage because it mostly depends on the access pattern, and it's really
          * just a heuristic.
          */
         flags |= RADEON_SURF_VIEW_3D_AS_2D_ARRAY;
      }

      /* Xclipse samples 2D views of a 3D image as 2D array layers (radv_make_texture_descriptor). */
      if ((image->vk.create_flags & VK_IMAGE_CREATE_2_2D_VIEW_COMPATIBLE_BIT_EXT) && pdev->info.gfx11_shader_core)
         flags |= RADEON_SURF_VIEW_3D_AS_2D_ARRAY;

      if ((image->vk.usage & VK_IMAGE_USAGE_2_STORAGE_BIT_KHR) &&
          pdev->drirc.performance.prefer_2d_swizzle_for_3d_storage) {
         /* Some applications perform much better with a 2D swizzle mode for 3D storage images. */
         flags |= RADEON_SURF_VIEW_3D_AS_2D_ARRAY;
      }
   }

   /* Required for clearing/initializing a specific layer on GFX8. */
   flags |= RADEON_SURF_CONTIGUOUS_DCC_LAYERS;

   if (is_depth) {
      flags |= RADEON_SURF_ZBUFFER;

      if (is_depth && is_stencil && pdev->info.gfx_level <= GFX8) {
         if (!(image->vk.usage & VK_IMAGE_USAGE_2_DEPTH_STENCIL_ATTACHMENT_BIT_KHR))
            flags |= RADEON_SURF_NO_RENDER_TARGET;

         /* RADV doesn't support stencil pitch adjustment. As a result there are some spec gaps that
          * are not covered by CTS.
          *
          * For D+S images with pitch constraints due to rendertarget usage it can happen that
          * sampling from mipmaps beyond the base level of the descriptor is broken as the pitch
          * adjustment can't be applied to anything beyond the first level.
          */
         flags |= RADEON_SURF_NO_STENCIL_ADJUST;
      }

      if (radv_use_htile_for_image(device, image) && !(flags & RADEON_SURF_NO_RENDER_TARGET)) {
         if (radv_use_tc_compat_htile_for_image(device, image, image_format))
            flags |= RADEON_SURF_TC_COMPATIBLE_HTILE;
      } else {
         flags |= RADEON_SURF_NO_HTILE;
      }
   }

   if (is_stencil)
      flags |= RADEON_SURF_SBUFFER;

   if (pdev->info.gfx_level >= GFX9 && image->vk.image_type == VK_IMAGE_TYPE_3D &&
       vk_format_get_blocksizebits(image_format) == 128 && vk_format_is_compressed(image_format))
      flags |= RADEON_SURF_NO_RENDER_TARGET;

   radv_dcc_why = NULL;
   if (pdev->info.gfx_level < GFX12 &&
       !radv_use_dcc_for_image_early(device, image, pCreateInfo, image_format, &image->dcc_sign_reinterpret))
      flags |= RADEON_SURF_DISABLE_DCC;
   else if ((image->queue_family_mask & BITFIELD_BIT(RADV_QUEUE_TRANSFER)) && !pdev->info.sdma_supports_compression)
      radv_dcc_why = "transfer_queue_without_sdma_compression";

   if (!radv_use_fmask_for_image(device, image))
      flags |= RADEON_SURF_NO_FMASK;

   if (image->vk.create_flags & VK_IMAGE_CREATE_2_SPARSE_RESIDENCY_BIT_KHR) {
      flags |= RADEON_SURF_PRT | RADEON_SURF_NO_FMASK | RADEON_SURF_NO_HTILE |
               (pdev->info.gfx_level < GFX12 ? RADEON_SURF_DISABLE_DCC : 0);
   }

   /* Disable DCC for VRS rate images because the hw can't handle compression. */
   if (image->vk.usage & VK_IMAGE_USAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR)
      flags |= RADEON_SURF_VRS_RATE | (pdev->info.gfx_level < GFX12 ? RADEON_SURF_DISABLE_DCC : 0);
   if (!(image->vk.usage & (VK_IMAGE_USAGE_2_SAMPLED_BIT_KHR | VK_IMAGE_USAGE_2_STORAGE_BIT_KHR)))
      flags |= RADEON_SURF_NO_TEXTURE;
   if (image->vk.usage & (VK_IMAGE_USAGE_2_VIDEO_DECODE_DPB_BIT_KHR | VK_IMAGE_USAGE_2_VIDEO_ENCODE_DPB_BIT_KHR) &&
       !(image->vk.usage & (VK_IMAGE_USAGE_2_VIDEO_DECODE_DST_BIT_KHR | VK_IMAGE_USAGE_2_VIDEO_ENCODE_DST_BIT_KHR)))
      flags |= RADEON_SURF_VIDEO_REFERENCE;

   if (image->vk.usage & VK_IMAGE_USAGE_2_VIDEO_DECODE_DST_BIT_KHR)
      flags |= RADEON_SURF_DECODE_DST;
   if (image->vk.usage & VK_IMAGE_USAGE_2_VIDEO_ENCODE_SRC_BIT_KHR)
      flags |= RADEON_SURF_ENCODE_SRC;
   if (image->vk.create_flags & (VK_IMAGE_CREATE_2_ALIAS_BIT_KHR | VK_IMAGE_CREATE_2_SPARSE_ALIASED_BIT_KHR))
      flags |= RADEON_SURF_ALIASED;
   if (image->vk.create_flags & VK_IMAGE_CREATE_2_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT)
      flags |= RADEON_SURF_REPLAYABLE;

   if (image->vk.external_handle_types)
      flags |= RADEON_SURF_SHAREABLE;

   if (alignment && alignment->maximumRequestedAlignment) {
      bool is_4k_capable;

      if (!vk_format_is_depth_or_stencil(image_format)) {
         is_4k_capable =
            !(image->vk.usage & VK_IMAGE_USAGE_2_COLOR_ATTACHMENT_BIT_KHR) &&
            (pdev->info.gfx_level >= GFX12 || ((flags & RADEON_SURF_DISABLE_DCC) && (flags & RADEON_SURF_NO_FMASK)));
      } else {
         /* Depth-stencil format without DEPTH_STENCIL usage does not work either. */
         is_4k_capable = false;
      }

      if (is_4k_capable && alignment->maximumRequestedAlignment <= 4096)
         flags |= RADEON_SURF_PREFER_4K_ALIGNMENT;
      if (alignment->maximumRequestedAlignment <= 64 * 1024)
         flags |= RADEON_SURF_PREFER_64K_ALIGNMENT;
   }

   /* 4 KiB swizzle blocks for single-sample 2D colour images that are never rendered to, as the 540's
    * vendor driver picks (4KB_R_X where RADV picks 64KB_R_X). On by default on the 530, where perfax
    * 8x anisotropic filtering takes 12-14% less time on 1024 and 2048 textures, image load/store 2-7%
    * less and nothing is slower. RADV_XCLIPSE_TEX4K=0/1 overrides it. Images whose layout another
    * allocator or the sparse page size dictates keep the default. */
   if (pdev->info.xclipse_model != AC_XCLIPSE_NONE && !vk_format_is_depth_or_stencil(image_format) &&
       image->vk.samples == 1 && image->vk.image_type == VK_IMAGE_TYPE_2D &&
       image->vk.tiling == VK_IMAGE_TILING_OPTIMAL && !image->vk.external_handle_types &&
       vk_format_get_plane_count(image->vk.format) == 1 &&
       !(image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
       !(image->vk.usage & VK_IMAGE_USAGE_2_COLOR_ATTACHMENT_BIT_KHR)) {
      static int tex4k = -1;
      if (tex4k < 0) {
         const char *e = getenv("RADV_XCLIPSE_TEX4K");
         tex4k = e && e[0] ? e[0] == '1' : pdev->info.xclipse_model == AC_XCLIPSE_530;
      }
      if (tex4k)
         flags |= RADEON_SURF_PREFER_4K_ALIGNMENT;
   }

   if (image->vk.usage & VK_IMAGE_USAGE_2_HOST_TRANSFER_BIT_KHR)
      flags |= RADEON_SURF_HOST_TRANSFER | RADEON_SURF_NO_FMASK | RADEON_SURF_NO_HTILE |
               (pdev->info.gfx_level < GFX12 ? RADEON_SURF_DISABLE_DCC : 0);

   return flags;
}

void
radv_compose_swizzle(const struct util_format_description *desc, const VkComponentMapping *mapping,
                     enum pipe_swizzle swizzle[4])
{
   if (desc->format == PIPE_FORMAT_R64_UINT || desc->format == PIPE_FORMAT_R64_SINT) {
      /* 64-bit formats only support storage images and storage images
       * require identity component mappings. We use 32-bit
       * instructions to access 64-bit images, so we need a special
       * case here.
       *
       * The zw components are 1,0 so that they can be easily be used
       * by loads to create the w component, which has to be 0 for
       * NULL descriptors.
       */
      swizzle[0] = PIPE_SWIZZLE_X;
      swizzle[1] = PIPE_SWIZZLE_Y;
      swizzle[2] = PIPE_SWIZZLE_1;
      swizzle[3] = PIPE_SWIZZLE_0;
   } else if (!mapping) {
      for (unsigned i = 0; i < 4; i++)
         swizzle[i] = desc->swizzle[i];
   } else if (desc->colorspace == UTIL_FORMAT_COLORSPACE_ZS) {
      const unsigned char swizzle_xxxx[4] = {PIPE_SWIZZLE_X, PIPE_SWIZZLE_0, PIPE_SWIZZLE_0, PIPE_SWIZZLE_1};
      vk_format_compose_swizzles(mapping, swizzle_xxxx, swizzle);
   } else {
      vk_format_compose_swizzles(mapping, desc->swizzle, swizzle);
   }
}

void
radv_image_bo_set_metadata(struct radv_device *device, struct radv_image *image, struct radeon_winsys_bo *bo)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   static const VkComponentMapping fixedmapping;
   const uint32_t plane_id = 0; /* Always plane 0 to follow RadeonSI. */
   const VkFormat plane_format = radv_image_get_plane_format(pdev, image, plane_id);
   const unsigned plane_width = vk_format_get_plane_width(image->vk.format, plane_id, image->vk.extent.width);
   const unsigned plane_height = vk_format_get_plane_height(image->vk.format, plane_id, image->vk.extent.height);
   const struct radeon_surf *surface = &image->planes[plane_id].surface;
   const struct legacy_surf_level *base_level_info = pdev->info.gfx_level <= GFX8 ? &surface->u.legacy.level[0] : NULL;
   struct radeon_bo_metadata md;
   uint32_t desc[8];

   memset(&md, 0, sizeof(md));

   if (pdev->info.gfx_level >= GFX12) {
      md.u.gfx12.swizzle_mode = surface->u.gfx9.swizzle_mode;
      md.u.gfx12.dcc_max_compressed_block = surface->u.gfx9.color.dcc.max_compressed_block_size;
      md.u.gfx12.dcc_number_type = surface->u.gfx9.dcc_number_type;
      md.u.gfx12.dcc_data_format = surface->u.gfx9.dcc_data_format;
      md.u.gfx12.dcc_write_compress_disable = surface->u.gfx9.dcc_write_compress_disable;
      md.u.gfx12.scanout = (surface->flags & RADEON_SURF_SCANOUT) != 0;
      RADV_LOGI("[IMG_META] GFX12 swizzle=%u dcc_blk=%u dcc_num=%u dcc_fmt=%u dcc_wcd=%u scanout=%u",
                md.u.gfx12.swizzle_mode, md.u.gfx12.dcc_max_compressed_block,
                md.u.gfx12.dcc_number_type, md.u.gfx12.dcc_data_format,
                md.u.gfx12.dcc_write_compress_disable, md.u.gfx12.scanout);
   } else if (pdev->info.gfx_level >= GFX9) {
      const uint64_t dcc_offset = surface->display_dcc_offset ? surface->display_dcc_offset : surface->meta_offset;
      md.u.gfx9.swizzle_mode = surface->u.gfx9.swizzle_mode;
      md.u.gfx9.dcc_offset_256b = dcc_offset >> 8;
      md.u.gfx9.dcc_pitch_max = surface->u.gfx9.color.display_dcc_pitch_max;
      md.u.gfx9.dcc_independent_64b_blocks = surface->u.gfx9.color.dcc.independent_64B_blocks;
      md.u.gfx9.dcc_independent_128b_blocks = surface->u.gfx9.color.dcc.independent_128B_blocks;
      md.u.gfx9.dcc_max_compressed_block_size = surface->u.gfx9.color.dcc.max_compressed_block_size;
      md.u.gfx9.scanout = (surface->flags & RADEON_SURF_SCANOUT) != 0;
      RADV_LOGI("[IMG_META] GFX9 swizzle=%u dcc_off256=%llu dcc_pitch=%u dcc_64b=%u dcc_128b=%u dcc_blk=%u scanout=%u",
                md.u.gfx9.swizzle_mode, (unsigned long long)md.u.gfx9.dcc_offset_256b,
                md.u.gfx9.dcc_pitch_max, md.u.gfx9.dcc_independent_64b_blocks,
                md.u.gfx9.dcc_independent_128b_blocks, md.u.gfx9.dcc_max_compressed_block_size,
                md.u.gfx9.scanout);
   } else {
      md.u.legacy.microtile =
         surface->u.legacy.level[0].mode >= RADEON_SURF_MODE_1D ? RADEON_LAYOUT_TILED : RADEON_LAYOUT_LINEAR;
      md.u.legacy.macrotile =
         surface->u.legacy.level[0].mode >= RADEON_SURF_MODE_2D ? RADEON_LAYOUT_TILED : RADEON_LAYOUT_LINEAR;
      md.u.legacy.pipe_config = surface->u.legacy.pipe_config;
      md.u.legacy.bankw = surface->u.legacy.bankw;
      md.u.legacy.bankh = surface->u.legacy.bankh;
      md.u.legacy.tile_split = surface->u.legacy.tile_split;
      md.u.legacy.mtilea = surface->u.legacy.mtilea;
      md.u.legacy.num_banks = surface->u.legacy.num_banks;
      md.u.legacy.stride = surface->u.legacy.level[0].nblk_x * surface->bpe;
      md.u.legacy.scanout = (surface->flags & RADEON_SURF_SCANOUT) != 0;
   }

   RADV_LOGI("[IMG_META] surf_size=%llu surf_align=%llu flags=0x%llx blk_w=%u blk_h=%u",
             (unsigned long long)surface->surf_size,
             (unsigned long long)(1ULL << surface->alignment_log2),
             (unsigned long long)surface->flags,
             surface->blk_w, surface->blk_h);

   radv_make_texture_descriptor(device, image, false, (VkImageViewType)image->vk.image_type, plane_format,
                                &fixedmapping, 0, image->vk.mip_levels - 1, 0, image->vk.array_layers - 1, plane_width,
                                plane_height, image->vk.extent.depth, 0.0f, desc, NULL, NULL, NULL);

   radv_set_mutable_tex_desc_fields(device, image, base_level_info, plane_id, 0, 0, surface->blk_w, false, false, false,
                                    false, desc, NULL, 0);

   ac_surface_compute_umd_metadata(&pdev->info, surface, image->vk.mip_levels, desc, &md.size_metadata, md.metadata,
                                   RADV_DEBUG(instance, EXTRA_MD));

   device->ws->buffer_set_metadata(device->ws, bo, &md);
}

static void
radv_image_alloc_single_sample_cmask(const struct radv_device *device, const struct radv_image *image,
                                     struct radeon_surf *surf)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   /* Xclipse 920: no CMASK fast clears. The CB/TU follow GFX11 conventions (no CMASK), so
    * fast-cleared targets sample black and drop colour writes. */
   if (pdev->info.gfx11_shader_core)
      return;

   if (!surf->cmask_size || surf->cmask_offset || surf->bpe > 8 || image->vk.mip_levels > 1 ||
       image->vk.extent.depth > 1 || radv_image_has_dcc(image) || !radv_image_use_fast_clear_for_image_early(image) ||
       !image->exclusive || (image->vk.create_flags & VK_IMAGE_CREATE_2_SPARSE_BINDING_BIT_KHR) ||
       (image->vk.usage & VK_IMAGE_USAGE_2_HOST_TRANSFER_BIT_KHR))
      return;

   assert(image->vk.samples == 1);

   surf->cmask_offset = align64(surf->total_size, 1ull << surf->cmask_alignment_log2);
   surf->total_size = surf->cmask_offset + surf->cmask_size;
   surf->alignment_log2 = MAX2(surf->alignment_log2, surf->cmask_alignment_log2);
}

static void
radv_image_alloc_values(const struct radv_device *device, struct radv_image *image)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   /* images with modifiers can be potentially imported */
   if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT)
      return;

   if (radv_image_has_cmask(image) || (radv_image_has_dcc(image) && !image->support_comp_to_single)) {
      image->fce_pred_offset = image->size;
      image->size += 8 * image->vk.mip_levels;
   }

   if (radv_image_use_dcc_predication(device, image)) {
      image->dcc_pred_offset = image->size;
      image->size += 8 * image->vk.mip_levels;
   }

   if ((radv_image_has_dcc(image) && !image->support_comp_to_single) || radv_image_has_cmask(image) ||
       radv_image_has_htile(image)) {
      image->clear_value_offset = image->size;
      image->size += 8 * image->vk.mip_levels;
   }

   if (radv_image_has_tc_compat_zrange_metadata(device, image)) {
      /* Metadata for the TC-compatible HTILE hardware bug which
       * have to be fixed by updating ZRANGE_PRECISION when doing
       * fast depth clears to 0.0f.
       */
      image->tc_compat_zrange_offset = image->size;
      image->size += image->vk.mip_levels * 4;
   }

   if (pdev->info.gfx_level == GFX12) {
      /* Allocate HiZ metadata when the image has depth/stencil aspects to implement a workaround. */
      if ((pdev->gfx12_hiz_wa == RADV_GFX12_HIZ_WA_FULL || pdev->gfx12_hiz_wa == RADV_GFX12_HIZ_WA_FULL_REZ) &&
          radv_image_has_hiz(image) &&
          (image->vk.aspects == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))) {
         image->hiz_metadata_offset = image->size;
         image->size += image->vk.mip_levels * 4;
      }
   }
}

/* Determine if the image is affected by the pipe misaligned metadata issue
 * which requires to invalidate L2.
 */
static bool
radv_image_is_pipe_misaligned(const struct radv_image *image, const VkImageSubresourceRange *range)
{
   for (unsigned i = 0; i < image->plane_count; ++i) {
      const uint32_t first_mip_pipe_misaligned = image->planes[i].first_mip_pipe_misaligned;

      if (range) {
         if (range->baseMipLevel + range->levelCount - 1 >= first_mip_pipe_misaligned)
            return true;
      } else {
         /* Be conservative when the range is unknown because it's not possible to know which mips
          * are used.
          */
         if (first_mip_pipe_misaligned != UINT32_MAX)
            return true;
      }
   }

   return false;
}

bool
radv_image_is_l2_coherent(const struct radv_device *device, const struct radv_image *image,
                          const VkImageSubresourceRange *range)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (pdev->info.gfx_level >= GFX12) {
      return true; /* Everything is coherent with TC L2. */
   } else if (pdev->info.gfx_level >= GFX10) {
      return !radv_image_is_pipe_misaligned(image, range);
   } else if (pdev->info.gfx_level == GFX9) {
      if (image->vk.samples == 1 &&
          (image->vk.usage &
           (VK_IMAGE_USAGE_2_COLOR_ATTACHMENT_BIT_KHR | VK_IMAGE_USAGE_2_DEPTH_STENCIL_ATTACHMENT_BIT_KHR)) &&
          !vk_format_has_stencil(image->vk.format)) {
         /* Single-sample color and single-sample depth
          * (not stencil) are coherent with shaders on
          * GFX9.
          */
         return true;
      }
   }

   return false;
}

/**
 * Determine if the given image can be fast cleared.
 */
bool
radv_image_can_fast_clear(const struct radv_device *device, const struct radv_image *image)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   if (RADV_DEBUG(instance, NO_FAST_CLEARS))
      return false;

   if (vk_format_is_color(image->vk.format)) {
      if (!radv_image_has_cmask(image) && !radv_image_has_dcc(image))
         return false;

      /* RB+ doesn't work with CMASK fast clear on Stoney. */
      if (!radv_image_has_dcc(image) && pdev->info.family == CHIP_STONEY)
         return false;

      /* Fast-clears with CMASK aren't supported for 128-bit formats. */
      if (radv_image_has_cmask(image) && vk_format_get_blocksizebits(image->vk.format) > 64)
         return false;
   } else {
      if (!radv_image_has_htile(image))
         return false;
   }

   /* Do not fast clears 3D images. */
   if (image->vk.image_type == VK_IMAGE_TYPE_3D)
      return false;

   return true;
}

/**
 * Determine if the given image can be fast cleared using comp-to-single.
 */
static bool
radv_image_use_comp_to_single(const struct radv_device *device, const struct radv_image *image)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   /* comp-to-single is only available for GFX10+. */
   if (pdev->info.gfx_level < GFX10)
      return false;

   /* If the image can't be fast cleared, comp-to-single can't be used. */
   if (!radv_image_can_fast_clear(device, image))
      return false;

   /* If the image doesn't have DCC, it can't be fast cleared using comp-to-single */
   if (!radv_image_has_dcc(image))
      return false;

   /* It seems 8bpp and 16bpp require RB+ to work. */
   unsigned bytes_per_pixel = vk_format_get_blocksize(image->vk.format);
   if (bytes_per_pixel <= 2 && !pdev->info.rbplus_allowed)
      return false;

   return true;
}

static unsigned
radv_get_internal_plane_count(const struct radv_physical_device *pdev, VkFormat fmt)
{
   if (radv_is_format_emulated(pdev, fmt))
      return 2;
   return vk_format_get_plane_count(fmt);
}

static void
radv_image_reset_layout(const struct radv_physical_device *pdev, struct radv_image *image)
{
   image->size = 0;
   image->alignment = 1;

   image->tc_compatible_cmask = 0;
   image->fce_pred_offset = image->dcc_pred_offset = 0;
   image->clear_value_offset = image->tc_compat_zrange_offset = 0;

   unsigned plane_count = radv_get_internal_plane_count(pdev, image->vk.format);
   for (unsigned i = 0; i < plane_count; ++i) {
      VkFormat format = radv_image_get_plane_format(pdev, image, i);
      if (vk_format_has_depth(format))
         format = vk_format_depth_only(format);

      uint64_t flags = image->planes[i].surface.flags;
      uint64_t modifier = image->planes[i].surface.modifier;
      memset(image->planes + i, 0, sizeof(image->planes[i]));

      image->planes[i].surface.flags = flags;
      image->planes[i].surface.modifier = modifier;
      image->planes[i].surface.blk_w = vk_format_get_blockwidth(format);
      image->planes[i].surface.blk_h = vk_format_get_blockheight(format);
      image->planes[i].surface.bpe = vk_format_get_blocksize(format);

      /* align byte per element on dword */
      if (image->planes[i].surface.bpe == 3) {
         image->planes[i].surface.bpe = 4;
      }
   }
}

struct ac_surf_info
radv_get_ac_surf_info(struct radv_device *device, const struct radv_image *image)
{
   struct ac_surf_info info;

   memset(&info, 0, sizeof(info));

   info.width = image->vk.extent.width;
   info.height = image->vk.extent.height;
   info.depth = image->vk.extent.depth;
   info.samples = image->vk.samples;
   info.storage_samples = image->vk.samples;
   info.array_size = image->vk.array_layers;
   info.levels = image->vk.mip_levels;
   info.num_channels = vk_format_get_nr_components(image->vk.format);

   return info;
}

static void
radv_surface_init(struct radv_physical_device *pdev, const struct ac_surf_info *surf_info, struct radeon_surf *surf)
{
   uint32_t type = RADEON_SURF_GET(surf->flags, TYPE);
   uint32_t mode = RADEON_SURF_GET(surf->flags, MODE);

   struct ac_surf_config config;

   memcpy(&config.info, surf_info, sizeof(config.info));
   config.is_1d = type == RADEON_SURF_TYPE_1D || type == RADEON_SURF_TYPE_1D_ARRAY;
   config.is_3d = type == RADEON_SURF_TYPE_3D;
   config.is_cube = type == RADEON_SURF_TYPE_CUBEMAP;
   config.is_array = type == RADEON_SURF_TYPE_1D_ARRAY || type == RADEON_SURF_TYPE_2D_ARRAY;
   config.blk_w = surf->blk_w;
   config.blk_h = surf->blk_h;
   config.bpe = surf->bpe;
   config.surf_flags = surf->flags;
   config.modifier = surf->modifier;

   if (pdev->info.gfx_level >= GFX9) {
      config.gfx9.swizzle_mode = surf->u.gfx9.swizzle_mode;
      config.gfx9.dcc_number_type = surf->u.gfx9.dcc_number_type;
      config.gfx9.dcc_data_format = surf->u.gfx9.dcc_data_format;
      config.gfx9.dcc_max_compressed_block_size = surf->u.gfx9.color.dcc.max_compressed_block_size;
      config.gfx9.dcc_independent_64B_blocks = surf->u.gfx9.color.dcc.independent_64B_blocks;
      config.gfx9.dcc_independent_128B_blocks = surf->u.gfx9.color.dcc.independent_128B_blocks;
      config.gfx9.dcc_write_compress_disable = surf->u.gfx9.dcc_write_compress_disable;
      config.gfx9.display_dcc_pitch_max = surf->u.gfx9.color.display_dcc_pitch_max;
   } else {
      config.gfx6.pipe_config = surf->u.legacy.pipe_config;
      config.gfx6.bankw = surf->u.legacy.bankw;
      config.gfx6.bankh = surf->u.legacy.bankh;
      config.gfx6.tile_split = surf->u.legacy.tile_split;
      config.gfx6.mtilea = surf->u.legacy.mtilea;
      config.gfx6.num_banks = surf->u.legacy.num_banks;
   }

   ac_compute_surface(pdev->addrlib, &pdev->info, &config, mode, surf);
}

/* Return the first mip level which is pipe-misaligned with metadata, UINT32_MAX means no mips are
 * affected and zero means all mips.
 */
static uint32_t
radv_image_get_first_mip_pipe_misaligned(const struct radv_device *device, const struct radv_image *image,
                                         uint32_t plane_id)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const int log2_samples = util_logbase2(image->vk.samples);
   uint32_t first_mip = UINT32_MAX;

   /* Add a special case for mips in the metadata mip-tail for GFX11. */
   if (pdev->info.gfx_level >= GFX11) {
      if (image->vk.mip_levels > 1 && (radv_image_has_dcc(image) || radv_image_has_htile(image))) {
         first_mip = image->planes[plane_id].surface.num_meta_levels;
      }
   }

   VkFormat fmt = radv_image_get_plane_format(pdev, image, plane_id);
   int log2_bpp = util_logbase2(vk_format_get_blocksize(fmt));
   int log2_bpp_and_samples;

   if (pdev->info.gfx_level >= GFX10_3) {
      log2_bpp_and_samples = log2_bpp + log2_samples;
   } else {
      if (vk_format_has_depth(image->vk.format) && image->vk.array_layers >= 8) {
         log2_bpp = 2;
      }

      log2_bpp_and_samples = MIN2(6, log2_bpp + log2_samples);
   }

   int num_pipes = G_0098F8_NUM_PIPES(pdev->info.gb_addr_config);
   int overlap = MAX2(0, log2_bpp_and_samples + num_pipes - 8);

   if (vk_format_has_depth(image->vk.format)) {
      if (radv_image_is_tc_compat_htile(image) && (pdev->info.tcc_rb_non_coherent || overlap)) {
         first_mip = 0;
      }
   } else {
      int max_compressed_frags = G_0098F8_MAX_COMPRESSED_FRAGS(pdev->info.gb_addr_config);
      int log2_samples_frag_diff = MAX2(0, log2_samples - max_compressed_frags);
      int samples_overlap = MIN2(log2_samples, overlap);

      /* TODO: It shouldn't be necessary if the image has DCC but
       * not readable by shader.
       */
      if ((radv_image_has_dcc(image) || radv_image_is_tc_compat_cmask(image)) &&
          (pdev->info.tcc_rb_non_coherent || (samples_overlap > log2_samples_frag_diff))) {
         first_mip = 0;
      }
   }

   return first_mip;
}

static void
radv_image_init_first_mip_pipe_misaligned(const struct radv_device *device, struct radv_image *image)
{
   for (uint32_t i = 0; i < image->plane_count; i++) {
      image->planes[i].first_mip_pipe_misaligned = radv_image_get_first_mip_pipe_misaligned(device, image, i);
   }
}

/* Xclipse (on by default): BC5_UNORM's EAC_R11G11 plane and BC7's BC3 plane can share plane 0's memory.
 * All are 16-byte 4x4 blocks, and every write into the image then transcodes either straight from the
 * copy's source buffer (radv_CmdCopyBufferToImage2) or in place (a copy into plane 0, then
 * radv_meta_decode_bc reading and writing each block where it is). Only when the two surfaces are laid
 * out identically. */
static bool
radv_xclipse_bc_can_alias(const struct radv_physical_device *pdev, const struct radv_image *image,
                          const struct radv_image_create_info *create_info)
{
   /* BC7 (both on a BC3 or ASTC 4x4 carrier, 16-byte blocks too) shares the same way. */
   const bool bc7 = image->vk.format == VK_FORMAT_BC7_UNORM_BLOCK ||
                    (image->vk.format == VK_FORMAT_BC7_SRGB_BLOCK &&
                     radv_bc_emulation_format(VK_FORMAT_BC7_SRGB_BLOCK) != VK_FORMAT_R8G8B8A8_SRGB);
   /* BC4 and BC5_SNORM on their EAC carriers (8 and 16 bytes) too, under the BC5 switch. */
   const bool eac = image->vk.format == VK_FORMAT_BC5_UNORM_BLOCK ||
                    ((image->vk.format == VK_FORMAT_BC4_UNORM_BLOCK || image->vk.format == VK_FORMAT_BC4_SNORM_BLOCK ||
                      image->vk.format == VK_FORMAT_BC5_SNORM_BLOCK) &&
                     vk_format_get_blocksize(radv_bc_emulation_format(image->vk.format)) ==
                        vk_format_get_blocksize(image->vk.format));
   if (!((pdev->xclipse_bc5_alias && eac) || (pdev->xclipse_bc7_alias && bc7)) ||
       !radv_is_format_emulated(pdev, image->vk.format) || image->disjoint || create_info->bo_metadata ||
       (image->vk.create_flags & VK_IMAGE_CREATE_2_SPARSE_BINDING_BIT_KHR))
      return false;

   const struct radeon_surf *a = &image->planes[0].surface, *b = &image->planes[1].surface;
   const bool same = a->bpe == b->bpe && a->blk_w == b->blk_w && a->blk_h == b->blk_h && a->is_linear == b->is_linear &&
                     a->surf_size == b->surf_size && a->total_size == b->total_size &&
                     a->alignment_log2 == b->alignment_log2 && a->u.gfx9.swizzle_mode == b->u.gfx9.swizzle_mode &&
                     a->u.gfx9.surf_pitch == b->u.gfx9.surf_pitch && a->u.gfx9.surf_height == b->u.gfx9.surf_height &&
                     a->u.gfx9.surf_slice_size == b->u.gfx9.surf_slice_size &&
                     !memcmp(a->u.gfx9.offset, b->u.gfx9.offset, sizeof(a->u.gfx9.offset)) &&
                     !memcmp(a->u.gfx9.pitch, b->u.gfx9.pitch, sizeof(a->u.gfx9.pitch));
   if (!same)
      RADV_LOGI("[BC5ALIAS] %ux%u: plane layouts differ (swizzle %u/%u size %llu/%llu), not aliased",
                image->vk.extent.width, image->vk.extent.height, a->u.gfx9.swizzle_mode, b->u.gfx9.swizzle_mode,
                (unsigned long long)a->total_size, (unsigned long long)b->total_size);
   return same;
}

VkResult
radv_image_create_layout(struct radv_device *device, struct radv_image_create_info create_info,
                         const struct VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_info,
                         const struct VkVideoProfileListInfoKHR *profile_list, struct radv_image *image)
{
   struct radv_physical_device *pdev = radv_device_physical(device);

   /* Log image create layout entry. */
   RADV_LOGI("[IMG_LAYOUT_IN] fmt=%d %ux%u tiling=%d usage=0x%x",
             (int)image->vk.format,
             image->vk.extent.width, image->vk.extent.height,
             (int)image->vk.tiling,
             image->vk.usage);

   /* Clear the pCreateInfo pointer so we catch issues in the delayed case when we test in the
    * common internal case. */
   create_info.vk_info = NULL;

   struct ac_surf_info image_info = radv_get_ac_surf_info(device, image);
   VkResult result = radv_patch_image_from_extra_info(device, image, &create_info, &image_info);
   if (result != VK_SUCCESS)
      return result;

   assert(!mod_info || mod_info->drmFormatModifierPlaneCount >= image->plane_count);

   radv_image_reset_layout(pdev, image);

   /*
    * Due to how the decoder works, the user can't supply an oversized image, because if it attempts
    * to sample it later with a linear filter, it will get garbage after the height it wants,
    * so we let the user specify the width/height unaligned, and align them preallocation.
    */
   if (image->vk.usage & (VK_IMAGE_USAGE_2_VIDEO_DECODE_DST_BIT_KHR | VK_IMAGE_USAGE_2_VIDEO_DECODE_DPB_BIT_KHR |
                          VK_IMAGE_USAGE_2_VIDEO_ENCODE_DPB_BIT_KHR)) {
      if (!device->vk.enabled_features.videoMaintenance1)
         assert(profile_list);

      const bool is_linear = RADEON_SURF_GET(image->planes[0].surface.flags, MODE) == RADEON_SURF_MODE_LINEAR_ALIGNED ||
                             image->planes[0].surface.modifier == DRM_FORMAT_MOD_LINEAR;

      /* Only linear decode target requires the custom alignment. */
      if (is_linear || !(image->vk.usage & VK_IMAGE_USAGE_2_VIDEO_DECODE_DST_BIT_KHR)) {
         uint32_t width_align, height_align;
         radv_video_get_profile_alignments(pdev, profile_list, &width_align, &height_align);
         image_info.width = align(image_info.width, width_align);
         image_info.height = align(image_info.height, height_align);
      }

      if (radv_has_uvd(pdev) && image->vk.usage & VK_IMAGE_USAGE_2_VIDEO_DECODE_DPB_BIT_KHR) {
         radv_video_get_uvd_dpb_image(pdev, profile_list, image);
         return VK_SUCCESS;
      }

      if (image->vk.usage & VK_IMAGE_USAGE_2_VIDEO_ENCODE_DPB_BIT_KHR) {
         assert(profile_list);
         radv_video_get_enc_dpb_image(device, profile_list, image, &create_info);
         return VK_SUCCESS;
      }
   }

   unsigned plane_count = radv_get_internal_plane_count(pdev, image->vk.format);
   image->xclipse_bc_alias = false;
   for (unsigned plane = 0; plane < plane_count; ++plane) {
      struct ac_surf_info info = image_info;
      uint64_t offset;
      unsigned stride;

      info.width = vk_format_get_plane_width(image->vk.format, plane, info.width);
      info.height = vk_format_get_plane_height(image->vk.format, plane, info.height);

      if (create_info.no_metadata_planes || (pdev->info.gfx_level < GFX12 && plane_count > 1)) {
         image->planes[plane].surface.flags |= RADEON_SURF_DISABLE_DCC | RADEON_SURF_NO_FMASK | RADEON_SURF_NO_HTILE;
      }

      if (plane > 0 &&
          image->vk.usage & (VK_IMAGE_USAGE_2_VIDEO_DECODE_DST_BIT_KHR | VK_IMAGE_USAGE_2_VIDEO_ENCODE_SRC_BIT_KHR)) {
         image->planes[plane].surface.flags |= RADEON_SURF_FORCE_SWIZZLE_MODE;
         image->planes[plane].surface.u.gfx9.swizzle_mode = image->planes[0].surface.u.gfx9.swizzle_mode;
      }

      radv_surface_init(pdev, &info, &image->planes[plane].surface);

      if (plane == 0) {
         if (!radv_use_dcc_for_image_late(device, image))
            ac_surface_zero_dcc_fields(&image->planes[0].surface);

         if (pdev->info.gfx_level >= GFX12) {
            const enum pipe_format format = radv_format_to_pipe_format(radv_image_get_plane_format(pdev, image, 0));

            /* Set DCC tilings for both color and depth/stencil. Only the first plane is used with
             * BO metadata.
             */
            image->planes[0].surface.u.gfx9.dcc_number_type = ac_get_cb_number_type(format);
            image->planes[0].surface.u.gfx9.dcc_data_format = ac_get_cb_format(pdev->info.gfx_level, format);
            image->planes[0].surface.u.gfx9.dcc_write_compress_disable = false;
         }
      }

      if (create_info.bo_metadata && !mod_info &&
          !ac_surface_apply_umd_metadata(&pdev->info, &image->planes[plane].surface, image->vk.samples,
                                         image->vk.mip_levels, create_info.bo_metadata->size_metadata,
                                         create_info.bo_metadata->metadata))
         return VK_ERROR_INVALID_EXTERNAL_HANDLE;

      if (!create_info.no_metadata_planes && !create_info.bo_metadata && plane_count == 1 && !mod_info)
         radv_image_alloc_single_sample_cmask(device, image, &image->planes[plane].surface);

      if (mod_info) {
         if (mod_info->pPlaneLayouts[plane].rowPitch % image->planes[plane].surface.bpe ||
             !mod_info->pPlaneLayouts[plane].rowPitch) {
            if (ac_xclipse_log_level() >= 1)
               mesa_logi("[ANB-FAIL] rowPitch=%" PRIu64 " not a multiple of bpe=%u (or zero)",
                         mod_info->pPlaneLayouts[plane].rowPitch, image->planes[plane].surface.bpe);
            return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
         }

         offset = mod_info->pPlaneLayouts[plane].offset;
         stride = mod_info->pPlaneLayouts[plane].rowPitch / image->planes[plane].surface.bpe;
      } else {
         offset = image->disjoint ? 0 : align64(image->size, 1ull << image->planes[plane].surface.alignment_log2);
         stride = 0; /* 0 means no override */
         if (plane == 1 && radv_xclipse_bc_can_alias(pdev, image, &create_info)) {
            offset = image->planes[0].surface.u.gfx9.surf_offset;
            /* The planes share memory, so they must share the tile swizzle (pipe/bank XOR) as well.
             * Each surface draws its own, and with plane 0 at 64 and plane 1 at 0 the transcode (plane 1)
             * and every copy (plane 0) addressed mips 3 and 4 of a 1024x1024 BC5 differently: an
             * image-to-image copy left them zero (probe/gfx/fo4bc5, Fallout 4 normal maps). */
            image->planes[1].surface.tile_swizzle = image->planes[0].surface.tile_swizzle;
            image->xclipse_bc_alias = true;
         }
      }

      if (!ac_surface_override_offset_stride(&pdev->info, &image->planes[plane].surface, image->vk.array_layers,
                                             image->vk.mip_levels, offset, stride)) {
         if (ac_xclipse_log_level() >= 1)
            mesa_logi("[ANB-FAIL] ac_surface_override_offset_stride rejected offset=%" PRIu64 " stride=%u bpe=%u (surface pitch %u, sw %u)",
                      offset, stride, image->planes[plane].surface.bpe,
                      image->planes[plane].surface.u.gfx9.surf_pitch, image->planes[plane].surface.u.gfx9.swizzle_mode);
         return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
      }

      /* Validate DCC offsets in modifier layout. */
      if (plane_count == 1 && mod_info) {
         unsigned mem_planes = ac_surface_get_nplanes(&image->planes[plane].surface);
         if (mod_info->drmFormatModifierPlaneCount != mem_planes) {
            if (ac_xclipse_log_level() >= 1)
               mesa_logi("[ANB-FAIL] plane count mismatch: modifier says %u, surface has %u",
                         mod_info->drmFormatModifierPlaneCount, mem_planes);
            return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
         }

         for (unsigned i = 1; i < mem_planes; ++i) {
            if (ac_surface_get_plane_offset(pdev->info.gfx_level, &image->planes[plane].surface, i, 0) !=
                mod_info->pPlaneLayouts[i].offset)
               return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
         }
      }

      image->size = MAX2(image->size, offset + image->planes[plane].surface.total_size);
      image->alignment = MAX2(image->alignment, 1 << image->planes[plane].surface.alignment_log2);

      image->planes[plane].format = radv_image_get_plane_format(pdev, image, plane);
   }

   image->tc_compatible_cmask = radv_image_has_cmask(image) && radv_use_tc_compat_cmask_for_image(device, image);

   if (pdev->info.gfx_level >= GFX10 && pdev->info.gfx_level < GFX12)
      radv_image_init_first_mip_pipe_misaligned(device, image);

   image->support_comp_to_single = radv_image_use_comp_to_single(device, image);

   radv_image_alloc_values(device, image);

   assert(image->planes[0].surface.surf_size);
   assert(image->planes[0].surface.modifier == DRM_FORMAT_MOD_INVALID ||
          ac_modifier_has_dcc(image->planes[0].surface.modifier) ==
             (pdev->info.gfx_level >= GFX12 ? image->planes[0].surface.u.gfx9.gfx12_enable_dcc
                                            : radv_image_has_dcc(image)));

   /* Log image layout. */
   {
      const struct radeon_surf *s0 = &image->planes[0].surface;
      RADV_LOGI("[IMG_LAYOUT] %ux%u fmt=%d tiling=%d size=%llu align=%u swizzle=%u",
                image->vk.extent.width, image->vk.extent.height,
                (int)image->vk.format,
                (int)image->vk.tiling,
                (unsigned long long)image->size,
                image->alignment,
                s0->u.gfx9.swizzle_mode);
      RADV_LOGI("[IMG_LAYOUT] surf_size=%llu total_size=%llu bpe=%u nplanes=%u is_linear=%u",
                (unsigned long long)s0->surf_size,
                (unsigned long long)s0->total_size,
                s0->bpe,
                image->plane_count,
                s0->is_linear);
   }

   return VK_SUCCESS;
}

static void
radv_destroy_image(struct radv_device *device, const VkAllocationCallbacks *pAllocator, struct radv_image *image)
{
   struct radv_physical_device *pdev = radv_device_physical(device);
   struct radv_instance *instance = radv_physical_device_instance(pdev);

   if ((image->vk.create_flags & VK_IMAGE_CREATE_2_SPARSE_BINDING_BIT_KHR) && image->bindings[0].bo)
      radv_bo_destroy(device, &image->vk.base, image->bindings[0].bo);

   if (image->xclipse_bc6h_alt) {
      radv_destroy_image(device, NULL, image->xclipse_bc6h_alt);
      radv_free_memory(device, NULL, radv_device_memory_from_handle(image->xclipse_bc6h_alt_mem));
      image->xclipse_bc6h_alt = NULL;
   }

   if (image->xclipse_fmt96) {
      radv_destroy_image(device, NULL, image->xclipse_fmt96);
      radv_free_memory(device, NULL, radv_device_memory_from_handle(image->xclipse_fmt96_mem));
      image->xclipse_fmt96 = NULL;
   }

#if DETECT_OS_ANDROID
   /* Bind-time ANB memory is allocated with the device allocator because
    * vkBindImageMemory2() has no allocation callbacks. Create-time ANB is
    * allocated with vkCreateImage()'s pAllocator and is freed by
    * vk_image_destroy().
    */
   if (vk_image_is_android_native_buffer_alias(&image->vk) && image->vk.anb_memory != VK_NULL_HANDLE) {
      radv_FreeMemory(radv_device_to_handle(device), image->vk.anb_memory, &device->vk.alloc);
      image->vk.anb_memory = VK_NULL_HANDLE;
   }
#endif

   for (uint32_t i = 0; i < ARRAY_SIZE(image->bindings); i++) {
      if (!image->bindings[i].addr)
         continue;

      vk_address_binding_report(&instance->vk, &image->vk.base, image->bindings[i].addr, image->bindings[i].range,
                                VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
   }

   radv_rmv_log_resource_destroy(device, (uint64_t)radv_image_to_handle(image));
   vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

static void
radv_image_print_info(struct radv_device *device, struct radv_image *image)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   fprintf(stderr, "Image:\n");
   fprintf(stderr,
           "  Info: size=%" PRIu64 ", alignment=%" PRIu32 ", "
           "width=%" PRIu32 ", height=%" PRIu32 ", depth=%" PRIu32 ", "
           "array_size=%" PRIu32 ", levels=%" PRIu32 "\n",
           image->size, image->alignment, image->vk.extent.width, image->vk.extent.height, image->vk.extent.depth,
           image->vk.array_layers, image->vk.mip_levels);
   for (unsigned i = 0; i < image->plane_count; ++i) {
      const struct radv_image_plane *plane = &image->planes[i];
      const struct radeon_surf *surf = &plane->surface;
      uint64_t offset = ac_surface_get_plane_offset(pdev->info.gfx_level, &plane->surface, 0, 0);

      fprintf(stderr, "  Plane[%u]: vkformat=%s, offset=%" PRIu64 "\n", i, vk_Format_to_str(plane->format), offset);

      ac_surface_print_info(stderr, &pdev->info, surf);
   }
}

static VkResult
radv_select_modifier(const struct radv_device *dev, VkFormat format,
                     const struct VkImageDrmFormatModifierListCreateInfoEXT *mod_list, uint64_t *modifier)
{
   const struct radv_physical_device *pdev = radv_device_physical(dev);
   unsigned mod_count;
   uint64_t *mods;

   assert(mod_list->drmFormatModifierCount);

   /* We can allow everything here as it does not affect order and the application
    * is only allowed to specify modifiers that we support. */
   const struct ac_modifier_options modifier_options = {
      .dcc = true,
      .dcc_retile = true,
   };

   ac_get_supported_modifiers(&pdev->info, &modifier_options, radv_format_to_pipe_format(format), &mod_count, NULL);

   mods = calloc(mod_count, sizeof(*mods));
   if (!mods)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   ac_get_supported_modifiers(&pdev->info, &modifier_options, radv_format_to_pipe_format(format), &mod_count, mods);

   for (unsigned i = 0; i < mod_count; ++i) {
      for (uint32_t j = 0; j < mod_list->drmFormatModifierCount; ++j) {
         if (mods[i] == mod_list->pDrmFormatModifiers[j]) {
            free(mods);
            *modifier = mod_list->pDrmFormatModifiers[j];
            return VK_SUCCESS;
         }
      }
   }

   free(mods);
   return VK_ERROR_UNKNOWN;
}

VkResult
radv_image_init_layout(struct radv_device *device, struct radv_image_create_info create_info, uint64_t modifier,
                       const struct VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_info,
                       const struct VkVideoProfileListInfoKHR *profile_list, struct radv_image *image)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const VkImageCreateInfo *pCreateInfo = create_info.vk_info;
   VkFormat format = radv_select_android_external_format(pCreateInfo->pNext, pCreateInfo->format);
   unsigned plane_count = radv_get_internal_plane_count(pdev, format);

   for (unsigned plane = 0; plane < plane_count; ++plane) {
      image->planes[plane].surface.flags = radv_get_surface_flags(device, image, plane, pCreateInfo, format);
      image->planes[plane].surface.modifier = modifier;
   }

   return radv_image_create_layout(device, create_info, mod_info, profile_list, image);
}

VkResult
radv_image_create(VkDevice _device, const struct radv_image_create_info *create_info,
                  const VkAllocationCallbacks *alloc, VkImage *pImage, bool is_internal)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   const VkImageCreateInfo *pCreateInfo = create_info->vk_info;
   uint64_t modifier = DRM_FORMAT_MOD_INVALID;
   struct radv_image *image = NULL;
   VkFormat format = radv_select_android_external_format(pCreateInfo->pNext, pCreateInfo->format);
   const struct VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
   const struct VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
   const struct VkVideoProfileListInfoKHR *profile_list =
      vk_find_struct_const(pCreateInfo->pNext, VIDEO_PROFILE_LIST_INFO_KHR);
   uint64_t replay_address = 0;
   VkResult result;

   unsigned plane_count = radv_get_internal_plane_count(pdev, format);

   const size_t image_struct_size = sizeof(*image) + sizeof(struct radv_image_plane) * plane_count;

   image = vk_zalloc2(&device->vk.alloc, alloc, image_struct_size, 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_image_init(&device->vk, &image->vk, pCreateInfo);

   image->plane_count = vk_format_get_plane_count(format);
   image->disjoint = image->plane_count > 1 && image->vk.create_flags & VK_IMAGE_CREATE_2_DISJOINT_BIT_KHR;

   image->exclusive =
      image->vk.sharing_mode == VK_SHARING_MODE_EXCLUSIVE || pdev->drirc.performance.force_exclusive_image;

   if (!image->exclusive) {
      assert(image->vk.sharing_mode == VK_SHARING_MODE_CONCURRENT);
      for (uint32_t i = 0; i < pCreateInfo->queueFamilyIndexCount; ++i)
         image->queue_family_mask |= 1u << vk_queue_to_radv(pdev, pCreateInfo->pQueueFamilyIndices[i]);

      /* This queue never really accesses the image. */
      image->queue_family_mask &= ~(1u << RADV_QUEUE_SPARSE);
   }

   if (mod_list) {
      result = radv_select_modifier(device, format, mod_list, &modifier);
      if (result != VK_SUCCESS) {
         radv_destroy_image(device, alloc, image);
         return vk_errorf(device, result, "Invalid modifier specified");
      }
   } else if (explicit_mod) {
      modifier = explicit_mod->drmFormatModifier;
   }

   if ((image->vk.external_handle_types & VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID) ||
       vk_image_is_android_native_buffer_alias(&image->vk)) {
#if DETECT_OS_ANDROID
      if (image->vk.external_handle_types & VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)
         image->vk.ahb_format = radv_ahb_format_for_vk_format(image->vk.format);
#endif

      result = vk_android_init_deferred_image(&device->vk, &image->vk, pCreateInfo, alloc);
      if (result != VK_SUCCESS) {
         radv_destroy_image(device, alloc, image);
         return result;
      }

      *pImage = radv_image_to_handle(image);
      assert(!(image->vk.create_flags & VK_IMAGE_CREATE_2_SPARSE_BINDING_BIT_KHR));
      return VK_SUCCESS;
   }

   result = radv_image_init_layout(device, *create_info, modifier, explicit_mod, profile_list, image);
   if (result != VK_SUCCESS) {
      radv_destroy_image(device, alloc, image);
      return result;
   }
   radv_log_dcc_decision(device, image, create_info->vk_info, image->vk.format, "layout",
                         radv_image_has_dcc(image) ? NULL : (radv_dcc_why ? radv_dcc_why : "no_dcc"));

   if (image->vk.create_flags & VK_IMAGE_CREATE_2_SPARSE_BINDING_BIT_KHR) {
      enum radeon_bo_flag flags = RADEON_FLAG_VIRTUAL;

      if (image->vk.create_flags & VK_IMAGE_CREATE_2_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT) {
         flags |= RADEON_FLAG_REPLAYABLE;

         const VkOpaqueCaptureDescriptorDataCreateInfoEXT *opaque_info =
            vk_find_struct_const(create_info->vk_info->pNext, OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT);
         if (opaque_info)
            replay_address = *((const uint64_t *)opaque_info->opaqueCaptureDescriptorData);
      }

      if (image->vk.create_flags & VK_IMAGE_CREATE_DESCRIPTOR_HEAP_CAPTURE_REPLAY_BIT_EXT) {
         flags |= RADEON_FLAG_REPLAYABLE;

         const VkOpaqueCaptureDataCreateInfoEXT *opaque_info =
            vk_find_struct_const(create_info->vk_info->pNext, OPAQUE_CAPTURE_DATA_CREATE_INFO_EXT);
         if (opaque_info && opaque_info->pData)
            replay_address = *((const uint64_t *)opaque_info->pData->address);
      }

      image->alignment = MAX2(image->alignment, 4096);
      image->size = align64(image->size, image->alignment);

      result = radv_bo_create(device, &image->vk.base, image->size, image->alignment, 0, flags,
                              RADV_BO_PRIORITY_VIRTUAL, replay_address, true, &image->bindings[0].bo);
      if (result != VK_SUCCESS) {
         radv_destroy_image(device, alloc, image);
         return vk_error(device, result);
      }

      image->bindings[0].addr = radv_buffer_get_va(image->bindings[0].bo);
   }

   if (RADV_DEBUG(instance, IMG)) {
      radv_image_print_info(device, image);
   }

   *pImage = radv_image_to_handle(image);

   radv_rmv_log_image_create(device, pCreateInfo, is_internal, *pImage);
   if (image->bindings[0].bo)
      radv_rmv_log_image_bind(device, 0, *pImage);
   return VK_SUCCESS;
}

unsigned
radv_plane_from_aspect(VkImageAspectFlags mask)
{
   switch (mask) {
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return 1;
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return 2;
   case VK_IMAGE_ASPECT_MEMORY_PLANE_3_BIT_EXT:
      return 3;
   default:
      return 0;
   }
}

VkFormat
radv_get_aspect_format(struct radv_image *image, VkImageAspectFlags mask)
{
   switch (mask) {
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
      return image->planes[0].format;
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
      return image->planes[1].format;
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
      return image->planes[2].format;
   case VK_IMAGE_ASPECT_STENCIL_BIT:
      return vk_format_stencil_only(image->vk.format);
   case VK_IMAGE_ASPECT_DEPTH_BIT:
      return vk_format_depth_only(image->vk.format);
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return vk_format_depth_only(image->vk.format);
   default:
      return image->vk.format;
   }
}

bool
radv_layout_is_htile_compressed(const struct radv_device *device, const struct radv_image *image, unsigned level,
                                VkImageLayout layout, unsigned queue_mask)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   /* Don't compress exclusive images used on transfer queues when SDMA doesn't support HTILE. */
   if (queue_mask == BITFIELD_BIT(RADV_QUEUE_TRANSFER) && !pdev->info.sdma_supports_compression)
      return false;

   switch (layout) {
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
      return radv_htile_enabled(image, level);
   case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      return radv_tc_compat_htile_enabled(image, level) ||
             (radv_htile_enabled(image, level) && queue_mask == (1u << RADV_QUEUE_GENERAL));
   case VK_IMAGE_LAYOUT_GENERAL:
      /* It should be safe to enable TC-compat HTILE with
       * VK_IMAGE_LAYOUT_GENERAL if we are not in a render loop and
       * if the image doesn't have the storage bit set. This
       * improves performance for apps that use GENERAL for the main
       * depth pass because this allows compression and this reduces
       * the number of decompressions from/to GENERAL.
       */
      if (radv_tc_compat_htile_enabled(image, level) && queue_mask & (1u << RADV_QUEUE_GENERAL) &&
          !pdev->drirc.debug.disable_tc_compat_htile_general) {
         return true;
      } else {
         return false;
      }
   case VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT:
      /* Do not compress HTILE with feedback loops because we can't read&write it without
       * introducing corruption.
       */
      return false;
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
      if (radv_tc_compat_htile_enabled(image, level) ||
          (radv_htile_enabled(image, level) &&
           !(image->vk.usage & (VK_IMAGE_USAGE_2_SAMPLED_BIT_KHR | VK_IMAGE_USAGE_2_INPUT_ATTACHMENT_BIT_KHR)))) {
         /* Keep HTILE compressed if the image is only going to
          * be used as a depth/stencil read-only attachment.
          */
         return true;
      } else {
         return false;
      }
      break;
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
   case VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ:
      return radv_tc_compat_htile_enabled(image, level);
   default:
      UNREACHABLE("Invalid image layouts!");
   }
}

bool
radv_layout_can_fast_clear(const struct radv_device *device, const struct radv_image *image, unsigned level,
                           VkImageLayout layout, unsigned queue_mask)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (radv_dcc_enabled(image, level) && !radv_layout_dcc_compressed(device, image, level, layout, queue_mask))
      return false;

   if (!(image->vk.usage & RADV_IMAGE_USAGE_WRITE_BITS))
      return false;

   /* All images that support comp-to-single can be fast cleared on graphics/compute queues as long
    * as DCC is compressed because this doesn't require to set fast-clear registers or to perform
    * fast-clear eliminate.
    * TODO: Figure out if it's possible with MSAA on GFX10-10.3.
    */
   if (image->support_comp_to_single && (pdev->info.gfx_level >= GFX11 || image->vk.samples == 1))
      return true;

   if (layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && layout != VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL)
      return false;

   /* Exclusive images with CMASK or DCC can always be fast-cleared on the gfx queue. Concurrent
    * images can only be fast-cleared if comp-to-single is supported because we don't yet support
    * FCE on the compute queue.
    */
   return queue_mask == (1u << RADV_QUEUE_GENERAL) || image->support_comp_to_single;
}

bool
radv_layout_dcc_compressed(const struct radv_device *device, const struct radv_image *image, unsigned level,
                           VkImageLayout layout, unsigned queue_mask)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (!radv_dcc_enabled(image, level))
      return false;

   if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT && queue_mask & (1u << RADV_QUEUE_FOREIGN))
      return true;

   /* If the image is read-only, we can always just keep it compressed */
   if (!(image->vk.usage & RADV_IMAGE_USAGE_WRITE_BITS))
      return true;

   /* Don't compress compute transfer dst when image stores are not supported. */
   if ((layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL || layout == VK_IMAGE_LAYOUT_GENERAL) &&
       (queue_mask & (BITFIELD_BIT(RADV_QUEUE_COMPUTE) | BITFIELD_BIT(RADV_QUEUE_TRANSFER))) &&
       !radv_image_compress_dcc_on_image_stores(device, image))
      return false;

   /* Don't compress exclusive images used on transfer queues when SDMA doesn't support DCC. */
   if (queue_mask == BITFIELD_BIT(RADV_QUEUE_TRANSFER) && !pdev->info.sdma_supports_compression)
      return false;

   if (layout == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT) {
      /* Do not compress DCC with feedback loops because we can't read&write it without introducing
       * corruption.
       */
      return false;
   }

   return true;
}

enum radv_fmask_compression
radv_layout_fmask_compression(const struct radv_device *device, const struct radv_image *image, VkImageLayout layout,
                              unsigned queue_mask)
{
   if (!radv_image_has_fmask(image))
      return RADV_FMASK_COMPRESSION_NONE;

   if (layout == VK_IMAGE_LAYOUT_GENERAL)
      return RADV_FMASK_COMPRESSION_NONE;

   /* Don't compress compute transfer dst because image stores ignore FMASK and it needs to be
    * expanded before.
    */
   if (layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && (queue_mask & (1u << RADV_QUEUE_COMPUTE)))
      return RADV_FMASK_COMPRESSION_NONE;

   /* Compress images if TC-compat CMASK is enabled. */
   if (radv_image_is_tc_compat_cmask(image))
      return RADV_FMASK_COMPRESSION_FULL;

   switch (layout) {
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
      /* FMASK is in a decompressed state (after FMASK_DECOMPRESS). */
      return RADV_FMASK_COMPRESSION_PARTIAL;
   case VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT:
      /* FMASK is in an expanded state (identity mapping). */
      return RADV_FMASK_COMPRESSION_NONE;
   default:
      /* Don't compress images that are concurrent. */
      return queue_mask == (1u << RADV_QUEUE_GENERAL) ? RADV_FMASK_COMPRESSION_FULL : RADV_FMASK_COMPRESSION_NONE;
   }
}

unsigned
radv_image_queue_family_mask(const struct radv_image *image, enum radv_queue_family qf)
{
   if (image->exclusive)
      return 1u << qf;

   /* Concurrent images can be used on different queues. */
   return image->queue_family_mask;
}

bool
radv_image_is_renderable(const struct radv_physical_device *pdev, const struct radv_image *image)
{
   if (vk_format_is_96bit(image->vk.format))
      return false;

   if (image->planes[0].surface.flags & RADEON_SURF_NO_RENDER_TARGET)
      return false;

   /* TODO: investigate Fiji.
    * GFX copy/clear on sparse images sometimes causes page faults on Fiji.
    * Note that this issue is not documented or acknowledged by AMD.
    * Prefer the compute shader code path until this is better investigated.
    */
   if (pdev->info.family == CHIP_FIJI && (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT))
      return false;

   return true;
}

static void radv_xclipse_bc6h_alt_create(struct radv_device *device, struct radv_image *image,
                                         const VkImageCreateInfo *info);
static void radv_xclipse_fmt96_create(struct radv_device *device, struct radv_image *image,
                                      const VkImageCreateInfo *info);

VKAPI_ATTR VkResult VKAPI_CALL
radv_CreateImage(VkDevice _device, const VkImageCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
                 VkImage *pImage)
{
#if DETECT_OS_ANDROID
   const VkNativeBufferANDROID *gralloc_info = vk_find_struct_const(pCreateInfo->pNext, NATIVE_BUFFER_ANDROID);

   if (gralloc_info)
      return radv_image_from_gralloc(_device, pCreateInfo, gralloc_info, pAllocator, pImage);
#endif

   VK_FROM_HANDLE(radv_device, device, _device);
   const struct radv_physical_device *pdev = radv_device_physical(device);

   if (wsi_common_is_swapchain_image(pCreateInfo))
      return wsi_common_create_swapchain_image(pdev->vk.wsi_device, pCreateInfo, pImage);

   const struct wsi_image_create_info *wsi_info = vk_find_struct_const(pCreateInfo->pNext, WSI_IMAGE_CREATE_INFO_MESA);
   bool scanout = wsi_info && wsi_info->scanout;
   bool prime_blit_src = wsi_info && wsi_info->blit_src;

   VkResult result = radv_image_create(_device,
                                       &(struct radv_image_create_info){
                                          .vk_info = pCreateInfo,
                                          .scanout = scanout,
                                          .prime_blit_src = prime_blit_src,
                                       },
                                       pAllocator, pImage, false);
   if (result == VK_SUCCESS) {
      radv_xclipse_bc6h_alt_create(device, radv_image_from_handle(*pImage), pCreateInfo);
      radv_xclipse_fmt96_create(device, radv_image_from_handle(*pImage), pCreateInfo);
   }
#ifdef __ANDROID__
   if (result == VK_SUCCESS && ac_xclipse_log_level() >= 1 &&
       radv_bc_emulation_format(pCreateInfo->format) != VK_FORMAT_UNDEFINED) {
      const struct radv_image *img = radv_image_from_handle(*pImage);
      const VkImageFormatListCreateInfo *list = vk_find_struct_const(pCreateInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
      char fl[96] = "";
      uint64_t key = 0x1000000000000000ull ^ ((uint64_t)pCreateInfo->format << 40) ^
                     ((uint64_t)pCreateInfo->imageType << 36) ^ ((uint64_t)pCreateInfo->flags << 16) ^
                     (uint64_t)pCreateInfo->usage ^ ((uint64_t)(pCreateInfo->mipLevels > 1) << 35);
      for (uint32_t i = 0; list && i < list->viewFormatCount && strlen(fl) < sizeof(fl) - 8; i++) {
         snprintf(fl + strlen(fl), sizeof(fl) - strlen(fl), "%s%u", i ? "," : "", list->pViewFormats[i]);
         key = key * 31 + list->pViewFormats[i];
      }
      radv_xclipse_bc_census(key, "[BCC] create fmt %u type %u %ux%ux%u mips %u layers %u flags 0x%x usage 0x%x "
                             "list %s[%s] alt %u alias %u size %llu",
                             pCreateInfo->format, pCreateInfo->imageType, pCreateInfo->extent.width,
                             pCreateInfo->extent.height, pCreateInfo->extent.depth, pCreateInfo->mipLevels,
                             pCreateInfo->arrayLayers, pCreateInfo->flags, pCreateInfo->usage, list ? "" : "none",
                             fl, img->xclipse_bc6h_alt ? img->xclipse_bc6h_alt_format : 0, img->xclipse_bc_alias,
                             (unsigned long long)img->size);
   }
#endif
   return result;
}

/* Dedupe by key in a small open-addressed table; a full table just stops logging new keys. */
void
radv_xclipse_bc_census(uint64_t key, const char *fmt, ...)
{
#ifdef __ANDROID__
   if (ac_xclipse_log_level() < 1)
      return;
   static uint64_t seen[512];
   static simple_mtx_t mtx = SIMPLE_MTX_INITIALIZER;
   if (!key)
      key = 1;
   simple_mtx_lock(&mtx);
   bool fresh = false;
   for (unsigned i = 0, h = (unsigned)(key ^ (key >> 29)) & 511; i < 512; i++, h = (h + 1) & 511) {
      if (seen[h] == key)
         break;
      if (!seen[h]) {
         seen[h] = key;
         fresh = true;
         break;
      }
   }
   simple_mtx_unlock(&mtx);
   if (!fresh)
      return;
   char line[384];
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(line, sizeof(line), fmt, ap);
   va_end(ap);
   __android_log_print(ANDROID_LOG_INFO, "RADV_BCC", "%s", line);
#else
   (void)key;
   (void)fmt;
#endif
}

/* See radv_image::xclipse_bc6h_alt. Best effort: without the hidden image, views in the other BC6H
 * format sample the image's own decode, as before. */
static void
radv_xclipse_bc6h_alt_create(struct radv_device *device, struct radv_image *image, const VkImageCreateInfo *info)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   VkFormat other;
   if (info->format == VK_FORMAT_BC6H_UFLOAT_BLOCK)
      other = VK_FORMAT_BC6H_SFLOAT_BLOCK;
   else if (info->format == VK_FORMAT_BC6H_SFLOAT_BLOCK)
      other = VK_FORMAT_BC6H_UFLOAT_BLOCK;
   else
      return;
   if (!radv_is_format_emulated(pdev, info->format) || !(info->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) ||
       info->imageType != VK_IMAGE_TYPE_2D || (info->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT))
      return;
   const VkImageFormatListCreateInfo *list = vk_find_struct_const(info->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   if (list && list->viewFormatCount) {
      bool listed = false;
      for (uint32_t i = 0; i < list->viewFormatCount; i++)
         listed |= list->pViewFormats[i] == other;
      if (!listed)
         return;
   }

   const VkImageCreateInfo alt_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .flags = info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = radv_bc_emulation_format(other),
      .extent = info->extent,
      .mipLevels = info->mipLevels,
      .arrayLayers = info->arrayLayers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   const VkDevice _device = radv_device_to_handle(device);
   VkImage alt_h;
   if (radv_image_create(_device, &(struct radv_image_create_info){.vk_info = &alt_info, .no_metadata_planes = true},
                         NULL, &alt_h, true) != VK_SUCCESS)
      return;
   struct radv_image *alt = radv_image_from_handle(alt_h);

   uint32_t type = UINT32_MAX;
   for (uint32_t i = 0; i < pdev->memory_properties.memoryTypeCount && type == UINT32_MAX; i++)
      if (pdev->memory_properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
         type = i;
   VkDeviceMemory mem = VK_NULL_HANDLE;
   if (type == UINT32_MAX ||
       radv_alloc_memory(device,
                         &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                                 .allocationSize = align64(alt->size, alt->alignment),
                                                 .memoryTypeIndex = type},
                         NULL, &mem, true) != VK_SUCCESS) {
      radv_destroy_image(device, NULL, alt);
      return;
   }
   if (radv_BindImageMemory2(_device, 1,
                             &(VkBindImageMemoryInfo){.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                                                      .image = alt_h,
                                                      .memory = mem}) != VK_SUCCESS) {
      radv_free_memory(device, NULL, radv_device_memory_from_handle(mem));
      radv_destroy_image(device, NULL, alt);
      return;
   }
   image->xclipse_bc6h_alt = alt;
   image->xclipse_bc6h_alt_mem = mem;
   image->xclipse_bc6h_alt_format = other;
}

/* See radv_image::xclipse_fmt96. Without the hidden image, sampling reads zero as before. */
static void
radv_xclipse_fmt96_create(struct radv_device *device, struct radv_image *image, const VkImageCreateInfo *info)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const VkFormat format = radv_xclipse_fmt96_format(info->format);
   if (!pdev->info.gfx11_shader_core || format == VK_FORMAT_UNDEFINED || info->tiling != VK_IMAGE_TILING_LINEAR ||
       !(image->vk.usage & (VK_IMAGE_USAGE_2_SAMPLED_BIT_KHR | VK_IMAGE_USAGE_2_INPUT_ATTACHMENT_BIT_KHR)) ||
       info->imageType == VK_IMAGE_TYPE_3D || info->mipLevels != 1 || info->arrayLayers != 1)
      return;

   const VkImageCreateInfo shadow_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = info->imageType,
      .format = format,
      .extent = info->extent,
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_HOST_TRANSFER_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   const VkDevice _device = radv_device_to_handle(device);
   VkImage shadow_h;
   if (radv_image_create(_device, &(struct radv_image_create_info){.vk_info = &shadow_info, .no_metadata_planes = true},
                         NULL, &shadow_h, true) != VK_SUCCESS)
      return;
   struct radv_image *shadow = radv_image_from_handle(shadow_h);

   /* Host visible, so host image copies can refresh it on the CPU. */
   const VkMemoryPropertyFlags want[] = {
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
   };
   uint32_t type = UINT32_MAX;
   for (uint32_t w = 0; w < ARRAY_SIZE(want) && type == UINT32_MAX; w++)
      for (uint32_t i = 0; i < pdev->memory_properties.memoryTypeCount && type == UINT32_MAX; i++)
         if ((pdev->memory_properties.memoryTypes[i].propertyFlags & want[w]) == want[w])
            type = i;
   VkDeviceMemory mem = VK_NULL_HANDLE;
   if (type == UINT32_MAX ||
       radv_alloc_memory(device,
                         &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                                 .allocationSize = align64(shadow->size, shadow->alignment),
                                                 .memoryTypeIndex = type},
                         NULL, &mem, true) != VK_SUCCESS) {
      radv_destroy_image(device, NULL, shadow);
      return;
   }
   if (radv_BindImageMemory2(_device, 1,
                             &(VkBindImageMemoryInfo){.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                                                      .image = shadow_h,
                                                      .memory = mem}) != VK_SUCCESS) {
      radv_free_memory(device, NULL, radv_device_memory_from_handle(mem));
      radv_destroy_image(device, NULL, shadow);
      return;
   }
   image->xclipse_fmt96 = shadow;
   image->xclipse_fmt96_mem = mem;
}

void
radv_xclipse_fmt96_host_refresh(struct radv_image *image)
{
   struct radv_image *shadow = image->xclipse_fmt96;
   const uint8_t *src = image->bindings[0].host_ptr;
   uint8_t *dst = shadow ? shadow->bindings[0].host_ptr : NULL;
   if (!src || !dst)
      return;
   src += image->planes[0].surface.u.gfx9.surf_offset;
   dst += shadow->planes[0].surface.u.gfx9.surf_offset;
   const uint32_t src_pitch = radv_xclipse_linear_row_pitch(image);
   const uint32_t dst_pitch = radv_xclipse_linear_row_pitch(shadow);
   const uint32_t alpha = radv_xclipse_fmt96_alpha(image->vk.format);
   for (uint32_t y = 0; y < image->vk.extent.height; y++) {
      const uint32_t *s = (const uint32_t *)(src + (uint64_t)y * src_pitch);
      uint32_t *d = (uint32_t *)(dst + (uint64_t)y * dst_pitch);
      for (uint32_t x = 0; x < image->vk.extent.width; x++) {
         d[4 * x + 0] = s[3 * x + 0];
         d[4 * x + 1] = s[3 * x + 1];
         d[4 * x + 2] = s[3 * x + 2];
         d[4 * x + 3] = alpha;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
radv_DestroyImage(VkDevice _device, VkImage _image, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_image, image, _image);

   if (!image)
      return;

   radv_destroy_image(device, pAllocator, image);
}

static void
radv_bind_image_memory(struct radv_device *device, struct radv_image *image, uint32_t bind_idx,
                       struct radeon_winsys_bo *bo, uint64_t addr, uint64_t offset, uint64_t range)
{
   struct radv_physical_device *pdev = radv_device_physical(device);
   struct radv_instance *instance = radv_physical_device_instance(pdev);

   assert(bind_idx < 3);

   image->bindings[bind_idx].bo = bo;
   image->bindings[bind_idx].addr = addr + offset;
   image->bindings[bind_idx].range = range;

   /* On GTT-only devices all BOs are in system RAM: always set host_ptr for CPU-side paths.
    */
   if (image->vk.usage & VK_IMAGE_USAGE_2_HOST_TRANSFER_BIT_KHR || pdev->info.vram_size_kb == 0) {
      void *map = radv_buffer_map(device->ws, bo);
      if (map)
         image->bindings[bind_idx].host_ptr = (uint8_t *)map + offset;
   }

   radv_rmv_log_image_bind(device, bind_idx, radv_image_to_handle(image));

   vk_address_binding_report(&instance->vk, &image->vk.base, image->bindings[bind_idx].addr,
                             image->bindings[bind_idx].range, VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT);
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_BindImageMemory2(VkDevice _device, uint32_t bindInfoCount, const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(radv_device, device, _device);

   for (uint32_t i = 0; i < bindInfoCount; ++i) {
      VK_FROM_HANDLE(radv_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(radv_image, image, pBindInfos[i].image);
      uint64_t offset = pBindInfos[i].memoryOffset;
      VkBindMemoryStatus *status = (void *)vk_find_struct_const(&pBindInfos[i], BIND_MEMORY_STATUS);

      if (status)
         *status->pResult = VK_SUCCESS;

      /* Ignore this struct on Android, we cannot access swapchain structures there. */
#ifdef RADV_USE_WSI_PLATFORM
      if (!mem) {
         const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
            vk_find_struct_const(pBindInfos[i].pNext, BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);
         assert(swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE);
         mem = radv_device_memory_from_handle(
            wsi_common_get_memory(swapchain_info->swapchain, swapchain_info->imageIndex));
         offset = 0;
      }
#endif

#if DETECT_OS_ANDROID
      if (!mem) {
         VkDeviceMemory memory_h = VK_NULL_HANDLE;
         VkResult result = radv_android_get_wsi_memory(_device, &pBindInfos[i], &memory_h);

         if (result != VK_SUCCESS) {
            if (status)
               *status->pResult = result;
            return result;
         }

         mem = radv_device_memory_from_handle(memory_h);
         offset = 0;
      }
#endif
      assert(mem);

      const VkBindImagePlaneMemoryInfo *plane_info = NULL;
      uint32_t bind_idx = 0;

      /* An AHardwareBuffer with planes in separate dma-bufs: radv_import_ahb_memory() made the
       * image disjoint and imported the other planes' BOs, and the app binds the memory once. */
      if (image->disjoint && (mem->ahb_plane_bo[0] || mem->ahb_plane_bo[1]) &&
          !vk_find_struct_const(pBindInfos[i].pNext, BIND_IMAGE_PLANE_MEMORY_INFO)) {
         for (uint32_t p = 0; p < image->plane_count; p++) {
            struct radeon_winsys_bo *bo = p && mem->ahb_plane_bo[p - 1] ? mem->ahb_plane_bo[p - 1] : mem->bo;
            radv_bind_image_memory(device, image, p, bo, radv_buffer_get_va(bo), 0,
                                   image->planes[p].surface.total_size);
         }
         continue;
      }

      if (image->disjoint) {
         plane_info = vk_find_struct_const(pBindInfos[i].pNext, BIND_IMAGE_PLANE_MEMORY_INFO);
         bind_idx = radv_plane_from_aspect(plane_info->planeAspect);
      }

      VkImagePlaneMemoryRequirementsInfo plane = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO,
         .planeAspect = plane_info ? plane_info->planeAspect : 0,
      };
      VkImageMemoryRequirementsInfo2 info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
         .pNext = image->disjoint ? &plane : NULL,
         .image = pBindInfos[i].image,
      };
      VkMemoryRequirements2 reqs = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      };

      radv_GetImageMemoryRequirements2(_device, &info, &reqs);

      if (mem->alloc_size) {
         if (offset + reqs.memoryRequirements.size > mem->alloc_size) {
            if (status)
               *status->pResult = VK_ERROR_UNKNOWN;
            return vk_errorf(device, VK_ERROR_UNKNOWN, "Device memory object too small for the image.\n");
         }
      }

      const uint64_t addr = radv_buffer_get_va(mem->bo);

      radv_bind_image_memory(device, image, bind_idx, mem->bo, addr, offset, reqs.memoryRequirements.size);

      /* Force buffer_set_metadata for image BOs on GFX10.3 (normally GFX12 only, for DCC): the
       * texture unit needs the tiling/swizzle info for image_store/image_load addressing.
       */
      {
         const struct radv_physical_device *pdev = radv_device_physical(device);
         /* Never stamp tiling/DCC metadata on a LINEAR image BO: the Samsung DPU reads tiling_flags
          * from gralloc, fetches a scanout buffer as tiled, and the phone resets (Winlator first
          * present). Linear images need no metadata for the texture unit. */
         bool skip_linear_meta = image->planes[0].surface.is_linear;
         if (skip_linear_meta) {
            RADV_LOGI("[BIND_IMG_META] SKIP linear scanout image (no DPU-hostile tiling meta): "
                      "va=0x%llx wxh=%ux%u fmt=%u usage=0x%x",
                      (unsigned long long)image->bindings[0].addr, image->vk.extent.width,
                      image->vk.extent.height, (uint32_t)image->vk.format, (uint32_t)image->vk.usage);
         }
         if (pdev->info.gfx_level >= GFX9 && pdev->info.gfx_level < GFX12 && bind_idx == 0 &&
             !skip_linear_meta) {
            radv_image_bo_set_metadata(device, image, mem->bo);
            RADV_LOGI("[BIND_IMG_META] Force-set image metadata for GFX10.3: swizzle=%u size=%llu "
                      "va=0x%llx wxh=%ux%u fmt=%u usage=0x%x mips=%u",
                      image->planes[0].surface.u.gfx9.swizzle_mode,
                      (unsigned long long)image->planes[0].surface.surf_size,
                      (unsigned long long)image->bindings[0].addr, image->vk.extent.width, image->vk.extent.height,
                      (uint32_t)image->vk.format, (uint32_t)image->vk.usage, image->vk.mip_levels);
         }
      }
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
radv_GetImageSubresourceLayout2(VkDevice _device, VkImage _image, const VkImageSubresource2 *pSubresource,
                                VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(radv_image, image, _image);
   VK_FROM_HANDLE(radv_device, device, _device);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   int level = pSubresource->imageSubresource.mipLevel;
   int layer = pSubresource->imageSubresource.arrayLayer;

   const unsigned plane_count = vk_format_get_plane_count(image->vk.format);
   unsigned plane_id = 0;
   if (plane_count > 1)
      plane_id = radv_plane_from_aspect(pSubresource->imageSubresource.aspectMask);

   struct radv_image_plane *plane = &image->planes[plane_id];
   const struct radeon_surf *surface = &plane->surface;

   if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT && plane_count == 1) {
      unsigned mem_plane_id = radv_plane_from_aspect(pSubresource->imageSubresource.aspectMask);

      assert(level == 0);
      assert(layer == 0);

      pLayout->subresourceLayout.offset = ac_surface_get_plane_offset(pdev->info.gfx_level, surface, mem_plane_id, 0);
      pLayout->subresourceLayout.rowPitch =
         ac_surface_get_plane_stride(pdev->info.gfx_level, surface, mem_plane_id, level);
      pLayout->subresourceLayout.arrayPitch = 0;
      pLayout->subresourceLayout.depthPitch = 0;
      pLayout->subresourceLayout.size = ac_surface_get_plane_size(surface, mem_plane_id);
   } else if (pdev->info.gfx_level >= GFX9) {
      uint64_t level_offset = surface->is_linear ? surface->u.gfx9.offset[level] : 0;

      pLayout->subresourceLayout.offset =
         ac_surface_get_plane_offset(pdev->info.gfx_level, &plane->surface, 0, layer) + level_offset;
      if (vk_format_is_96bit(image->vk.format)) {
         /* Adjust the number of bytes between each row because
          * the pitch is actually the number of components per
          * row.
          */
         pLayout->subresourceLayout.rowPitch = surface->u.gfx9.surf_pitch * surface->bpe / 3;
      } else {
         uint32_t pitch = surface->is_linear ? surface->u.gfx9.pitch[level] : surface->u.gfx9.surf_pitch;

         assert(util_is_power_of_two_nonzero(surface->bpe));
         pLayout->subresourceLayout.rowPitch = pitch * surface->bpe;
      }

      pLayout->subresourceLayout.arrayPitch = surface->u.gfx9.surf_slice_size;
      pLayout->subresourceLayout.depthPitch = surface->u.gfx9.surf_slice_size;
      pLayout->subresourceLayout.size = surface->u.gfx9.surf_slice_size;
      if (image->vk.image_type == VK_IMAGE_TYPE_3D)
         pLayout->subresourceLayout.size *= u_minify(image->vk.extent.depth, level);
   } else {
      pLayout->subresourceLayout.offset = (uint64_t)surface->u.legacy.level[level].offset_256B * 256 +
                                          (uint64_t)surface->u.legacy.level[level].slice_size_dw * 4 * layer;
      pLayout->subresourceLayout.rowPitch = surface->u.legacy.level[level].nblk_x * surface->bpe;
      pLayout->subresourceLayout.arrayPitch = (uint64_t)surface->u.legacy.level[level].slice_size_dw * 4;
      pLayout->subresourceLayout.depthPitch = (uint64_t)surface->u.legacy.level[level].slice_size_dw * 4;
      pLayout->subresourceLayout.size = (uint64_t)surface->u.legacy.level[level].slice_size_dw * 4;
      if (image->vk.image_type == VK_IMAGE_TYPE_3D)
         pLayout->subresourceLayout.size *= u_minify(image->vk.extent.depth, level);
   }

   VkImageCompressionPropertiesEXT *image_compression_props =
      vk_find_struct(pLayout->pNext, IMAGE_COMPRESSION_PROPERTIES_EXT);
   if (image_compression_props) {
      image_compression_props->imageCompressionFixedRateFlags = VK_IMAGE_COMPRESSION_FIXED_RATE_NONE_EXT;

      if (image->vk.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
         image_compression_props->imageCompressionFlags =
            radv_image_has_htile(image) ? VK_IMAGE_COMPRESSION_DEFAULT_EXT : VK_IMAGE_COMPRESSION_DISABLED_EXT;
      } else {
         image_compression_props->imageCompressionFlags =
            radv_image_has_dcc(image) ? VK_IMAGE_COMPRESSION_DEFAULT_EXT : VK_IMAGE_COMPRESSION_DISABLED_EXT;
      }
   }

   VkSubresourceHostMemcpySizeEXT *host_memcpy_size = vk_find_struct(pLayout->pNext, SUBRESOURCE_HOST_MEMCPY_SIZE_EXT);
   if (host_memcpy_size)
      host_memcpy_size->size = pLayout->subresourceLayout.size;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_GetImageDrmFormatModifierPropertiesEXT(VkDevice _device, VkImage _image,
                                            VkImageDrmFormatModifierPropertiesEXT *pProperties)
{
   VK_FROM_HANDLE(radv_image, image, _image);

   pProperties->drmFormatModifier = image->planes[0].surface.modifier;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_GetImageOpaqueCaptureDescriptorDataEXT(VkDevice device, const VkImageCaptureDescriptorDataInfoEXT *pInfo,
                                            void *pData)
{
   VK_FROM_HANDLE(radv_image, image, pInfo->image);

   if (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)
      memcpy(pData, &image->bindings[0].addr, sizeof(image->bindings[0].addr));
   else
      memset(pData, 0, sizeof(image->bindings[0].addr));
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_GetImageOpaqueCaptureDataEXT(VkDevice device, uint32_t imageCount, const VkImage *pImages,
                                  VkHostAddressRangeEXT *pDatas)
{
   for (uint32_t i = 0; i < imageCount; i++) {
      VK_FROM_HANDLE(radv_image, image, pImages[i]);

      if (image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT)
         memcpy(pDatas[i].address, &image->bindings[0].addr, sizeof(image->bindings[0].addr));
      else
         memset(pDatas[i].address, 0, sizeof(image->bindings[0].addr));
   }

   return VK_SUCCESS;
}
