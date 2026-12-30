/*
 * Copyright © 2017, Google Inc.
 * Copyright © 2026 Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include "util/u_gralloc/u_gralloc_xclipse_dump.h"
#include "ac_xclipse_log.h"
#include "radv_android.h"
#include "ac_drm_fourcc.h"
#include "radv_buffer.h"
#include "radv_device.h"
#include "radv_device_memory.h"
#include "radv_entrypoints.h"
#include "radv_image.h"
#include "radv_physical_device.h"
#include "radv_xclipse_fg.h"

#if DETECT_OS_ANDROID
#include <vulkan/vk_android_native_buffer.h>

#include <errno.h>
#include <unistd.h>
#endif /* DETECT_OS_ANDROID */

#include "drm-uapi/drm_fourcc.h"
#include "util/os_file.h"

#include "vk_android.h"
#include "vk_format.h"
#include "vk_common_entrypoints.h"
#include "vk_log.h"
#include "vk_util.h"
#include "vk_xclipse_perf.h"
#include "util/u_xclipse_prof.h"

#define RADV_ANDROID_MAX_PLANES 4

#if DETECT_OS_ANDROID

/* Safety net when vk_android_get_anb_layout() fails (e.g. an unknown gralloc handle revision):
 * without a layout RADV would invent align(width,64) and write rows at the wrong pitch. Scan the
 * private handle for the (width, height) pair and a stride validated against the dma_buf size.
 * Returns bytes, or 0 if nothing checks out.
 */
static uint64_t
radv_anb_derive_stride_bytes(const native_handle_t *hnd, const VkImageCreateInfo *base_info,
                             int dma_buf, uint32_t bpe)
{
   const int *ints = &hnd->data[hnd->numFds];
   const uint32_t w = base_info->extent.width, h = base_info->extent.height;
   const off_t bo_size = lseek(dma_buf, 0, SEEK_END);

   if (bo_size <= 0 || !bpe)
      return 0;

   for (int i = 0; i + 1 < hnd->numInts; i++) {
      if ((uint32_t)ints[i] != w || (uint32_t)ints[i + 1] != h)
         continue;

      /* (stride, vstride) is a few slots past the (w, h) anchor, not at a fixed offset. Accept a
       * pair only if stride*vstride*bpe also appears in the handle as the total size. */
      for (int j = i + 2; j < i + 10 && j + 1 < hnd->numInts; j++) {
         const int64_t stride = ints[j], vstride = ints[j + 1];
         if (stride < (int64_t)w || vstride < (int64_t)h)
            continue;

         const int64_t total = stride * vstride * (int64_t)bpe;
         if (total > (int64_t)bo_size)
            continue;

         bool corroborated = false;
         for (int k = 0; k < hnd->numInts && !corroborated; k++)
            corroborated = (int64_t)ints[k] == total;
         if (!corroborated)
            continue;

         /* Logged once (debug.radv_xclipse_log >= 1): this changes the layout. */
         static bool announced = false;
         if (!announced) {
            announced = true;
            if (ac_xclipse_log_level() >= 1)
               mesa_logi("[ANB-STRIDE] recovered from private handle: anchor(w,h) at int %d, stride=%" PRId64
                      " vstride=%" PRId64 " at int %d, corroborated by total=%" PRId64
                      " in the handle (BO is %lld B) -> rowPitch=%" PRId64 " B",
                      i, stride, vstride, j, total, (long long)bo_size, stride * bpe);
         }
         return (uint64_t)stride * bpe;
      }
   }

   mesa_loge("[ANB-STRIDE] could not recover a stride from the private handle (numInts=%d, %ux%u) -- "
             "NOT overriding; the surface will use RADV's own alignment and may be sheared",
             hnd->numInts, w, h);
   return 0;
}

/* vk_android_get_anb_layout() failed: synthesize a LINEAR layout with the stride recovered from
 * the private handle. Returns `failed` unchanged when no stride checks out. */
static VkResult
radv_anb_synth_linear_layout(const native_handle_t *hnd, const VkImageCreateInfo *info, VkResult failed,
                             VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_info, VkSubresourceLayout *layouts)
{
   const uint32_t bpe = vk_format_get_blocksize(info->format);
   const uint64_t row_pitch = radv_anb_derive_stride_bytes(hnd, info, hnd->data[0], bpe);
   if (!row_pitch)
      return failed;

   layouts[0] = (VkSubresourceLayout){.offset = 0, .size = 0, .rowPitch = row_pitch};
   *mod_info = (VkImageDrmFormatModifierExplicitCreateInfoEXT){
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
      .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
      .drmFormatModifierPlaneCount = 1,
      .pPlaneLayouts = layouts,
   };
   if (ac_xclipse_log_level() >= 1)
      mesa_logi("[ANB] gralloc layout query failed (%d) -- SYNTHESIZED a linear layout with "
                "rowPitch=%" PRIu64 " B from the private handle", failed, row_pitch);
   return VK_SUCCESS;
}


static VkResult
radv_gralloc_import_memory(VkDevice device_h, const VkNativeBufferANDROID *gralloc_info,
                           const VkAllocationCallbacks *alloc, VkDeviceMemory *out_memory_h)
{
   VK_FROM_HANDLE(radv_device, device, device_h);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   VkDeviceMemory memory_h = VK_NULL_HANDLE;
   VkResult result;

   /* 1) handle->numFds is about the number of plane(s) and metadata(optional) fd in a
    * gralloc buf handle. amdgpu backend of gralloc should make sure all plane bufs
    * in same dma_buf fd but different offset. Meanwhile, metadata fd is not necessary
    * till radv needs to support U_GRALLOC_TYPE_GRALLOC4 or higher version GRALLOC.
    *
    * 2) Do not close the gralloc handle's dma_buf. The lifetime of the dma_buf
    * must exceed that of the gralloc handle, and we do not own the gralloc
    * handle.
    */
   int dma_buf = gralloc_info->handle->data[0];
   assert(dma_buf >= 0);

   u_gralloc_xclipse_dump("radv", gralloc_info->handle);

   int dup_fd = os_dupfd_cloexec(dma_buf);
   if (dup_fd < 0)
      return (errno == EMFILE) ? VK_ERROR_TOO_MANY_OBJECTS : VK_ERROR_OUT_OF_HOST_MEMORY;

   const VkImportMemoryFdInfoKHR import_info = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
      .fd = dup_fd,
   };

   /* Find the first VRAM memory type, or GART for PRIME images. */
   int memory_type_index = -1;
   for (int i = 0; i < pdev->memory_properties.memoryTypeCount; ++i) {
      bool is_local = !!(pdev->memory_properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      bool is_32bit = !!(pdev->memory_types_32bit & (1u << i));
      if (is_local && !is_32bit) {
         memory_type_index = i;
         break;
      }
   }

   /* fallback */
   if (memory_type_index == -1)
      memory_type_index = 0;

   result = radv_AllocateMemory(device_h,
                                &(VkMemoryAllocateInfo){
                                   .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                   .pNext = &import_info,
                                   /* Max buffer size, unused for imports */
                                   .allocationSize = 0x7FFFFFFF,
                                   .memoryTypeIndex = memory_type_index,
                                },
                                alloc, &memory_h);
   if (result != VK_SUCCESS) {
      close(dup_fd);
      return result;
   }

   *out_memory_h = memory_h;

   return VK_SUCCESS;
}

VkResult
radv_image_from_gralloc(VkDevice device_h, const VkImageCreateInfo *base_info,
                        const VkNativeBufferANDROID *gralloc_info, const VkAllocationCallbacks *alloc,
                        VkImage *out_image_h)
{
   VK_FROM_HANDLE(radv_device, device, device_h);
   const struct radv_physical_device *pdev = radv_device_physical(device);
   VkImage image_h = VK_NULL_HANDLE;
   VkDeviceMemory memory_h = VK_NULL_HANDLE;
   struct radv_image *image = NULL;
   VkResult result;

   result = radv_gralloc_import_memory(device_h, gralloc_info, alloc, &memory_h);
   if (result != VK_SUCCESS)
      return result;

   struct radeon_bo_metadata md;
   device->ws->buffer_get_metadata(device->ws, radv_device_memory_from_handle(memory_h)->bo, &md);

   VkImageCreateInfo updated_base_info = *base_info;

   VkExternalMemoryImageCreateInfo external_memory_info = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .pNext = updated_base_info.pNext,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };

   updated_base_info.pNext = &external_memory_info;

   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
   VkSubresourceLayout layouts[RADV_ANDROID_MAX_PLANES];
   assert(vk_find_struct_const(base_info->pNext, NATIVE_BUFFER_ANDROID));
   result = vk_android_get_anb_layout(base_info, &mod_info, layouts, RADV_ANDROID_MAX_PLANES);

   if (result != VK_SUCCESS)
      result = radv_anb_synth_linear_layout(gralloc_info->handle, base_info, result, &mod_info, layouts);
   if (result == VK_SUCCESS) {
      mod_info.pNext = updated_base_info.pNext;
      updated_base_info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
      updated_base_info.pNext = &mod_info;
   } else {
      if (ac_xclipse_log_level() >= 1)
         mesa_logi("[ANB] vk_android_get_anb_layout failed = %d (falling back to non-modifier path)", result);
   }

   result = radv_image_create(device_h,
                              &(struct radv_image_create_info){
                                 .vk_info = &updated_base_info,
                                 .no_metadata_planes = true,
                                 .bo_metadata = &md,
                              },
                              alloc, &image_h, false);

   if (result != VK_SUCCESS)
      goto fail_create_image;

   image = radv_image_from_handle(image_h);

   if (!ac_surface_override_offset_stride(&pdev->info, &image->planes[0].surface, image->vk.array_layers,
                                          image->vk.mip_levels, 0, gralloc_info->stride)) {
      result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
      goto fail_override;
   }

   VkBindImageMemoryInfo bind_info = {.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
                                      .image = image_h,
                                      .memory = memory_h,
                                      .memoryOffset = 0};
   result = radv_BindImageMemory2(device_h, 1, &bind_info);

   if (result != VK_SUCCESS)
      goto fail_override;

   image->vk.anb_memory = memory_h;
   /* Don't clobber the out-parameter until success is certain. */
   *out_image_h = image_h;

   return VK_SUCCESS;

fail_override:
   radv_DestroyImage(device_h, image_h, alloc);
fail_create_image:
   radv_FreeMemory(device_h, memory_h, alloc);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_QueueSignalReleaseImageANDROID(VkQueue queue_h, uint32_t waitSemaphoreCount,
                                    const VkSemaphore *pWaitSemaphores, VkImage image_h,
                                    int *pNativeFenceFd)
{
   /* The frame boundary on Android: the platform loader implements VK_KHR_swapchain and drives the
    * ICD through VK_ANDROID_native_buffer, so wsi_QueuePresentKHR is never reached. */
   vk_xclipse_perf_present();
   u_xclipse_prof_frame();

   VkResult result = vk_common_QueueSignalReleaseImageANDROID(queue_h, waitSemaphoreCount, pWaitSemaphores,
                                                              image_h, pNativeFenceFd);

   /* debug.radv_xclipse_antilag: the app does not call vkAntiLagUpdateAMD, so the end of present
    * stands in for its input stage. Sleeping here delays the start of the next frame until the
    * GPU queue has drained to about one frame, as anti-lag does for apps that ask for it. */
   VK_FROM_HANDLE(vk_queue, queue, queue_h);
   struct radv_device *device = container_of(queue->base.device, struct radv_device, vk);
   if (radv_device_physical(device)->xclipse_antilag && !device->vk.enabled_features.antiLag &&
       device->vk.frame_pacer && !radv_xclipse_fg_on_worker()) {
      const VkAntiLagDataAMD data = {
         .sType = VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD,
         .mode = VK_ANTI_LAG_MODE_ON_AMD,
      };
      radv_AntiLagUpdateAMD(radv_device_to_handle(device), &data);
   }

   return result;
}

VkResult
radv_android_get_wsi_memory(VkDevice device_h, const VkBindImageMemoryInfo *bind_info, VkDeviceMemory *out_memory_h)
{
   VK_FROM_HANDLE(radv_device, device, device_h);
   VK_FROM_HANDLE(radv_image, image, bind_info->image);
   VkImageCreateInfo *create_info = image->vk.android_deferred_create_info;
   VkResult result;

   if (!vk_image_is_android_native_buffer_alias(&image->vk) || !create_info)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   if (image->vk.anb_memory != VK_NULL_HANDLE) {
      *out_memory_h = image->vk.anb_memory;
      return VK_SUCCESS;
   }

   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
   VkSubresourceLayout layouts[RADV_ANDROID_MAX_PLANES];
   const VkNativeBufferANDROID *anb = vk_find_struct_const(bind_info->pNext, NATIVE_BUFFER_ANDROID);
   if (!anb)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   /* Inject ANB into the deferred pNext chain so the common Android helper
    * can derive the real modifier and plane layout.
    */
   VkNativeBufferANDROID local_anb = *anb;
   local_anb.pNext = create_info->pNext;
   create_info->pNext = &local_anb;

   result = vk_android_get_anb_layout(create_info, &mod_info, layouts, RADV_ANDROID_MAX_PLANES);
   if (result != VK_SUCCESS)
      result = radv_anb_synth_linear_layout(anb->handle, create_info, result, &mod_info, layouts);
   if (result != VK_SUCCESS)
      goto restore_create_info;

   VkDeviceMemory memory_h = VK_NULL_HANDLE;
   result = radv_gralloc_import_memory(device_h, anb, &device->vk.alloc, &memory_h);
   if (result != VK_SUCCESS)
      goto restore_create_info;

   struct radeon_bo_metadata md;
   device->ws->buffer_get_metadata(device->ws, radv_device_memory_from_handle(memory_h)->bo, &md);

   result = radv_image_init_layout(device,
                                   (struct radv_image_create_info){
                                      .vk_info = create_info,
                                      .no_metadata_planes = true,
                                      .bo_metadata = &md,
                                   },
                                   mod_info.drmFormatModifier, &mod_info, NULL, image);
   if (result != VK_SUCCESS) {
      radv_FreeMemory(device_h, memory_h, &device->vk.alloc);
      goto restore_create_info;
   }

   image->vk.anb_memory = memory_h;
   *out_memory_h = memory_h;

restore_create_info:
   create_info->pNext = local_anb.pNext;
   return result;
}

#endif /* DETECT_OS_ANDROID */

#if RADV_SUPPORT_ANDROID_HARDWARE_BUFFER

static inline VkFormat
vk_format_from_android(unsigned android_format, unsigned android_usage)
{
   switch (android_format) {
   case AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420:
      return VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
   case AHARDWAREBUFFER_FORMAT_IMPLEMENTATION_DEFINED:
      if (android_usage & AHARDWAREBUFFER_USAGE_CAMERA_MASK)
         return VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
      else
         return VK_FORMAT_R8G8B8_UNORM;
   default:
      return vk_ahb_format_to_image_format(android_format);
   }
}

unsigned
radv_ahb_format_for_vk_format(VkFormat vk_format)
{
   switch (vk_format) {
   case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
      return AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420;
   default:
      return vk_image_format_to_ahb_format(vk_format);
   }
}

static VkResult
get_ahb_buffer_format_properties(VkDevice device_h, const struct AHardwareBuffer *buffer,
                                 VkAndroidHardwareBufferFormatPropertiesANDROID *pProperties)
{
   VK_FROM_HANDLE(radv_device, device, device_h);
   struct radv_physical_device *pdev = radv_device_physical(device);

   /* Get a description of buffer contents . */
   AHardwareBuffer_Desc desc;
   AHardwareBuffer_describe(buffer, &desc);

   /* Verify description. */
   const uint64_t gpu_usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT |
                              AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;

   /* "Buffer must be a valid Android hardware buffer object with at least
    * one of the AHARDWAREBUFFER_USAGE_GPU_* usage flags."
    */
   if (!(desc.usage & (gpu_usage)))
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   /* Fill properties fields based on description. */
   VkAndroidHardwareBufferFormatPropertiesANDROID *p = pProperties;

   p->format = vk_format_from_android(desc.format, desc.usage);
   p->externalFormat = (uint64_t)(uintptr_t)p->format;

   VkFormatProperties2 format_properties = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};

   radv_GetPhysicalDeviceFormatProperties2(radv_physical_device_to_handle(pdev), p->format, &format_properties);

   if (desc.usage & AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER)
      p->formatFeatures = format_properties.formatProperties.linearTilingFeatures;
   else
      p->formatFeatures = format_properties.formatProperties.optimalTilingFeatures;

   /* "Images can be created with an external format even if the Android hardware
    *  buffer has a format which has an equivalent Vulkan format to enable
    *  consistent handling of images from sources that might use either category
    *  of format. However, all images created with an external format are subject
    *  to the valid usage requirements associated with external formats, even if
    *  the Android hardware buffer’s format has a Vulkan equivalent."
    *
    * "The formatFeatures member *must* include
    *  VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT and at least one of
    *  VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT or
    *  VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT"
    */
   assert(p->formatFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);

   p->formatFeatures |= VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT;

   /* "Implementations may not always be able to determine the color model,
    *  numerical range, or chroma offsets of the image contents, so the values
    *  in VkAndroidHardwareBufferFormatPropertiesANDROID are only suggestions.
    *  Applications should treat these values as sensible defaults to use in
    *  the absence of more reliable information obtained through some other
    *  means."
    */
   p->samplerYcbcrConversionComponents.r = VK_COMPONENT_SWIZZLE_IDENTITY;
   p->samplerYcbcrConversionComponents.g = VK_COMPONENT_SWIZZLE_IDENTITY;
   p->samplerYcbcrConversionComponents.b = VK_COMPONENT_SWIZZLE_IDENTITY;
   p->samplerYcbcrConversionComponents.a = VK_COMPONENT_SWIZZLE_IDENTITY;

   const bool is_yuv = vk_format_get_ycbcr_info(p->format) != NULL;
   p->suggestedYcbcrModel =
      is_yuv ? VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601 : VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
   p->suggestedYcbcrRange = is_yuv ? VK_SAMPLER_YCBCR_RANGE_ITU_NARROW : VK_SAMPLER_YCBCR_RANGE_ITU_FULL;

   p->suggestedXChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;
   p->suggestedYChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;

   return VK_SUCCESS;
}

static VkResult
get_ahb_buffer_format_properties2(VkDevice device_h, const struct AHardwareBuffer *buffer,
                                  VkAndroidHardwareBufferFormatProperties2ANDROID *pProperties)
{
   VK_FROM_HANDLE(radv_device, device, device_h);
   struct radv_physical_device *pdev = radv_device_physical(device);

   /* Get a description of buffer contents . */
   AHardwareBuffer_Desc desc;
   AHardwareBuffer_describe(buffer, &desc);

   /* Verify description. */
   const uint64_t gpu_usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT |
                              AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;

   /* "Buffer must be a valid Android hardware buffer object with at least
    * one of the AHARDWAREBUFFER_USAGE_GPU_* usage flags."
    */
   if (!(desc.usage & (gpu_usage)))
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   /* Fill properties fields based on description. */
   VkAndroidHardwareBufferFormatProperties2ANDROID *p = pProperties;

   p->format = vk_format_from_android(desc.format, desc.usage);
   p->externalFormat = (uint64_t)(uintptr_t)p->format;

   VkFormatProperties2 format_properties = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};

   radv_GetPhysicalDeviceFormatProperties2(radv_physical_device_to_handle(pdev), p->format, &format_properties);

   if (desc.usage & AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER)
      p->formatFeatures = format_properties.formatProperties.linearTilingFeatures;
   else
      p->formatFeatures = format_properties.formatProperties.optimalTilingFeatures;

   /* "Images can be created with an external format even if the Android hardware
    *  buffer has a format which has an equivalent Vulkan format to enable
    *  consistent handling of images from sources that might use either category
    *  of format. However, all images created with an external format are subject
    *  to the valid usage requirements associated with external formats, even if
    *  the Android hardware buffer’s format has a Vulkan equivalent."
    *
    * "The formatFeatures member *must* include
    *  VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT and at least one of
    *  VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT or
    *  VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT"
    */
   assert(p->formatFeatures & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT);

   p->formatFeatures |= VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT;

   /* "Implementations may not always be able to determine the color model,
    *  numerical range, or chroma offsets of the image contents, so the values
    *  in VkAndroidHardwareBufferFormatPropertiesANDROID are only suggestions.
    *  Applications should treat these values as sensible defaults to use in
    *  the absence of more reliable information obtained through some other
    *  means."
    */
   p->samplerYcbcrConversionComponents.r = VK_COMPONENT_SWIZZLE_IDENTITY;
   p->samplerYcbcrConversionComponents.g = VK_COMPONENT_SWIZZLE_IDENTITY;
   p->samplerYcbcrConversionComponents.b = VK_COMPONENT_SWIZZLE_IDENTITY;
   p->samplerYcbcrConversionComponents.a = VK_COMPONENT_SWIZZLE_IDENTITY;

   const bool is_yuv = vk_format_get_ycbcr_info(p->format) != NULL;
   p->suggestedYcbcrModel =
      is_yuv ? VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601 : VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
   p->suggestedYcbcrRange = is_yuv ? VK_SAMPLER_YCBCR_RANGE_ITU_NARROW : VK_SAMPLER_YCBCR_RANGE_ITU_FULL;

   p->suggestedXChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;
   p->suggestedYChromaOffset = VK_CHROMA_LOCATION_MIDPOINT;

   return VK_SUCCESS;
}

VkResult
radv_GetAndroidHardwareBufferPropertiesANDROID(VkDevice device_h, const struct AHardwareBuffer *buffer,
                                               VkAndroidHardwareBufferPropertiesANDROID *pProperties)
{
   VK_FROM_HANDLE(radv_device, dev, device_h);
   struct radv_physical_device *pdev = radv_device_physical(dev);

   VkAndroidHardwareBufferFormatPropertiesANDROID *format_prop =
      vk_find_struct(pProperties->pNext, ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID);

   /* Fill format properties of an Android hardware buffer. */
   if (format_prop)
      get_ahb_buffer_format_properties(device_h, buffer, format_prop);

   VkAndroidHardwareBufferFormatProperties2ANDROID *format_prop2 =
      vk_find_struct(pProperties->pNext, ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID);
   if (format_prop2)
      get_ahb_buffer_format_properties2(device_h, buffer, format_prop2);

   /* NOTE - We support buffers with only one handle but do not error on
    * multiple handle case. Reason is that we want to support YUV formats
    * where we have many logical planes but they all point to the same
    * buffer, like is the case with VK_FORMAT_G8_B8R8_2PLANE_420_UNORM.
    */
   const native_handle_t *handle = AHardwareBuffer_getNativeHandle(buffer);
   int dma_buf = (handle && handle->numFds) ? handle->data[0] : -1;
   if (dma_buf < 0)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   /* All memory types. */
   uint32_t memory_types = (1u << pdev->memory_properties.memoryTypeCount) - 1;

   pProperties->allocationSize = lseek(dma_buf, 0, SEEK_END);
   pProperties->memoryTypeBits = memory_types & ~pdev->memory_types_32bit;

   return VK_SUCCESS;
}

VkResult
radv_GetMemoryAndroidHardwareBufferANDROID(VkDevice device_h, const VkMemoryGetAndroidHardwareBufferInfoANDROID *pInfo,
                                           struct AHardwareBuffer **pBuffer)
{
   VK_FROM_HANDLE(radv_device_memory, mem, pInfo->memory);

   /* This should always be set due to the export handle types being set on
    * allocation. */
   assert(mem->vk.ahardware_buffer);

   /* Some quotes from Vulkan spec:
    *
    * "If the device memory was created by importing an Android hardware
    * buffer, vkGetMemoryAndroidHardwareBufferANDROID must return that same
    * Android hardware buffer object."
    *
    * "VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID must
    * have been included in VkExportMemoryAllocateInfo::handleTypes when
    * memory was created."
    */
   *pBuffer = mem->vk.ahardware_buffer;
   /* Increase refcount. */
   AHardwareBuffer_acquire(mem->vk.ahardware_buffer);
   return VK_SUCCESS;
}

#endif

VkFormat
radv_select_android_external_format(const void *next, VkFormat default_format)
{
#if RADV_SUPPORT_ANDROID_HARDWARE_BUFFER
   const VkExternalFormatANDROID *android_format = vk_find_struct_const(next, EXTERNAL_FORMAT_ANDROID);

   if (android_format && android_format->externalFormat) {
      return (VkFormat)android_format->externalFormat;
   }
#endif

   return default_format;
}

#if RADV_SUPPORT_ANDROID_HARDWARE_BUFFER
/* vk_android_get_ahb_layout_fds() failed (the stub build only has the fallback gralloc, which cannot
 * read Samsung's handles). Without a layout RADV would pick its own tiled/compressed layout while the
 * compositor reads the buffer as linear rows: a black or scrambled image. Samsung gralloc allocates
 * single-plane RGB buffers linearly, so synthesize LINEAR with the row stride the AHB reports (the
 * same assumption as radv_anb_synth_linear_layout() for swapchain buffers). Multi-planar (YUV)
 * formats keep the old behaviour. Returns true when the layout was filled in. */
static bool
radv_ahb_synth_linear_layout(struct AHardwareBuffer *buffer, const VkImageCreateInfo *info, uint64_t alloc_size,
                             VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_info, VkSubresourceLayout *layouts)
{
   if (vk_format_get_plane_count(info->format) != 1 || vk_format_is_compressed(info->format) ||
       info->mipLevels != 1 || info->arrayLayers != 1)
      return false;

   AHardwareBuffer_Desc desc;
   AHardwareBuffer_describe(buffer, &desc);
   const uint32_t bpe = vk_format_get_blocksize(info->format);
   uint64_t row_pitch = (uint64_t)desc.stride * bpe;
   /* Samsung's gralloc can report stride 0 here: read it from the private handle like the
    * swapchain path does. */
   if (bpe && desc.stride < info->extent.width) {
      const native_handle_t *hnd = AHardwareBuffer_getNativeHandle(buffer);
      u_gralloc_xclipse_dump("radv-ahb", hnd);
      row_pitch = hnd && hnd->numFds ? radv_anb_derive_stride_bytes(hnd, info, hnd->data[0], bpe) : 0;
   }
   if (!bpe || row_pitch < (uint64_t)info->extent.width * bpe || row_pitch * info->extent.height > alloc_size) {
      mesa_loge("[AHB] gralloc layout query failed and the AHB stride does not fit (stride %u px, %ux%u, "
                "%u B/px, BO %" PRIu64 " B): using RADV's own layout",
                desc.stride, info->extent.width, info->extent.height, bpe, alloc_size);
      return false;
   }

   layouts[0] = (VkSubresourceLayout){.offset = 0, .size = 0, .rowPitch = row_pitch};
   *mod_info = (VkImageDrmFormatModifierExplicitCreateInfoEXT){
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
      .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
      .drmFormatModifierPlaneCount = 1,
      .pPlaneLayouts = layouts,
   };
   static bool announced = false;
   if (!announced) {
      announced = true;
      if (ac_xclipse_log_level() >= 1)
         mesa_logi("[AHB] gralloc layout query failed -- SYNTHESIZED a linear layout, rowPitch=%" PRIu64
                   " B (AHB stride %u px, format %u, usage 0x%" PRIx64 ")",
                   row_pitch, desc.stride, desc.format, (uint64_t)desc.usage);
   }
   return true;
}
#endif

VkResult
radv_import_ahb_memory(struct radv_device *device, struct radv_device_memory *mem, unsigned priority)
{
#if RADV_SUPPORT_ANDROID_HARDWARE_BUFFER
   /* vk_device_memory_create() already holds a reference in
    * mem->vk.ahardware_buffer, whether it was imported or freshly
    * allocated for us (export-without-import case). We just wrap it. */
   struct AHardwareBuffer *buffer = mem->vk.ahardware_buffer;

   const native_handle_t *handle = AHardwareBuffer_getNativeHandle(buffer);
   int dma_buf = (handle && handle->numFds) ? handle->data[0] : -1;
   if (dma_buf < 0)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   uint64_t alloc_size = 0;
   VkResult result = radv_bo_from_fd(device, dma_buf, priority, mem, &alloc_size);
   if (result != VK_SUCCESS)
      return result;

   if (mem->image) {
      struct radeon_bo_metadata metadata;
      device->ws->buffer_get_metadata(device->ws, mem->bo, &metadata);

      assert(mem->image->vk.android_deferred_create_info);
      struct radv_image_create_info create_info = {
         .vk_info = mem->image->vk.android_deferred_create_info,
         .no_metadata_planes = true,
         .bo_metadata = &metadata,
      };

      VkImageDrmFormatModifierExplicitCreateInfoEXT *mod_info_p = NULL;
      VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
      VkSubresourceLayout layouts[RADV_ANDROID_MAX_PLANES];
      int plane_fds[RADV_ANDROID_MAX_PLANES] = {0};
      result = vk_android_get_ahb_layout_fds(buffer, &mod_info, layouts, RADV_ANDROID_MAX_PLANES, plane_fds);
      if (result == VK_SUCCESS)
         mod_info_p = &mod_info;
      else if (radv_ahb_synth_linear_layout(buffer, create_info.vk_info, alloc_size, &mod_info, layouts))
         mod_info_p = &mod_info;

      /* Planes in a dma-buf of their own (Samsung NV12M) get their own BO, and the image is made
       * disjoint so each plane is addressed from its binding; radv_BindImageMemory2() binds them. */
      bool fd_planes = false;
      for (unsigned i = 1; mod_info_p && i < mod_info.drmFormatModifierPlaneCount; i++) {
         if (plane_fds[i] == plane_fds[0])
            continue;
         uint64_t plane_size = 0;
         result = device->ws->buffer_from_fd(device->ws, plane_fds[i], priority, &mem->ahb_plane_bo[i - 1],
                                             &plane_size);
         if (result == VK_SUCCESS && plane_size < layouts[i].offset + layouts[i].rowPitch *
                                                     DIV_ROUND_UP(mem->image->vk.extent.height, 2))
            result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
         if (result != VK_SUCCESS) {
            for (unsigned j = 0; j < ARRAY_SIZE(mem->ahb_plane_bo); j++) {
               if (mem->ahb_plane_bo[j])
                  radv_bo_destroy(device, NULL, mem->ahb_plane_bo[j]);
               mem->ahb_plane_bo[j] = NULL;
            }
            radv_bo_destroy(device, NULL, mem->bo);
            mem->bo = NULL;
            return result;
         }
         fd_planes = true;
      }

      const uint64_t modifier = mod_info_p ? mod_info.drmFormatModifier : DRM_FORMAT_MOD_INVALID;
      result = radv_image_init_layout(device, create_info, modifier, mod_info_p, NULL, mem->image);
      if (result == VK_SUCCESS && alloc_size < mem->image->size)
         result = VK_ERROR_INVALID_EXTERNAL_HANDLE;
      if (result != VK_SUCCESS) {
         for (unsigned j = 0; j < ARRAY_SIZE(mem->ahb_plane_bo); j++) {
            if (mem->ahb_plane_bo[j])
               radv_bo_destroy(device, NULL, mem->ahb_plane_bo[j]);
            mem->ahb_plane_bo[j] = NULL;
         }
         radv_bo_destroy(device, NULL, mem->bo);
         mem->bo = NULL;
         return result;
      }
      if (fd_planes)
         mem->image->disjoint = true;
   } else if (mem->buffer) {
      if (alloc_size < mem->buffer->vk.size) {
         radv_bo_destroy(device, NULL, mem->bo);
         mem->bo = NULL;
         return VK_ERROR_INVALID_EXTERNAL_HANDLE;
      }
   }

   /* No AHardwareBuffer_acquire()/store here — ownership lives in
    * mem->vk.ahardware_buffer and is released by vk_device_memory_destroy(). */
   return VK_SUCCESS;
#else
   return VK_ERROR_EXTENSION_NOT_PRESENT;
#endif
}

bool
radv_android_gralloc_supports_format(VkFormat format, VkImageUsageFlags2KHR usage)
{
#if RADV_SUPPORT_ANDROID_HARDWARE_BUFFER
   /* Ideally we check AHardwareBuffer_isSupported.  But that test-allocates on most platforms and
    * seems a bit on the expensive side.  Return true as long as it is a format we understand.
    */
   (void)usage;
   return radv_ahb_format_for_vk_format(format);
#else
   (void)format;
   (void)usage;
   return false;
#endif
}
