/*
 * Copyright 2026 JimVulkan
 * SPDX-License-Identifier: MIT
 *
 * NPU frame generation of RADV on Samsung Xclipse GPUs, for emulators and compatibility layers that
 * want to pace and present the generated frames themselves. This header is all they need: copy it.
 *
 * The driver gives the frame halfway between two frames of the app. It records the GPU work into
 * the caller's command buffers and runs the network on the NPU. It submits nothing, starts no
 * thread, and does not touch swapchains.
 *
 *    PFN_vkGetFrameGenerationXCLIPSE get = (PFN_vkGetFrameGenerationXCLIPSE)
 *       vkGetDeviceProcAddr(device, VK_GET_FRAME_GENERATION_XCLIPSE_NAME);
 *    XclipseFrameGenerationFunctions fg;
 *    if (!get || get(device, XCLIPSE_FRAME_GENERATION_VERSION, &fg) != VK_SUCCESS)
 *       return; // another driver, or one without it
 *
 *    XclipseFrameGenerationCreateInfo info = {width, height, format};
 *    XclipseFrameGeneration gen;
 *    if (fg.create(device, &info, &gen) != VK_SUCCESS) // up to 0.6 s, do it before the game runs
 *       return; // no NPU, or a format it does not take
 *
 * and for every frame of the app:
 *
 *    VkBool32 pair;
 *    fg.recordInput(gen, cmd1, frame, layout, &pair);
 *    // submit cmd1 with a fence
 *    if (pair) {
 *       // wait for the fence, on a thread that may block
 *       fg.runNetwork(gen);
 *       fg.recordOutput(gen, cmd2, target, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
 *       // submit cmd2, present target, then present frame half a frame time later
 *    }
 *
 * Rules:
 *  - The calls for one XclipseFrameGeneration must not overlap. Different ones are independent.
 *  - One pair at a time: submit cmd2 before the cmd1 of the next frame, both to the same queue. If a
 *    pair is not wanted any more, just record the next input once runNetwork has returned.
 *  - The queue must be able to do graphics and compute (family 0).
 *  - recordInput and recordOutput go outside of render passes. They change the compute pipeline,
 *    descriptor set 0 of the compute bind point and the push constants: bind yours again after them.
 *  - Images are 2D with one sample. Mip level 0 and array layer 0 are used, from the top left corner.
 */
#ifndef XCLIPSE_FRAME_GENERATION_H
#define XCLIPSE_FRAME_GENERATION_H

#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XCLIPSE_FRAME_GENERATION_VERSION     1
#define VK_GET_FRAME_GENERATION_XCLIPSE_NAME "vkGetFrameGenerationXCLIPSE"

typedef struct XclipseFrameGeneration_T *XclipseFrameGeneration;

typedef struct XclipseFrameGenerationCreateInfo {
   uint32_t width, height; /* of the frames, any size: the motion search always runs at 1920x1024 */
   VkFormat format;        /* RGBA8 or BGRA8 (A8B8G8R8_PACK32 too), UNORM or SRGB */
} XclipseFrameGenerationCreateInfo;

typedef struct XclipseFrameGenerationFunctions {
   /* VK_ERROR_FEATURE_NOT_PRESENT without a usable NPU: only the Exynos 2200 (Xclipse 920) has one
    * for now. VK_ERROR_FORMAT_NOT_SUPPORTED for other formats. */
   VkResult(VKAPI_PTR *create)(VkDevice device, const XclipseFrameGenerationCreateInfo *pCreateInfo,
                               XclipseFrameGeneration *pGeneration);

   /* Everything recorded with it must have finished on the GPU. NULL is fine. */
   void(VKAPI_PTR *destroy)(XclipseFrameGeneration generation);

   /* Copies the app's new frame and, if there is one before it, looks for the motion between them.
    * image needs TRANSFER_SRC usage and is in layout before and after. The frame is copied, so image
    * is free again once the command buffer has finished. *pPair says whether there is a frame to
    * generate: VK_FALSE for the first frame after create or reset. */
   VkResult(VKAPI_PTR *recordInput)(XclipseFrameGeneration generation, VkCommandBuffer commandBuffer, VkImage image,
                                    VkImageLayout layout, VkBool32 *pPair);

   /* Runs the network on the NPU and returns when it is done, about 3 ms on an Exynos 2200. Call it
    * once the command buffer of a recordInput that gave a pair has finished. After an error there is
    * no generated frame for this pair, the next one can work again. */
   VkResult(VKAPI_PTR *runNetwork)(XclipseFrameGeneration generation);

   /* Writes the generated frame into image, which needs TRANSFER_DST usage. Its old contents are
    * discarded, and it is in layout afterwards. Alpha is 1. */
   VkResult(VKAPI_PTR *recordOutput)(XclipseFrameGeneration generation, VkCommandBuffer commandBuffer, VkImage image,
                                     VkImageLayout layout);

   /* Forgets the last frame, so that nothing is generated between it and the next one: for scene
    * changes, loading screens and pauses. */
   void(VKAPI_PTR *reset)(XclipseFrameGeneration generation);
} XclipseFrameGenerationFunctions;

/* From vkGetDeviceProcAddr only. VK_ERROR_INCOMPATIBLE_DRIVER if the driver is older than version. */
typedef VkResult(VKAPI_PTR *PFN_vkGetFrameGenerationXCLIPSE)(VkDevice device, uint32_t version,
                                                             XclipseFrameGenerationFunctions *pFunctions);

#ifdef __cplusplus
}
#endif

#endif
