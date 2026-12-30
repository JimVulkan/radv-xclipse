/*
 * Copyright 2026 JimVulkan
 * SPDX-License-Identifier: MIT
 */
#ifndef RADV_XCLIPSE_FG_H
#define RADV_XCLIPSE_FG_H

#include <stdbool.h>
#include <vulkan/vulkan_core.h>

struct radv_device;

/* Xclipse NPU frame generation (RADV_XCLIPSE_FG=1 / debug.radv_xclipse_fg 1, off by default).
 * See radv_xclipse_fg.c. */
void radv_xclipse_fg_install(struct radv_device *device, bool app_phase);
void radv_xclipse_fg_finish(struct radv_device *device);
/* True on the thread that presents the generated frames (skips per-present pacing there). */
bool radv_xclipse_fg_on_worker(void);
/* vkGetFrameGenerationXCLIPSE (xclipse_fg/xclipse_frame_generation.h), NULL for other names. */
PFN_vkVoidFunction radv_xclipse_fg_proc_addr(struct radv_device *device, const char *name);

#endif
