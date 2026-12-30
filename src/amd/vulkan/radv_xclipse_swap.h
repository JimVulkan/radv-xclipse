/*
 * Copyright 2026 JimVulkan
 * SPDX-License-Identifier: MIT
 */

/* Swap of idle device memory to a file, driven by VK_EXT_pageable_device_local_memory. Off unless
 * RADV_XCLIPSE_SWAP_DIR names a folder. See radv_xclipse_swap.c. */
#ifndef RADV_XCLIPSE_SWAP_H
#define RADV_XCLIPSE_SWAP_H

#include <stdbool.h>
#include <stdint.h>

#include "util/list.h"

struct radv_device;
struct radv_device_memory;
struct radv_physical_device;

enum radv_xclipse_swap_state {
   RADV_XSWAP_RESIDENT, /* zero: memory that never swaps stays here */
   RADV_XSWAP_QUEUED,
   RADV_XSWAP_SAVING,
   RADV_XSWAP_OUT,
   RADV_XSWAP_LOADING,
};

/* Per VkDeviceMemory, protected by the lock of the device's radv_xclipse_swap. */
struct radv_xclipse_swap_mem {
   struct list_head link;
   uint64_t file_offset;
   enum radv_xclipse_swap_state state;
   bool eligible;
   bool mapped; /* by the app */
   bool pinned; /* bound to a sparse resource: other addresses point at the pages as well */
};

bool radv_xclipse_swap_requested(const struct radv_physical_device *pdev);

void radv_xclipse_swap_init(struct radv_device *device);
void radv_xclipse_swap_finish(struct radv_device *device);

/* Memory without a CPU mapping cannot be saved: the allocation must drop NO_CPU_ACCESS. */
void radv_xclipse_swap_register(struct radv_device *device, struct radv_device_memory *mem);
void radv_xclipse_swap_unregister(struct radv_device *device, struct radv_device_memory *mem);

/* Both bring the memory back first when it is swapped out. */
void radv_xclipse_swap_set_mapped(struct radv_device *device, struct radv_device_memory *mem, bool mapped);
void radv_xclipse_swap_pin(struct radv_device *device, struct radv_device_memory *mem);

/* Wait for the queued saves. Returns true if there were any, so that a failed allocation is worth
 * another try. */
bool radv_xclipse_swap_drain(struct radv_device *device);

#endif /* RADV_XCLIPSE_SWAP_H */
