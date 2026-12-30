/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based on amdgpu winsys.
 * Copyright © 2011 Marek Olšák <maraeo@gmail.com>
 * Copyright © 2015 Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef RADV_AMDGPU_BO_H
#define RADV_AMDGPU_BO_H

#include "util/list.h"
#include "util/rb_tree.h"
#include "radv_amdgpu_winsys.h"

struct radv_amdgpu_winsys_bo_log {
   struct list_head list;
   uint64_t va;
   uint64_t size;
   uint64_t timestamp; /* CPU timestamp */
   uint64_t mapped_va;
   uint8_t is_virtual : 1;
   uint8_t destroyed : 1;
   uint8_t virtual_mapping : 1;
};

struct radv_amdgpu_winsys_bo {
   struct radeon_winsys_bo base;
   amdgpu_va_handle va_handle;
   uint32_t flags;
   uint8_t priority;

   ac_drm_bo bo;
   uint32_t bo_handle;

   void *cpu_map;

   bool emulate_sparse_residency;

   /* Exynos 2200 only, see radv_amdgpu_sparse_range. */
   struct rb_tree sparse_ranges;     /* virtual: what is mapped where */
   struct list_head sparse_bindings; /* not virtual: the ranges that show this BO, next = NULL before the first */

   /* The alignment this BO was created with (the IB reuse cache matches on it at destroy). */
   unsigned xclipse_alignment;

   /* What the kernel buffer was created with, to create it again after a swap. */
   uint32_t kernel_heap;
   uint64_t kernel_flags;
   bool swapped_out; /* no kernel buffer, the address range is mapped as unbound sparse memory */

   /* Counted by radv_xclipse_bo_churn() at create? Read back at destroy, so imports (never counted)
    * are not subtracted. */
   bool churn_counted;

   uint16_t memstat_slot; /* see radv_xclipse_memstat.h */
};

static inline struct radv_amdgpu_winsys_bo *
radv_amdgpu_winsys_bo(struct radeon_winsys_bo *bo)
{
   return (struct radv_amdgpu_winsys_bo *)bo;
}

void radv_amdgpu_bo_init_functions(struct radv_amdgpu_winsys *ws);

/* The process-wide IB cache must not outlive the winsys that parked into it. */
void radv_xclipse_ibcache_winsys_begin_destroy(struct radv_amdgpu_winsys *ws);
void radv_xclipse_ibcache_winsys_end_destroy(struct radv_amdgpu_winsys *ws);

#endif /* RADV_AMDGPU_BO_H */
