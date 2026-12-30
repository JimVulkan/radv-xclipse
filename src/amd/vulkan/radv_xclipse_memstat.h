/*
 * Copyright 2026 JimVulkan
 * SPDX-License-Identifier: MIT
 */

#ifndef RADV_XCLIPSE_MEMSTAT_H
#define RADV_XCLIPSE_MEMSTAT_H

#include <stdint.h>

/* The driver function that asks for the next buffer on this thread, NULL for command streams. */
extern _Thread_local const char *radv_xclipse_memstat_owner;

/* Counts a kernel buffer. Returns the slot for radv_xclipse_memstat_add, 0 when off. */
uint16_t radv_xclipse_memstat_create(uint64_t size, uint32_t flags);
void radv_xclipse_memstat_add(uint16_t slot, uint64_t size, int sign);

#endif /* RADV_XCLIPSE_MEMSTAT_H */
