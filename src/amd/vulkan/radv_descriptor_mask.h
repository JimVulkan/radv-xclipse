/* SPDX-License-Identifier: MIT */

#ifndef RADV_DESCRIPTOR_MASK_H
#define RADV_DESCRIPTOR_MASK_H

#include <stdint.h>

/* set_mask selects updates; even a full re-emit must not use invalid sets or SGPRs
 * not consumed by this stage. */
static inline uint32_t
radv_descriptor_emit_mask(uint32_t enabled, uint32_t valid, uint32_t set_mask)
{
   return enabled & valid & set_mask;
}

#endif
