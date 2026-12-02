/* SPDX-License-Identifier: MIT */

#include <stdio.h>
#include <stdlib.h>

#include "radv_descriptor_mask.h"

#define CHECK(expr)                                                                                                   \
   do {                                                                                                               \
      if (!(expr)) {                                                                                                  \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);                                                     \
         exit(EXIT_FAILURE);                                                                                          \
      }                                                                                                               \
   } while (0)

static void
check_descriptor_masks(void)
{
   const uint32_t task_sgprs = 0x15;
   const uint32_t valid = 0x0d;

   /* A graphics flush already cleared dirty, but the emulated task has not seen sets 0 and 2. */
   CHECK(radv_descriptor_emit_mask(task_sgprs, valid, 0) == 0);
   CHECK(radv_descriptor_emit_mask(task_sgprs, valid, valid) == 0x05);
   CHECK(radv_descriptor_emit_mask(task_sgprs, valid, 0x14) == 0x04);
   CHECK(radv_descriptor_emit_mask(task_sgprs, 0, 0xffffffff) == 0);

   /* The normal path remains the intersection even when invalid sets are dirty. */
   for (uint32_t enabled = 0; enabled < 32; enabled++) {
      for (uint32_t bound = 0; bound < 32; bound++) {
         for (uint32_t dirty = 0; dirty < 32; dirty++) {
            CHECK(radv_descriptor_emit_mask(enabled, bound, dirty) == (enabled & bound & dirty));
            CHECK(radv_descriptor_emit_mask(enabled, bound, bound) == (enabled & bound));
         }
      }
   }
}

int
main(void)
{
   check_descriptor_masks();
   return 0;
}
