/* SPDX-License-Identifier: MIT */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include "radv_xclipse_scratch.h"

#define CHECK(expr)                                                                                                   \
   do {                                                                                                               \
      if (!(expr)) {                                                                                                  \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);                                                     \
         exit(EXIT_FAILURE);                                                                                          \
      }                                                                                                               \
   } while (0)

static void
check_scratch(void)
{
   uint32_t queue_bytes;

   CHECK(radv_xclipse_scratch_bytes(0, &queue_bytes) && queue_bytes == 0);
   CHECK(radv_xclipse_scratch_bytes(1, &queue_bytes) && queue_bytes == 1024);
   CHECK(radv_xclipse_scratch_bytes(256, &queue_bytes) && queue_bytes == 1024);
   CHECK(radv_xclipse_scratch_bytes(257, &queue_bytes) && queue_bytes == 2048);
   CHECK(radv_xclipse_scratch_bytes(1280, &queue_bytes) && queue_bytes == 5120);

   /* The device A/B used 384 waves. The existing odd-stride optimization is a
    * no-op for WAVESIZE 5; both unit interpretations cover the 1280 B footprint. */
   queue_bytes |= 1024;
   const uint32_t wavesize = queue_bytes >> 10;
   CHECK(wavesize == 5);
   CHECK(wavesize * 256 >= 1280 && wavesize * 1024 >= 1280);
   CHECK(radv_xclipse_scratch_allocation_fits(queue_bytes, 384));
   CHECK(queue_bytes * 384 == 1966080);

   CHECK(radv_xclipse_scratch_bytes(8191 * 256, &queue_bytes) && (queue_bytes >> 10) == 8191);
   CHECK(!radv_xclipse_scratch_bytes(8191 * 256 + 1, &queue_bytes));
   CHECK(!radv_xclipse_scratch_bytes(UINT32_MAX, &queue_bytes));
   CHECK(radv_xclipse_scratch_allocation_fits(8191 * 1024, 512));
   CHECK(!radv_xclipse_scratch_allocation_fits(8191 * 1024, 513));
   /* Allocation must be checked after odd-stride padding, not before. */
   CHECK(radv_xclipse_scratch_bytes(1024 * 256, &queue_bytes));
   CHECK(radv_xclipse_scratch_allocation_fits(queue_bytes, 4095));
   CHECK(!radv_xclipse_scratch_allocation_fits(queue_bytes | 1024, 4095));
}

int
main(void)
{
   check_scratch();
   return 0;
}
