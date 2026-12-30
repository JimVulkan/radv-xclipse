/*
 * Copyright 2026 JimVulkan
 * SPDX-License-Identifier: MIT
 */

/* What the GPU memory of a process is used for.
 *
 * RADV_XCLIPSE_MEMSTAT=<file> appends a table to the file every 10 seconds: live kernel buffers by
 * the driver function that created them. Memory of the app (radv_alloc_memory) is also split by
 * allocation size, because pools and heaps are recognized by their size. A thread of its own does
 * the writing. */

#include "radv_xclipse_memstat.h"

#include <inttypes.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "c11/threads.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_thread.h"
#include "radv_radeon_winsys.h"

#define MEMSTAT_SLOTS 1024
#define MEMSTAT_FLAGS (RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_NO_CPU_ACCESS | RADEON_FLAG_GTT_WC)

struct memstat_slot {
   const char *owner;
   uint64_t size; /* 0 = any */
   uint32_t flags;
   uint32_t count;
   uint64_t bytes;
   uint64_t peak;
};

_Thread_local const char *radv_xclipse_memstat_owner;

static once_flag memstat_once = ONCE_FLAG_INIT;
static mtx_t memstat_mtx;
static const char *memstat_path;
/* Slot 0 means "not counted", the last one takes what does not fit. */
static struct memstat_slot memstat_slots[MEMSTAT_SLOTS];
static unsigned memstat_used = 1;

static int
memstat_compare(const void *a, const void *b)
{
   const struct memstat_slot *x = a, *y = b;
   return x->bytes < y->bytes ? 1 : x->bytes > y->bytes ? -1 : 0;
}

static int
memstat_thread(void *unused)
{
   static struct memstat_slot copy[MEMSTAT_SLOTS];

   u_thread_setname("radv-memstat");
   while (true) {
      os_time_sleep(10 * 1000 * 1000);

      mtx_lock(&memstat_mtx);
      memcpy(copy, memstat_slots, sizeof(copy));
      mtx_unlock(&memstat_mtx);

      uint64_t total = 0, app = 0;
      for (unsigned i = 1; i < MEMSTAT_SLOTS; i++) {
         total += copy[i].bytes;
         if (copy[i].owner && !strcmp(copy[i].owner, "radv_alloc_memory"))
            app += copy[i].bytes;
      }
      qsort(copy + 1, MEMSTAT_SLOTS - 1, sizeof(copy[0]), memstat_compare);

      FILE *f = fopen(memstat_path, "a");
      if (!f)
         continue;
      const struct mallinfo mi = mallinfo();
      fprintf(f, "== pid %d t %" PRId64 " s: GPU %.1f MB, app %.1f, driver %.1f; malloc live %.1f free %.1f\n", getpid(),
              os_time_get_nano() / 1000000000, total / 1048576.0, app / 1048576.0, (total - app) / 1048576.0,
              (size_t)mi.uordblks / 1048576.0, (size_t)mi.fordblks / 1048576.0);
      for (unsigned i = 1; i < MEMSTAT_SLOTS && copy[i].bytes; i++) {
         fprintf(f, "%9.2f MB peak %9.2f n %5u %s%s %s", copy[i].bytes / 1048576.0, copy[i].peak / 1048576.0,
                 copy[i].count, copy[i].flags & RADEON_FLAG_NO_CPU_ACCESS ? "gpu" : "cpu",
                 copy[i].flags & RADEON_FLAG_GTT_WC ? "-wc" : "", copy[i].owner);
         if (copy[i].size)
            fprintf(f, " %" PRIu64 " KB each", copy[i].size / 1024);
         fputc('\n', f);
      }
      fclose(f);
   }
   return 0;
}

static void
memstat_init(void)
{
   const char *path = getenv("RADV_XCLIPSE_MEMSTAT");
   thrd_t thread;

   if (!path || !*path)
      return;

   mtx_init(&memstat_mtx, mtx_plain);
   memstat_path = strdup(path);
   if (!memstat_path)
      return;
   if (thrd_create(&thread, memstat_thread, NULL) != thrd_success) {
      memstat_path = NULL;
      return;
   }
   thrd_detach(thread);
}

uint16_t
radv_xclipse_memstat_create(uint64_t size, uint32_t flags)
{
   call_once(&memstat_once, memstat_init);
   if (likely(!memstat_path))
      return 0;

   const char *owner = radv_xclipse_memstat_owner ? radv_xclipse_memstat_owner : "command streams";
   const uint64_t key = !strcmp(owner, "radv_alloc_memory") && size >= 1024 * 1024 ? size : 0;
   unsigned slot;

   flags &= MEMSTAT_FLAGS;

   mtx_lock(&memstat_mtx);
   for (slot = 1; slot < memstat_used; slot++) {
      const struct memstat_slot *s = &memstat_slots[slot];
      if (s->size == key && s->flags == flags && !strcmp(s->owner, owner))
         break;
   }
   if (slot == memstat_used) {
      if (memstat_used < MEMSTAT_SLOTS - 1) {
         memstat_used++;
         memstat_slots[slot] = (struct memstat_slot){.owner = owner, .size = key, .flags = flags};
      } else {
         slot = MEMSTAT_SLOTS - 1;
         memstat_slots[slot].owner = "other";
      }
   }
   mtx_unlock(&memstat_mtx);

   radv_xclipse_memstat_add(slot, size, 1);
   return slot;
}

void
radv_xclipse_memstat_add(uint16_t slot, uint64_t size, int sign)
{
   if (likely(!slot))
      return;

   struct memstat_slot *s = &memstat_slots[slot];

   mtx_lock(&memstat_mtx);
   s->bytes += sign * (int64_t)size;
   s->count += sign;
   s->peak = MAX2(s->peak, s->bytes);
   mtx_unlock(&memstat_mtx);
}
