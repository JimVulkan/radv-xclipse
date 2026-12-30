/*
 * Copyright 2026 JimVulkan
 * SPDX-License-Identifier: MIT
 */

/* Swap of idle device memory to a file.
 *
 * GPU buffers are never swapped by the kernels of the Exynos 2200, so a game that keeps more in
 * memory than the phone has gets killed. D3D12 games tell which heaps they do not need
 * (ID3D12Device::Evict), and vkd3d-proton passes that on as vkSetDeviceMemoryPriorityEXT(0.0).
 *
 * Vulkan calls the priority a hint. With RADV_XCLIPSE_SWAP_DIR set the app promises more: memory at
 * priority 0.0 is not used by the GPU until the priority is raised again. Then:
 *   0.0:   a worker thread waits for the work submitted so far, writes the contents to an unlinked
 *          file and frees the pages. The address stays reserved and is mapped as an unbound sparse
 *          range, so a stray access reads zero instead of faulting.
 *   > 0.0: new pages at the same address, contents read back, before the call returns.
 * Descriptors, images and device addresses stay valid because the address never changes.
 *
 * Never swapped: imported, exported, protected, window system and driver memory, memory the app has
 * mapped, and memory that was ever bound to a sparse resource. */

#include "radv_xclipse_swap.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include "c11/threads.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_thread.h"
#include "util/vma.h"
#include "radv_device.h"
#include "radv_device_memory.h"
#include "radv_entrypoints.h"
#include "radv_logcat.h"
#include "radv_physical_device.h"
#include "radv_queue.h"

#define SWAP_CHUNK      (4ull << 20)
#define SWAP_MIN_SIZE   (64ull << 10)
#define SWAP_FILE_LIMIT (8ull << 30)
#define SWAP_DISK_SPARE (1ull << 30) /* storage that is always left free */

struct radv_xclipse_swap {
   mtx_t lock;
   cnd_t work; /* the queue has an entry, or quit */
   cnd_t done; /* a memory object changed its state */
   thrd_t thread;
   bool quit;
   uint32_t cancel; /* the app wants the memory that is being saved */
   struct list_head queue;
   bool saving;
   struct util_vma_heap file_space;
   int fd;
};

static const char *
swap_dir(void)
{
   const char *dir = getenv("RADV_XCLIPSE_SWAP_DIR");
   return dir && dir[0] ? dir : NULL;
}

bool
radv_xclipse_swap_requested(const struct radv_physical_device *pdev)
{
   return pdev->info.pci_id == 0x73a0 && swap_dir();
}

static bool
swap_wait_gpu(struct radv_device *device)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);

   for (uint32_t i = 0; i < device->queue_count; i++) {
      struct radv_queue *queue = &device->queues[i];
      if (!queue->hw_ctx || queue->state.qf == RADV_QUEUE_SPARSE)
         continue;

      /* Waits up to a second for the last submission so far. Later ones do not matter: they may not
       * use this memory. */
      const enum amd_ip_type ip = radv_queue_family_to_ring(pdev, queue->state.qf);
      if (!device->ws->ctx_wait_idle(queue->hw_ctx, ip, queue->vk.index_in_family))
         return false;
   }
   return true;
}

static void
swap_file_free(struct radv_xclipse_swap *swap, uint64_t offset, uint64_t size)
{
   fallocate(swap->fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, offset, size);
   util_vma_heap_free(&swap->file_space, offset, size);
}

static bool
swap_io(int fd, bool write, uint8_t *data, uint64_t size, uint64_t offset)
{
   while (size) {
      const ssize_t n = write ? pwrite(fd, data, size, offset) : pread(fd, data, size, offset);
      if (n < 0 && errno == EINTR)
         continue;
      if (n <= 0)
         return false;
      data += n;
      offset += n;
      size -= n;
   }
   return true;
}

/* Called without the lock; nobody else touches the memory in state SAVING. */
static bool
swap_save(struct radv_device *device, struct radv_device_memory *mem, uint64_t offset)
{
   struct radv_xclipse_swap *swap = device->xclipse_swap;
   const uint64_t size = mem->alloc_size;
   const int64_t start = os_time_get_nano();
   struct statvfs fs;

   if (fstatvfs(swap->fd, &fs) || (uint64_t)fs.f_bavail * fs.f_frsize < size + SWAP_DISK_SPARE)
      return false;

   if (!swap_wait_gpu(device))
      return false;

   uint8_t *map = radv_buffer_map(device->ws, mem->bo);
   if (!map)
      return false;

   /* Push every chunk to storage and drop it from the page cache right away, otherwise the copy
    * takes as much memory as the buffer. */
   bool ok = true;
   for (uint64_t pos = 0; ok && pos < size; pos += SWAP_CHUNK) {
      const uint64_t len = MIN2(SWAP_CHUNK, size - pos);
      ok = !p_atomic_read(&swap->cancel) && swap_io(swap->fd, true, map + pos, len, offset + pos) &&
           !sync_file_range(swap->fd, offset + pos, len,
                            SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
      posix_fadvise(swap->fd, offset + pos, len, POSIX_FADV_DONTNEED);
   }

   device->ws->buffer_unmap(device->ws, mem->bo, false);

   ok = ok && device->ws->buffer_swap_out(device->ws, mem->bo) == VK_SUCCESS;
   RADV_LOGI("[SWAP] out %s: %llu KB in %.1f ms", ok ? "ok" : "stopped", (unsigned long long)size >> 10,
             (os_time_get_nano() - start) / 1e6);
   return ok;
}

/* Called without the lock; nobody else touches the memory in state LOADING. */
static bool
swap_load(struct radv_device *device, struct radv_device_memory *mem)
{
   struct radv_xclipse_swap *swap = device->xclipse_swap;
   const uint64_t size = mem->alloc_size;
   const uint64_t offset = mem->swap.file_offset;
   const int64_t start = os_time_get_nano();

   /* Pages of memory freed a moment ago come back when the GPU work that used them ends. */
   VkResult result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   for (unsigned i = 0; i < 100; i++) {
      result = device->ws->buffer_swap_in(device->ws, mem->bo);
      if (result == VK_SUCCESS)
         break;
      os_time_sleep(20000);
   }
   if (result != VK_SUCCESS) {
      vk_device_set_lost(&device->vk, "no memory to bring back a swapped out allocation of %llu bytes",
                         (unsigned long long)size);
      return false;
   }

   uint8_t *map = radv_buffer_map(device->ws, mem->bo);
   bool ok = map != NULL;
   for (uint64_t pos = 0; ok && pos < size; pos += SWAP_CHUNK) {
      const uint64_t len = MIN2(SWAP_CHUNK, size - pos);
      ok = swap_io(swap->fd, false, map + pos, len, offset + pos);
      posix_fadvise(swap->fd, offset + pos, len, POSIX_FADV_DONTNEED);
   }
   if (map)
      device->ws->buffer_unmap(device->ws, mem->bo, false);
   if (!ok)
      vk_device_set_lost(&device->vk, "reading back a swapped out allocation failed: %d", errno);

   RADV_LOGI("[SWAP] in: %llu KB in %.1f ms", (unsigned long long)size >> 10, (os_time_get_nano() - start) / 1e6);
   return true;
}

static int
swap_thread(void *data)
{
   struct radv_device *device = data;
   struct radv_xclipse_swap *swap = device->xclipse_swap;

   u_thread_setname("radv_swap");

   mtx_lock(&swap->lock);
   while (true) {
      while (!swap->quit && list_is_empty(&swap->queue))
         cnd_wait(&swap->work, &swap->lock);
      if (swap->quit)
         break;

      struct radv_device_memory *mem = list_first_entry(&swap->queue, struct radv_device_memory, swap.link);
      const uint64_t size = mem->alloc_size;
      const uint64_t offset = util_vma_heap_alloc(&swap->file_space, size, 4096);
      list_del(&mem->swap.link);
      mem->swap.state = RADV_XSWAP_SAVING;
      swap->saving = true;
      p_atomic_set(&swap->cancel, 0);
      mtx_unlock(&swap->lock);

      const bool ok = offset && swap_save(device, mem, offset);

      mtx_lock(&swap->lock);
      if (ok)
         mem->swap.file_offset = offset;
      else if (offset)
         swap_file_free(swap, offset, size);
      mem->swap.state = ok ? RADV_XSWAP_OUT : RADV_XSWAP_RESIDENT;
      swap->saving = false;
      cnd_broadcast(&swap->done);
   }
   mtx_unlock(&swap->lock);
   return 0;
}

/* With the lock held, which is dropped while waiting and loading. The memory is resident on return,
 * except after a lost device or with load = false (the memory is about to be freed). */
static void
swap_settle(struct radv_device *device, struct radv_device_memory *mem, bool load)
{
   struct radv_xclipse_swap *swap = device->xclipse_swap;

   while (true) {
      switch (mem->swap.state) {
      case RADV_XSWAP_RESIDENT:
         return;
      case RADV_XSWAP_QUEUED:
         list_del(&mem->swap.link);
         mem->swap.state = RADV_XSWAP_RESIDENT;
         cnd_broadcast(&swap->done);
         return;
      case RADV_XSWAP_SAVING:
         p_atomic_set(&swap->cancel, 1);
         FALLTHROUGH;
      case RADV_XSWAP_LOADING:
         cnd_wait(&swap->done, &swap->lock);
         break;
      case RADV_XSWAP_OUT:
         if (!load)
            return;

         mem->swap.state = RADV_XSWAP_LOADING;
         mtx_unlock(&swap->lock);
         const bool ok = swap_load(device, mem);
         mtx_lock(&swap->lock);
         if (ok)
            swap_file_free(swap, mem->swap.file_offset, mem->alloc_size);
         mem->swap.state = ok ? RADV_XSWAP_RESIDENT : RADV_XSWAP_OUT;
         cnd_broadcast(&swap->done);
         return;
      }
   }
}

void
radv_xclipse_swap_init(struct radv_device *device)
{
   if (!device->vk.enabled_features.pageableDeviceLocalMemory ||
       !radv_xclipse_swap_requested(radv_device_physical(device)))
      return;

   char path[4096];
   if (snprintf(path, sizeof(path), "%s/radv-swap-XXXXXX", swap_dir()) >= (int)sizeof(path))
      return;

   const int fd = mkostemp(path, O_CLOEXEC);
   if (fd < 0) {
      fprintf(stderr, "radv: no swap file in %s: %s\n", swap_dir(), strerror(errno));
      return;
   }
   unlink(path);

   struct radv_xclipse_swap *swap = calloc(1, sizeof(*swap));
   if (!swap) {
      close(fd);
      return;
   }

   swap->fd = fd;
   list_inithead(&swap->queue);
   /* Offset 0 stays unused: util_vma_heap_alloc returns it for "no space". */
   util_vma_heap_init(&swap->file_space, 4096, SWAP_FILE_LIMIT);
   swap->file_space.alloc_high = false;
   mtx_init(&swap->lock, mtx_plain);
   cnd_init(&swap->work);
   cnd_init(&swap->done);

   device->xclipse_swap = swap;
   if (u_thread_create(&swap->thread, swap_thread, device) != thrd_success) {
      device->xclipse_swap = NULL;
      cnd_destroy(&swap->done);
      cnd_destroy(&swap->work);
      mtx_destroy(&swap->lock);
      util_vma_heap_finish(&swap->file_space);
      free(swap);
      close(fd);
   }
}

void
radv_xclipse_swap_finish(struct radv_device *device)
{
   struct radv_xclipse_swap *swap = device->xclipse_swap;
   if (!swap)
      return;

   mtx_lock(&swap->lock);
   swap->quit = true;
   p_atomic_set(&swap->cancel, 1);
   cnd_signal(&swap->work);
   mtx_unlock(&swap->lock);
   thrd_join(swap->thread, NULL);

   device->xclipse_swap = NULL;
   cnd_destroy(&swap->done);
   cnd_destroy(&swap->work);
   mtx_destroy(&swap->lock);
   util_vma_heap_finish(&swap->file_space);
   close(swap->fd);
   free(swap);
}

void
radv_xclipse_swap_register(struct radv_device *device, struct radv_device_memory *mem)
{
   mem->swap.eligible =
      device->xclipse_swap && mem->alloc_size >= SWAP_MIN_SIZE && device->ws->buffer_can_swap(device->ws, mem->bo);
}

void
radv_xclipse_swap_unregister(struct radv_device *device, struct radv_device_memory *mem)
{
   struct radv_xclipse_swap *swap = device->xclipse_swap;
   if (!swap || !mem->swap.eligible)
      return;

   mtx_lock(&swap->lock);
   swap_settle(device, mem, false);
   if (mem->swap.state == RADV_XSWAP_OUT)
      swap_file_free(swap, mem->swap.file_offset, mem->alloc_size);
   mem->swap.eligible = false;
   mtx_unlock(&swap->lock);
}

void
radv_xclipse_swap_set_mapped(struct radv_device *device, struct radv_device_memory *mem, bool mapped)
{
   struct radv_xclipse_swap *swap = device->xclipse_swap;
   if (!swap || !mem->swap.eligible)
      return;

   mtx_lock(&swap->lock);
   if (mapped)
      swap_settle(device, mem, true);
   mem->swap.mapped = mapped;
   mtx_unlock(&swap->lock);
}

void
radv_xclipse_swap_pin(struct radv_device *device, struct radv_device_memory *mem)
{
   struct radv_xclipse_swap *swap = device->xclipse_swap;
   if (!swap || !mem || !mem->swap.eligible)
      return;

   mtx_lock(&swap->lock);
   if (!mem->swap.pinned) {
      swap_settle(device, mem, true);
      mem->swap.pinned = true;
   }
   mtx_unlock(&swap->lock);
}

bool
radv_xclipse_swap_drain(struct radv_device *device)
{
   struct radv_xclipse_swap *swap = device->xclipse_swap;
   if (!swap)
      return false;

   mtx_lock(&swap->lock);
   const bool any = swap->saving || !list_is_empty(&swap->queue);
   while (swap->saving || !list_is_empty(&swap->queue))
      cnd_wait(&swap->done, &swap->lock);
   mtx_unlock(&swap->lock);
   return any;
}

VKAPI_ATTR void VKAPI_CALL
radv_SetDeviceMemoryPriorityEXT(VkDevice _device, VkDeviceMemory memory, float priority)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_device_memory, mem, memory);
   struct radv_xclipse_swap *swap = device->xclipse_swap;

   if (!swap || !mem || !mem->swap.eligible)
      return;

   mtx_lock(&swap->lock);
   if (priority > 0.0f) {
      swap_settle(device, mem, true);
   } else if (mem->swap.state == RADV_XSWAP_RESIDENT && !mem->swap.mapped && !mem->swap.pinned) {
      mem->swap.state = RADV_XSWAP_QUEUED;
      list_addtail(&mem->swap.link, &swap->queue);
      cnd_signal(&swap->work);
   }
   mtx_unlock(&swap->lock);
}
