/*
 * Copyright 2026 JimVulkan
 * SPDX-License-Identifier: MIT
 *
 * Xclipse NPU frame generation (RADV_XCLIPSE_FG=1 / debug.radv_xclipse_fg 1, off by default): one
 * interpolated frame shown between every two frames the app presents, for apps and emulators
 * that load this driver.
 *
 * On Android the platform loader owns VK_KHR_swapchain, so the driver never sees vkQueuePresentKHR.
 * It does own the dispatchable handles the loader keeps its per-device data in: the first word of
 * every VkDevice and VkQueue points at the loader's driver::DeviceData, whose first member is the
 * API dispatch table every vkQueuePresentKHR trampoline calls through (frameworks/native
 * vulkan/libvulkan, driver.h and api_gen.h, stable since Android 7), and its first slot is
 * vkGetDeviceProcAddr, which the loader's own vkGetDeviceProcAddr calls for every name at call time.
 * That slot is replaced while the loader fills the table during vkCreateDevice, so apps that load
 * their entry points get the frame generator's. The slots the exported trampolines call are found
 * by value (the pointer the original returns for the name), never by offset, and rewritten too:
 *
 *  - vkCreateSwapchainKHR asks for FG_EXTRA_IMAGES more images (the generated frame and the app
 *    frames held back) and transfer usage. Only swapchains created after the hook can take part.
 *  - vkQueuePresentKHR copies the app's image, builds its luma pyramid, matches it against the
 *    previous frame's (symmetric block matching, flow at 1/8 resolution, fixed 1920x1024 analysis
 *    space) and warps both frames into the NPU's input cells, all in one submit on the app's queue.
 *    Then it hands the frame to a worker thread and returns without presenting. It never waits for
 *    our GPU or NPU work: while the worker is still busy, frames pass without a generated one.
 *  - With RADV_XCLIPSE_FG_TARGET / debug.radv_xclipse_fg_target set to a frame rate, frames are
 *    generated only while the app runs below it, and presented directly otherwise.
 *  - The worker waits for that submit, runs the net on the NPU (ENN, fg32x5q: 480x256 cells, from
 *    and into dma-bufs the GPU also maps), acquires a spare image and writes the blended middle
 *    frame into it on the GPU. A presenter thread presents it, and the app's frame half an app
 *    frame later, while the worker goes on with the next frame.
 *  - Queue submits and waits go through a device lock, since the worker presents on the app's
 *    queue from its own thread.
 *
 * The app's present returns the previous frame's present result. A present with a pNext chain,
 * several swapchains, or an unsupported format is passed through unchanged (after the worker
 * drains). The probe this is ported from is probe/gfx/fgprobe (FG_NS=4).
 *
 * Apps that pace and present themselves use the same passes and network without any of the hooks,
 * through vkGetFrameGenerationXCLIPSE (xclipse_fg/xclipse_frame_generation.h, at the end of this
 * file). It needs no option.
 */

#include "radv_xclipse_fg.h"
#include "radv_device.h"
#include "radv_entrypoints.h"
#include "radv_physical_device.h"
#include "radv_queue.h"
#include "vk_common_entrypoints.h"

VKAPI_ATTR void VKAPI_CALL
radv_GetDeviceQueue2(VkDevice _device, const VkDeviceQueueInfo2 *pQueueInfo, VkQueue *pQueue)
{
   vk_common_GetDeviceQueue2(_device, pQueueInfo, pQueue);
   /* the loader's API table is complete by the time the app asks for a queue */
   radv_xclipse_fg_install(radv_device_from_handle(_device), true);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
radv_GetDeviceProcAddr(VkDevice _device, const char *pName)
{
   radv_xclipse_fg_install(radv_device_from_handle(_device), false);
   PFN_vkVoidFunction fg = radv_xclipse_fg_proc_addr(radv_device_from_handle(_device), pName);
   if (fg)
      return fg;
   return vk_common_GetDeviceProcAddr(_device, pName);
}

#if !DETECT_OS_ANDROID

void
radv_xclipse_fg_install(struct radv_device *device, bool app_phase)
{
   (void)device;
   (void)app_phase;
}

void
radv_xclipse_fg_finish(struct radv_device *device)
{
   (void)device;
}

bool
radv_xclipse_fg_on_worker(void)
{
   return false;
}

PFN_vkVoidFunction
radv_xclipse_fg_proc_addr(struct radv_device *device, const char *name)
{
   (void)device;
   (void)name;
   return NULL;
}

#else

#include <dlfcn.h>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/system_properties.h>
#include <unistd.h>

#include "ac_xclipse_log.h"
#include "c11/threads.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"

#include "radv_xclipse_fg_model.h"
#include "xclipse_fg/xclipse_frame_generation.h"
#include "xclipse_fg/radv_xclipse_fg_spv.h"

#define FG_LOG(...) AC_XCLIPSE_LOGP(ANDROID_LOG_INFO, "radv-fg", __VA_ARGS__)

/* analysis space: luma pyramid of 4 levels from 960x512, NPU cells of 4x4 analysis pixels */
#define FG_LW 960
#define FG_LH 512
#define FG_LEVELS 4
#define FG_CW 480
#define FG_CH 256
#define FG_NBYTES (FG_CW * FG_CH * 32)
/* fg32x5q (tools/npusr, F:/rec/fg32x5q/net.nsr): the last layer's output quantization, and 2
 * channels per cell position (blend weight, luma residual) */
#define FG_OSCALE 0.0032030693255364895f
#define FG_OZP 128.0f
#define FG_NCH 2
#define FG_LAM 0.015f
#define FG_MAX_SWAPCHAINS 8
#define FG_MAX_WAITS 16
#define FG_MAX_TRIES 8
/* sync slots: one per app frame between its present call and our present of it. The app's present
 * waits for a free one only when the display itself is behind, never on our GPU or NPU work. */
#define FG_SLOTS 6
/* swapchain images on top of the app's: one for the generated frame, the rest for app frames we
 * hold. Holding more than that deadlocks: the worker's acquire of an image for the generated frame
 * blocks on Android whatever its timeout, and the frames that would free one wait behind it. */
#define FG_EXTRA_IMAGES 4

struct fg_pc {
   int32_t w, h, sw, sh, cw, ch, rad;
   float lam;
   int32_t ovl, nch;
   float oscale, ozp;
   int32_t swap;
};

enum { P_DOWN0, P_DOWN, P_LUMA8, P_MATCH8, P_MEDIAN, P_PACK, P_UNPACK, FG_NPIPE };

typedef struct {
   void *va;
   uint32_t size;
   uint32_t offset;
} EnnBuffer;

struct fg_buf {
   VkBuffer buf;
   VkDeviceMemory mem;
};

struct fg_swapchain {
   VkSwapchainKHR sc;
   VkFormat format;
   VkExtent2D extent;
   uint32_t app_images; /* what the app would have had without us */
};

struct fg_job {
   VkQueue queue;
   VkSwapchainKHR sc;
   uint32_t index;
   int slot, parity;
   bool gen;
   bool plain; /* no copy pass was recorded: present the app's frame as it is */
   uint64_t t; /* the app's present call */
};

/* what the worker hands the presenter: the app's image and, if gen_ok, the generated one */
struct fg_pair {
   VkQueue queue;
   VkSwapchainKHR sc;
   uint32_t index, gen_index;
   int slot;
   bool gen_ok;
};

enum {
   S_SUBMIT,
   S_SUBMIT2,
   S_SPARSE,
   S_QWAIT,
   S_DWAIT,
   S_CREATE_SC,
   S_DESTROY_SC,
   S_IMAGES,
   S_ACQUIRE,
   S_PRESENT,
   FG_NSLOTS
};

static const char *const fg_slot_names[FG_NSLOTS] = {
   "vkQueueSubmit",         "vkQueueSubmit2",         "vkQueueBindSparse",
   "vkQueueWaitIdle",       "vkDeviceWaitIdle",       "vkCreateSwapchainKHR",
   "vkDestroySwapchainKHR", "vkGetSwapchainImagesKHR", "vkAcquireNextImageKHR",
   "vkQueuePresentKHR",
};

struct radv_xclipse_fg {
   struct radv_device *device;
   VkDevice dev;

   /* the loader's API dispatch table, the slots rewritten and what they held */
   void **table;
   PFN_vkGetDeviceProcAddr orig_gdpa;
   VkPhysicalDevice pdev;
   PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR surface_caps;
   int slot[FG_NSLOTS];
   void *orig[FG_NSLOTS];
   int slots_done;

   mtx_t qlock; /* every queue operation of the device: the worker presents on the app's queue */
   mtx_t lock;  /* the job hand-off */
   cnd_t cond;
   thrd_t thread, pthread;
   bool thread_ok, pthread_ok, quit;
   bool inflight;
   struct fg_job jq[FG_SLOTS]; /* app -> worker */
   int jq_head, jq_n;
   struct fg_pair pq[FG_SLOTS]; /* worker -> presenter */
   int pq_head, pq_n;
   bool pbusy;
   VkResult result; /* worst present result since the app's last present */
   uint64_t last_call_ns, interval_ns;
   unsigned n_frames, n_plain;
   int max_out; /* app frames we may hold, from the swapchain's extra images */
   uint64_t target_ns; /* frame time of debug.radv_xclipse_fg_target, 0 to always generate */
   bool below;         /* the app runs below the target: generate */
   uint64_t win_start; /* the frame rate window: its first present */
   unsigned win_frames, streak;

   bool disabled, logged_direct;
   struct fg_swapchain scs[FG_MAX_SWAPCHAINS];
   unsigned nsc;

   /* created once */
   bool static_ok;
   VkDescriptorSetLayout dsl;
   VkPipelineLayout pl;
   VkPipeline pipes[FG_NPIPE];
   VkSampler sampler;
   struct fg_buf L[2][FG_LEVELS], Q[2][FG_LEVELS], V[FG_LEVELS], VM, dummy, nin, nout;
   VkCommandPool pool1, pool2;
   VkCommandBuffer cmd1[FG_SLOTS], cmd2[FG_SLOTS];
   VkFence fence[FG_SLOTS], fence_gen[FG_SLOTS];
   VkSemaphore sem_app[FG_SLOTS], sem_acq[FG_SLOTS], sem_gen[FG_SLOTS];
   int fd_in, fd_out;
   void *enn;
   uint64_t model;
   int (*EnnExecuteModel)(uint64_t);
   int (*EnnCloseModel)(uint64_t);
   int (*EnnReleaseBuffer)(EnnBuffer *);
   EnnBuffer *enn_buf[2];

   /* the active swapchain's */
   VkSwapchainKHR active;
   VkExtent2D extent;
   bool swap_rb;
   uint32_t nimages;
   VkImage *images;
   VkImage img[2];
   VkDeviceMemory img_mem[2];
   VkImageView view[2];
   struct fg_buf out;
   VkDescriptorPool dpool;
   VkDescriptorSet ds_down0[2], ds_down[2][FG_LEVELS], ds_luma8[2][FG_LEVELS], ds_match8[2][FG_LEVELS];
   VkDescriptorSet ds_median, ds_pack[2], ds_unpack[2];
   bool have_prev;
   int parity, slot_n;

   /* vkGetFrameGenerationXCLIPSE only: how far the current pair is */
   enum { FG_NO_PAIR, FG_PAIR_RECORDED, FG_PAIR_READY } pair;
};

static __thread bool fg_tls_worker;

bool
radv_xclipse_fg_on_worker(void)
{
   return fg_tls_worker;
}

#define D (&fg->device->vk.dispatch_table)

static inline struct radv_xclipse_fg *
fg_from_queue(VkQueue q)
{
   VK_FROM_HANDLE(radv_queue, queue, q);
   return radv_queue_device(queue)->xclipse_fg;
}

static inline struct radv_xclipse_fg *
fg_from_device(VkDevice d)
{
   return radv_device_from_handle(d)->xclipse_fg;
}

/* ---- resources ---- */

static uint32_t
fg_mem_type(struct radv_xclipse_fg *fg, uint32_t bits, VkMemoryPropertyFlags want)
{
   const VkPhysicalDeviceMemoryProperties *mp = &radv_device_physical(fg->device)->memory_properties;
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
      if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & want) == want)
         return i;
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
      if (bits & (1u << i))
         return i;
   return 0;
}

static bool
fg_buffer(struct radv_xclipse_fg *fg, VkDeviceSize size, struct fg_buf *b)
{
   VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                             .size = size,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT};
   if (D->CreateBuffer(fg->dev, &bci, NULL, &b->buf) != VK_SUCCESS)
      return false;
   VkMemoryRequirements mr;
   D->GetBufferMemoryRequirements(fg->dev, b->buf, &mr);
   VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = mr.size,
                               .memoryTypeIndex =
                                  fg_mem_type(fg, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
   if (D->AllocateMemory(fg->dev, &mai, NULL, &b->mem) != VK_SUCCESS)
      return false;
   return D->BindBufferMemory(fg->dev, b->buf, b->mem, 0) == VK_SUCCESS;
}

/* A system-heap dma-buf imported as a storage buffer: the memory the NPU reads or writes. The fd
 * stays open for ENN. */
static bool
fg_dmabuf(struct radv_xclipse_fg *fg, VkDeviceSize size, struct fg_buf *b, int *fd_out)
{
   int heap = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
   if (heap < 0)
      return false;
   struct dma_heap_allocation_data ad = {.len = size, .fd_flags = O_RDWR | O_CLOEXEC};
   int r = ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &ad);
   close(heap);
   if (r)
      return false;
   *fd_out = ad.fd;
   /* the NPU input's unused cell bytes must be zero, the output's do not matter */
   void *map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, ad.fd, 0);
   if (map != MAP_FAILED) {
      memset(map, 0, size);
      munmap(map, size);
   }

   VkExternalMemoryBufferCreateInfo ebi = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
                                           .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT};
   VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                             .pNext = &ebi,
                             .size = size,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
   if (D->CreateBuffer(fg->dev, &bci, NULL, &b->buf) != VK_SUCCESS)
      return false;
   VkMemoryRequirements mr;
   D->GetBufferMemoryRequirements(fg->dev, b->buf, &mr);
   VkMemoryFdPropertiesKHR fp = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
   if (D->GetMemoryFdPropertiesKHR(fg->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, ad.fd, &fp) != VK_SUCCESS)
      return false;
   VkImportMemoryFdInfoKHR imp = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
                                  .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                  .fd = dup(ad.fd)}; /* the driver owns this one once imported */
   VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .pNext = &imp,
                               .allocationSize = mr.size > size ? mr.size : size,
                               .memoryTypeIndex = fg_mem_type(fg, mr.memoryTypeBits & fp.memoryTypeBits, 0)};
   if (D->AllocateMemory(fg->dev, &mai, NULL, &b->mem) != VK_SUCCESS) {
      close(imp.fd);
      return false;
   }
   return D->BindBufferMemory(fg->dev, b->buf, b->mem, 0) == VK_SUCCESS;
}

static void
fg_buffer_free(struct radv_xclipse_fg *fg, struct fg_buf *b)
{
   if (b->buf)
      D->DestroyBuffer(fg->dev, b->buf, NULL);
   if (b->mem)
      D->FreeMemory(fg->dev, b->mem, NULL);
   b->buf = VK_NULL_HANDLE;
   b->mem = VK_NULL_HANDLE;
}

static bool
fg_init_npu(struct radv_xclipse_fg *fg)
{
   /* The model is compiled for the NPU of the Exynos 2200. Opening it on another one kills the ENN
    * service instead of giving an error (seen on the Exynos 1480). */
   if (radv_device_physical(fg->device)->info.xclipse_model != AC_XCLIPSE_920) {
      FG_LOG("the model does not run on this NPU");
      return false;
   }
   if (!fg_dmabuf(fg, FG_NBYTES, &fg->nin, &fg->fd_in) || !fg_dmabuf(fg, FG_NBYTES, &fg->nout, &fg->fd_out)) {
      FG_LOG("dma-buf for the NPU failed");
      return false;
   }
   /* the namespace the driver was loaded in may see ENN (the loader's sphal one does) or not (an
    * emulator's adrenotools one, an app's own): then the sphal namespace, the way same-process HALs
    * are loaded, through LLNDK libvndksupport */
   const char *via = "driver namespace";
   fg->enn = dlopen("libenn_user.samsung_slsi.so", RTLD_NOW);
   if (!fg->enn) {
      void *vs = dlopen("libvndksupport.so", RTLD_NOW);
      void *(*load_sphal)(const char *, int) = vs ? dlsym(vs, "android_load_sphal_library") : NULL;
      if (load_sphal)
         fg->enn = load_sphal("libenn_user.samsung_slsi.so", RTLD_NOW);
      via = "sphal namespace";
   }
   if (!fg->enn) {
      fg->enn = dlopen("/vendor/lib64/libenn_user.samsung_slsi.so", RTLD_NOW);
      via = "vendor path";
   }
   if (fg->enn)
      FG_LOG("ENN loaded from the %s", via);
   if (!fg->enn) {
      FG_LOG("no ENN: %s", dlerror());
      return false;
   }
   int (*EnnInitialize)(void) = dlsym(fg->enn, "EnnInitialize");
   int (*EnnSetPreferencePerfMode)(uint32_t) = dlsym(fg->enn, "EnnSetPreferencePerfMode");
   int (*EnnOpenModelFromMemory)(const char *, uint32_t, uint64_t *) = dlsym(fg->enn, "EnnOpenModelFromMemory");
   int (*EnnCreateBufferFromFd)(uint32_t, uint32_t, EnnBuffer **) = dlsym(fg->enn, "EnnCreateBufferFromFd");
   int (*EnnSetBufferByIndex)(uint64_t, int, uint32_t, EnnBuffer *) = dlsym(fg->enn, "EnnSetBufferByIndex");
   int (*EnnBufferCommit)(uint64_t) = dlsym(fg->enn, "EnnBufferCommit");
   fg->EnnExecuteModel = dlsym(fg->enn, "EnnExecuteModel");
   fg->EnnCloseModel = dlsym(fg->enn, "EnnCloseModel");
   if (!EnnInitialize || !EnnOpenModelFromMemory || !EnnCreateBufferFromFd || !EnnSetBufferByIndex ||
       !EnnBufferCommit || !fg->EnnExecuteModel) {
      FG_LOG("ENN lacks an entry point");
      return false;
   }
   fg->EnnReleaseBuffer = dlsym(fg->enn, "EnnReleaseBuffer");
   EnnBuffer **eb = fg->enn_buf;
   int r0 = EnnInitialize();
   if (EnnSetPreferencePerfMode)
      EnnSetPreferencePerfMode(1);
   int r1 = EnnOpenModelFromMemory(fgx_model, sizeof(fgx_model), &fg->model);
   int r2 = r1 ? -1 : EnnCreateBufferFromFd(fg->fd_in, FG_NBYTES, &eb[0]);
   int r3 = r2 ? -1 : EnnCreateBufferFromFd(fg->fd_out, FG_NBYTES, &eb[1]);
   int r4 = r3 ? -1 : EnnSetBufferByIndex(fg->model, 0, 0, eb[0]);
   int r5 = r4 ? -1 : EnnSetBufferByIndex(fg->model, 1, 0, eb[1]);
   int r6 = r5 ? -1 : EnnBufferCommit(fg->model);
   FG_LOG("ENN init %d open %d buffers %d %d set %d %d commit %d", r0, r1, r2, r3, r4, r5, r6);
   if (r1)
      fg->model = 0;
   return !r0 && !r1 && !r2 && !r3 && !r4 && !r5 && !r6;
}

/* The passes, the buffers between them and the network. */
static bool
fg_init_passes(struct radv_xclipse_fg *fg)
{
   VkDescriptorSetLayoutBinding lb[7];
   for (uint32_t i = 0; i < 7; i++)
      lb[i] = (VkDescriptorSetLayoutBinding){i,
                                             i < 5 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                                   : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
   VkDescriptorSetLayoutCreateInfo dli = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 7, .pBindings = lb};
   if (D->CreateDescriptorSetLayout(fg->dev, &dli, NULL, &fg->dsl) != VK_SUCCESS)
      return false;
   VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(struct fg_pc)};
   VkPipelineLayoutCreateInfo pli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                     .setLayoutCount = 1,
                                     .pSetLayouts = &fg->dsl,
                                     .pushConstantRangeCount = 1,
                                     .pPushConstantRanges = &pcr};
   if (D->CreatePipelineLayout(fg->dev, &pli, NULL, &fg->pl) != VK_SUCCESS)
      return false;

   const uint32_t *code[FG_NPIPE] = {fgx_down0_spv, fgx_down_spv,   fgx_luma8_spv, fgx_match8_spv,
                                     fgx_median_spv, fgx_pack_spv, fgx_unpack_spv};
   const size_t csz[FG_NPIPE] = {sizeof(fgx_down0_spv),  sizeof(fgx_down_spv),   sizeof(fgx_luma8_spv),
                                 sizeof(fgx_match8_spv), sizeof(fgx_median_spv), sizeof(fgx_pack_spv),
                                 sizeof(fgx_unpack_spv)};
   for (int i = 0; i < FG_NPIPE; i++) {
      VkShaderModuleCreateInfo smi = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = csz[i], .pCode = code[i]};
      VkComputePipelineCreateInfo cci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .pNext = &smi, /* VK_KHR_maintenance5: no module object */
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .pName = "main"},
         .layout = fg->pl};
      if (D->CreateComputePipelines(fg->dev, VK_NULL_HANDLE, 1, &cci, NULL, &fg->pipes[i]) != VK_SUCCESS)
         return false;
   }

   VkSamplerCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                              .magFilter = VK_FILTER_LINEAR,
                              .minFilter = VK_FILTER_LINEAR,
                              .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
   if (D->CreateSampler(fg->dev, &sci, NULL, &fg->sampler) != VK_SUCCESS)
      return false;

   for (int k = 0; k < FG_LEVELS; k++) {
      uint32_t lw = FG_LW >> k, lh = FG_LH >> k;
      for (int p = 0; p < 2; p++) {
         /* luma rows of lw / 4 + 2 uints (an edge uint either side), one uint past the end */
         if (!fg_buffer(fg, (VkDeviceSize)lw * lh * 4, &fg->L[p][k]) ||
             !fg_buffer(fg, (VkDeviceSize)(lw / 4 + 2) * lh * 4 + 4, &fg->Q[p][k]))
            return false;
      }
      if (!fg_buffer(fg, (VkDeviceSize)(lw / 4) * (lh / 4) * 8, &fg->V[k]))
         return false;
   }
   if (!fg_buffer(fg, (VkDeviceSize)(FG_LW / 4) * (FG_LH / 4) * 8, &fg->VM) || !fg_buffer(fg, 256, &fg->dummy))
      return false;
   return fg_init_npu(fg);
}

static bool
fg_init_static(struct radv_xclipse_fg *fg)
{
   if (fg->static_ok)
      return true;

   VkCommandPoolCreateInfo cpi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                  .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                  .queueFamilyIndex = 0};
   if (D->CreateCommandPool(fg->dev, &cpi, NULL, &fg->pool1) != VK_SUCCESS ||
       D->CreateCommandPool(fg->dev, &cpi, NULL, &fg->pool2) != VK_SUCCESS)
      return false;
   VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                      .commandPool = fg->pool1,
                                      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                      .commandBufferCount = FG_SLOTS};
   if (D->AllocateCommandBuffers(fg->dev, &cai, fg->cmd1) != VK_SUCCESS)
      return false;
   cai.commandPool = fg->pool2;
   if (D->AllocateCommandBuffers(fg->dev, &cai, fg->cmd2) != VK_SUCCESS)
      return false;
   VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkSemaphoreCreateInfo sei = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
   for (int i = 0; i < FG_SLOTS; i++) {
      if (D->CreateFence(fg->dev, &fci, NULL, &fg->fence[i]) != VK_SUCCESS ||
          D->CreateFence(fg->dev, &fci, NULL, &fg->fence_gen[i]) != VK_SUCCESS ||
          D->CreateSemaphore(fg->dev, &sei, NULL, &fg->sem_app[i]) != VK_SUCCESS ||
          D->CreateSemaphore(fg->dev, &sei, NULL, &fg->sem_acq[i]) != VK_SUCCESS ||
          D->CreateSemaphore(fg->dev, &sei, NULL, &fg->sem_gen[i]) != VK_SUCCESS)
         return false;
   }

   if (!fg_init_passes(fg))
      return false;
   fg->static_ok = true;
   return true;
}

static void
fg_free_static(struct radv_xclipse_fg *fg)
{
   for (int i = 0; i < 2; i++) {
      if (fg->enn_buf[i] && fg->EnnReleaseBuffer)
         fg->EnnReleaseBuffer(fg->enn_buf[i]);
      fg->enn_buf[i] = NULL;
   }
   if (fg->model && fg->EnnCloseModel)
      fg->EnnCloseModel(fg->model);
   fg->model = 0;
   for (int i = 0; i < FG_SLOTS; i++) {
      if (fg->fence[i])
         D->DestroyFence(fg->dev, fg->fence[i], NULL);
      if (fg->fence_gen[i])
         D->DestroyFence(fg->dev, fg->fence_gen[i], NULL);
      if (fg->sem_app[i])
         D->DestroySemaphore(fg->dev, fg->sem_app[i], NULL);
      if (fg->sem_acq[i])
         D->DestroySemaphore(fg->dev, fg->sem_acq[i], NULL);
      if (fg->sem_gen[i])
         D->DestroySemaphore(fg->dev, fg->sem_gen[i], NULL);
   }
   if (fg->pool1)
      D->DestroyCommandPool(fg->dev, fg->pool1, NULL);
   if (fg->pool2)
      D->DestroyCommandPool(fg->dev, fg->pool2, NULL);
   for (int k = 0; k < FG_LEVELS; k++) {
      for (int p = 0; p < 2; p++) {
         fg_buffer_free(fg, &fg->L[p][k]);
         fg_buffer_free(fg, &fg->Q[p][k]);
      }
      fg_buffer_free(fg, &fg->V[k]);
   }
   fg_buffer_free(fg, &fg->VM);
   fg_buffer_free(fg, &fg->dummy);
   fg_buffer_free(fg, &fg->nin);
   fg_buffer_free(fg, &fg->nout);
   if (fg->fd_in > 0)
      close(fg->fd_in);
   if (fg->fd_out > 0)
      close(fg->fd_out);
   if (fg->sampler)
      D->DestroySampler(fg->dev, fg->sampler, NULL);
   for (int i = 0; i < FG_NPIPE; i++)
      if (fg->pipes[i])
         D->DestroyPipeline(fg->dev, fg->pipes[i], NULL);
   if (fg->pl)
      D->DestroyPipelineLayout(fg->dev, fg->pl, NULL);
   if (fg->dsl)
      D->DestroyDescriptorSetLayout(fg->dev, fg->dsl, NULL);
}

static VkDescriptorSet
fg_set(struct radv_xclipse_fg *fg, const struct fg_buf *a, const struct fg_buf *b, const struct fg_buf *c,
       const struct fg_buf *d, const struct fg_buf *e, int pa, int pb)
{
   VkDescriptorSetAllocateInfo dai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                      .descriptorPool = fg->dpool,
                                      .descriptorSetCount = 1,
                                      .pSetLayouts = &fg->dsl};
   VkDescriptorSet ds;
   if (D->AllocateDescriptorSets(fg->dev, &dai, &ds) != VK_SUCCESS)
      return VK_NULL_HANDLE;
   const struct fg_buf *src[5] = {a, b, c, d, e};
   VkDescriptorBufferInfo bi[5];
   for (int i = 0; i < 5; i++)
      bi[i] = (VkDescriptorBufferInfo){(src[i] ? src[i] : &fg->dummy)->buf, 0, VK_WHOLE_SIZE};
   VkDescriptorImageInfo ii[2] = {
      {fg->sampler, fg->view[pa], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {fg->sampler, fg->view[pb], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
   };
   VkWriteDescriptorSet w[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .descriptorCount = 5,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = bi},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 5,
       .descriptorCount = 2,
       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       .pImageInfo = ii},
   };
   D->UpdateDescriptorSets(fg->dev, 2, w, 0, NULL);
   return ds;
}

static VkFormat
fg_unorm(VkFormat f, bool *swap_rb)
{
   switch (f) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      *swap_rb = false;
      return VK_FORMAT_R8G8B8A8_UNORM;
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
      *swap_rb = true;
      return VK_FORMAT_B8G8R8A8_UNORM;
   default:
      return VK_FORMAT_UNDEFINED;
   }
}

static void
fg_free_frames(struct radv_xclipse_fg *fg)
{
   if (fg->dpool)
      D->DestroyDescriptorPool(fg->dev, fg->dpool, NULL);
   fg->dpool = VK_NULL_HANDLE;
   for (int i = 0; i < 2; i++) {
      if (fg->view[i])
         D->DestroyImageView(fg->dev, fg->view[i], NULL);
      if (fg->img[i])
         D->DestroyImage(fg->dev, fg->img[i], NULL);
      if (fg->img_mem[i])
         D->FreeMemory(fg->dev, fg->img_mem[i], NULL);
      fg->view[i] = VK_NULL_HANDLE;
      fg->img[i] = VK_NULL_HANDLE;
      fg->img_mem[i] = VK_NULL_HANDLE;
   }
   fg_buffer_free(fg, &fg->out);
   fg->have_prev = false;
}

static void
fg_teardown_swapchain(struct radv_xclipse_fg *fg)
{
   if (!fg->active)
      return;
   /* nothing of ours may still run on the GPU */
   mtx_lock(&fg->qlock);
   D->DeviceWaitIdle(fg->dev);
   mtx_unlock(&fg->qlock);
   fg_free_frames(fg);
   free(fg->images);
   fg->images = NULL;
   fg->nimages = 0;
   fg->active = VK_NULL_HANDLE;
}

/* What depends on the size and format of the frames: our copies of the last two, the blended one,
 * and the descriptor sets. */
static bool
fg_setup_frames(struct radv_xclipse_fg *fg, VkFormat format, VkExtent2D extent)
{
   fg->extent = extent;
   VkFormat fmt = fg_unorm(format, &fg->swap_rb);

   for (int i = 0; i < 2; i++) {
      VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                              .imageType = VK_IMAGE_TYPE_2D,
                              .format = fmt,
                              .extent = {extent.width, extent.height, 1},
                              .mipLevels = 1,
                              .arrayLayers = 1,
                              .samples = VK_SAMPLE_COUNT_1_BIT,
                              .tiling = VK_IMAGE_TILING_OPTIMAL,
                              .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
      if (D->CreateImage(fg->dev, &ii, NULL, &fg->img[i]) != VK_SUCCESS)
         return false;
      VkMemoryRequirements mr;
      D->GetImageMemoryRequirements(fg->dev, fg->img[i], &mr);
      VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                  .allocationSize = mr.size,
                                  .memoryTypeIndex =
                                     fg_mem_type(fg, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
      if (D->AllocateMemory(fg->dev, &mai, NULL, &fg->img_mem[i]) != VK_SUCCESS ||
          D->BindImageMemory(fg->dev, fg->img[i], fg->img_mem[i], 0) != VK_SUCCESS)
         return false;
      VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                  .image = fg->img[i],
                                  .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                  .format = fmt,
                                  .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
      if (D->CreateImageView(fg->dev, &vi, NULL, &fg->view[i]) != VK_SUCCESS)
         return false;
   }
   if (!fg_buffer(fg, (VkDeviceSize)extent.width * extent.height * 4, &fg->out))
      return false;

   VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * 32},
                                 {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * 32}};
   VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                     .maxSets = 32,
                                     .poolSizeCount = 2,
                                     .pPoolSizes = ps};
   if (D->CreateDescriptorPool(fg->dev, &dpi, NULL, &fg->dpool) != VK_SUCCESS)
      return false;
   for (int p = 0; p < 2; p++) {
      int q = !p;
      fg->ds_down0[p] = fg_set(fg, NULL, NULL, NULL, &fg->L[p][0], NULL, p, p);
      for (int k = 1; k < FG_LEVELS; k++)
         fg->ds_down[p][k] = fg_set(fg, &fg->L[p][k - 1], NULL, NULL, &fg->L[p][k], NULL, p, p);
      for (int k = 0; k < FG_LEVELS; k++) {
         fg->ds_luma8[p][k] = fg_set(fg, &fg->L[p][k], NULL, NULL, &fg->Q[p][k], NULL, p, p);
         fg->ds_match8[p][k] = fg_set(fg, &fg->Q[q][k], &fg->Q[p][k], k < FG_LEVELS - 1 ? &fg->V[k + 1] : NULL,
                                      &fg->V[k], NULL, q, p);
      }
      fg->ds_pack[p] = fg_set(fg, NULL, NULL, &fg->VM, &fg->nin, NULL, q, p);
      fg->ds_unpack[p] = fg_set(fg, NULL, NULL, &fg->VM, &fg->out, &fg->nout, q, p);
   }
   fg->ds_median = fg_set(fg, NULL, NULL, &fg->V[0], &fg->VM, NULL, 0, 1);
   if (!fg->ds_median || !fg->ds_unpack[1])
      return false;
   fg->have_prev = false;
   return true;
}

static bool
fg_setup_swapchain(struct radv_xclipse_fg *fg, const struct fg_swapchain *s)
{
   PFN_vkGetSwapchainImagesKHR get_images = fg->orig[S_IMAGES];
   uint32_t n = 0;
   if (get_images(fg->dev, s->sc, &n, NULL) != VK_SUCCESS || !n)
      return false;
   fg->images = calloc(n, sizeof(VkImage));
   if (!fg->images || get_images(fg->dev, s->sc, &n, fg->images) != VK_SUCCESS)
      return false;
   fg->nimages = n;
   /* app frames we may hold: the extra images less the generated frame's */
   int extra = (int)n - (int)s->app_images;
   fg->max_out = CLAMP(extra - 1, 1, FG_SLOTS - 1);
   fg->active = s->sc;
   if (!fg_setup_frames(fg, s->format, s->extent))
      return false;
   FG_LOG("swapchain %ux%u format %d, %u images (app %u), %d app frames held at most", s->extent.width,
          s->extent.height, s->format, n, s->app_images, fg->max_out);
   return true;
}

/* ---- recording ---- */

static void
fg_pass(struct radv_xclipse_fg *fg, VkCommandBuffer cmd, int pipe, VkDescriptorSet ds, struct fg_pc pc)
{
   D->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fg->pipes[pipe]);
   D->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fg->pl, 0, 1, &ds, 0, NULL);
   D->CmdPushConstants(cmd, fg->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
   D->CmdDispatch(cmd, (pc.w + 7) / 8, (pc.h + 7) / 8, 1);
}

static void
fg_barrier(struct radv_xclipse_fg *fg, VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags sa,
           VkPipelineStageFlags dst, VkAccessFlags da)
{
   VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = sa, .dstAccessMask = da};
   D->CmdPipelineBarrier(cmd, src, dst, 0, 1, &mb, 0, NULL, 0, NULL);
}

static void
fg_cs_barrier(struct radv_xclipse_fg *fg, VkCommandBuffer cmd)
{
   fg_barrier(fg, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

static void
fg_image_barrier(struct radv_xclipse_fg *fg, VkCommandBuffer cmd, VkImage image, VkImageLayout from,
                 VkImageLayout to, VkPipelineStageFlags src, VkAccessFlags sa, VkPipelineStageFlags dst,
                 VkAccessFlags da)
{
   VkImageMemoryBarrier ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                              .srcAccessMask = sa,
                              .dstAccessMask = da,
                              .oldLayout = from,
                              .newLayout = to,
                              .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                              .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                              .image = image,
                              .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
   D->CmdPipelineBarrier(cmd, src, dst, 0, 0, NULL, 0, NULL, 1, &ib);
}

/* Out of a transfer layout into layout to. Nothing but the present follows a present layout. */
static void
fg_image_release(struct radv_xclipse_fg *fg, VkCommandBuffer cmd, VkImage image, VkImageLayout from,
                 VkImageLayout to, VkAccessFlags sa)
{
   const bool present = to == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
   fg_image_barrier(fg, cmd, image, from, to, VK_PIPELINE_STAGE_TRANSFER_BIT, sa,
                    present ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    present ? 0 : VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

/* The app's image, in the given layout before and after, into frame slot p, its pyramid, and with a
 * previous frame the flow and the NPU input. */
static void
fg_cmd_s1(struct radv_xclipse_fg *fg, VkCommandBuffer cmd, VkImage app, VkImageLayout layout, int p, bool match)
{
   /* after everything submitted before, the generated frame of the last job included */
   fg_barrier(fg, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
              VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
   fg_image_barrier(fg, cmd, app, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT);
   fg_image_barrier(fg, cmd, fg->img[p], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT);
   VkImageCopy rc = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .extent = {fg->extent.width, fg->extent.height, 1}};
   D->CmdCopyImage(cmd, app, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, fg->img[p], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &rc);
   fg_image_release(fg, cmd, app, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout, 0);
   fg_image_barrier(fg, cmd, fg->img[p], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

   int lw[FG_LEVELS], lh[FG_LEVELS];
   for (int k = 0; k < FG_LEVELS; k++) {
      lw[k] = FG_LW >> k;
      lh[k] = FG_LH >> k;
   }
   fg_pass(fg, cmd, P_DOWN0, fg->ds_down0[p], (struct fg_pc){.w = lw[0], .h = lh[0]});
   for (int k = 1; k < FG_LEVELS; k++) {
      fg_cs_barrier(fg, cmd);
      fg_pass(fg, cmd, P_DOWN, fg->ds_down[p][k], (struct fg_pc){lw[k], lh[k], lw[k - 1], lh[k - 1]});
   }
   fg_cs_barrier(fg, cmd);
   for (int k = 0; k < FG_LEVELS; k++)
      fg_pass(fg, cmd, P_LUMA8, fg->ds_luma8[p][k], (struct fg_pc){lw[k] / 4 + 2, lh[k], lw[k], lh[k]});
   fg_cs_barrier(fg, cmd);
   if (match) {
      for (int k = FG_LEVELS - 1; k >= 0; k--) {
         /* levels whose pixels are 4+ analysis pixels wide match over 3x3 blocks */
         struct fg_pc pc = {.w = lw[k] / 4,
                            .h = lh[k] / 4,
                            .sw = lw[k],
                            .sh = lh[k],
                            .rad = k == FG_LEVELS - 1 ? 4 : 2,
                            .lam = FG_LAM,
                            .ovl = (2 << k) >= 4};
         if (k < FG_LEVELS - 1) {
            pc.cw = lw[k + 1] / 4;
            pc.ch = lh[k + 1] / 4;
         }
         fg_pass(fg, cmd, P_MATCH8, fg->ds_match8[p][k], pc);
         fg_cs_barrier(fg, cmd);
      }
      fg_pass(fg, cmd, P_MEDIAN, fg->ds_median,
              (struct fg_pc){.w = lw[0] / 4, .h = lh[0] / 4, .cw = lw[0] / 4, .ch = lh[0] / 4});
      fg_cs_barrier(fg, cmd);
      fg_pass(fg, cmd, P_PACK, fg->ds_pack[p],
              (struct fg_pc){.w = FG_CW, .h = FG_CH, .sw = lw[0] / 4, .sh = lh[0] / 4});
      /* the NPU reads it once the fence has signalled */
      fg_barrier(fg, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT);
   }
}

/* The NPU's output blended into image gen, which ends up in the given layout. */
static void
fg_cmd_s2(struct radv_xclipse_fg *fg, VkCommandBuffer cmd, VkImage gen, VkImageLayout layout, int p)
{
   /* the NPU wrote nout behind the GPU's back */
   fg_barrier(fg, cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
              VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
   fg_pass(fg, cmd, P_UNPACK, fg->ds_unpack[p],
           (struct fg_pc){.w = fg->extent.width,
                          .h = fg->extent.height,
                          .sw = FG_LW / 4,
                          .sh = FG_LH / 4,
                          .cw = FG_CW,
                          .ch = FG_CH,
                          .nch = FG_NCH,
                          .oscale = FG_OSCALE,
                          .ozp = FG_OZP,
                          .swap = fg->swap_rb});
   fg_barrier(fg, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
   fg_image_barrier(fg, cmd, gen, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT);
   VkBufferImageCopy bc = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           .imageExtent = {fg->extent.width, fg->extent.height, 1}};
   D->CmdCopyBufferToImage(cmd, fg->out.buf, gen, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bc);
   fg_image_release(fg, cmd, gen, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, layout, VK_ACCESS_TRANSFER_WRITE_BIT);
}

static bool
fg_begin(struct radv_xclipse_fg *fg, VkCommandBuffer cmd)
{
   VkCommandBufferBeginInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
   return D->ResetCommandBuffer(cmd, 0) == VK_SUCCESS && D->BeginCommandBuffer(cmd, &cbi) == VK_SUCCESS;
}

static bool
fg_record_s1(struct radv_xclipse_fg *fg, VkCommandBuffer cmd, VkImage app, int p, bool match)
{
   if (!fg_begin(fg, cmd))
      return false;
   fg_cmd_s1(fg, cmd, app, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, p, match);
   return D->EndCommandBuffer(cmd) == VK_SUCCESS;
}

static bool
fg_record_s2(struct radv_xclipse_fg *fg, VkCommandBuffer cmd, VkImage gen, int p)
{
   if (!fg_begin(fg, cmd))
      return false;
   fg_cmd_s2(fg, cmd, gen, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, p);
   return D->EndCommandBuffer(cmd) == VK_SUCCESS;
}

/* ---- worker ---- */

static VkResult
fg_worse(VkResult a, VkResult b)
{
   if (a < 0)
      return a;
   if (b < 0)
      return b;
   return a != VK_SUCCESS ? a : b;
}

static VkResult
fg_present_one(struct radv_xclipse_fg *fg, VkQueue queue, VkSwapchainKHR sc, uint32_t index, VkSemaphore wait)
{
   VkPresentInfoKHR pi = {.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                          .waitSemaphoreCount = 1,
                          .pWaitSemaphores = &wait,
                          .swapchainCount = 1,
                          .pSwapchains = &sc,
                          .pImageIndices = &index};
   PFN_vkQueuePresentKHR present = fg->orig[S_PRESENT];
   mtx_lock(&fg->qlock);
   VkResult r = present(queue, &pi);
   mtx_unlock(&fg->qlock);
   return r;
}

/* The worker computes and the presenter presents, so that holding a frame for its presentation time
 * never delays the next frame's GPU and NPU work. With one thread doing both, the app's presents
 * waited on the hold, its frame rate dropped, the measured interval grew and the hold with it (Eden
 * at 60 fps settled at 28). The presenter owns every present of a pair: the generated frame as soon
 * as it is queued, the app's frame half an app frame after the generated one is ready (sooner if
 * the next pair is already waiting, so it never falls behind). */
static void
fg_pair_push(struct radv_xclipse_fg *fg, const struct fg_pair *pr)
{
   /* never full: the app's present keeps fewer than FG_SLOTS frames in flight */
   fg->pq[(fg->pq_head + fg->pq_n) % FG_SLOTS] = *pr;
   fg->pq_n++;
   cnd_broadcast(&fg->cond);
}

/* app frames between the app's present call and our present of them */
static int
fg_outstanding(const struct radv_xclipse_fg *fg)
{
   return fg->jq_n + fg->inflight + fg->pq_n + fg->pbusy;
}

static int
fg_presenter(void *arg)
{
   struct radv_xclipse_fg *fg = arg;
   fg_tls_worker = true;
   uint64_t st[2] = {0};
   unsigned st_n = 0;

   mtx_lock(&fg->lock);
   for (;;) {
      while (!fg->pq_n && !fg->quit)
         cnd_wait(&fg->cond, &fg->lock);
      if (!fg->pq_n)
         break;
      struct fg_pair pr = fg->pq[fg->pq_head];
      fg->pq_head = (fg->pq_head + 1) % FG_SLOTS;
      fg->pq_n--;
      fg->pbusy = true;
      uint64_t interval = fg->interval_ns;
      cnd_broadcast(&fg->cond);
      mtx_unlock(&fg->lock);

      VkResult res = VK_SUCCESS;
      if (pr.gen_ok) {
         uint64_t t0 = os_time_get_nano();
         res = fg_present_one(fg, pr.queue, pr.sc, pr.gen_index, fg->sem_gen[pr.slot]);
         uint64_t t1 = os_time_get_nano();
         /* the app's frame is ready already, the generated one only once the GPU has unpacked it */
         D->WaitForFences(fg->dev, 1, &fg->fence_gen[pr.slot], VK_TRUE, UINT64_MAX);
         D->ResetFences(fg->dev, 1, &fg->fence_gen[pr.slot]);
         uint64_t t2 = os_time_get_nano();
         st[0] += t1 - t0;
         st[1] += t2 - t1;
         if (++st_n == 120) {
            FG_LOG("presenter, mean of 120 generated frames: present %.2f then blend pass %.2f ms",
                   st[0] / 120e6, st[1] / 120e6);
            st[0] = st[1] = 0;
            st_n = 0;
         }
         uint64_t deadline = os_time_get_nano() + interval / 2;
         mtx_lock(&fg->lock);
         for (uint64_t now = os_time_get_nano(); now < deadline && !fg->pq_n && !fg->quit;
              now = os_time_get_nano()) {
            struct timespec ts;
            timespec_get(&ts, TIME_UTC);
            uint64_t abs_ns = (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec + (deadline - now);
            ts.tv_sec = abs_ns / 1000000000ull;
            ts.tv_nsec = abs_ns % 1000000000ull;
            cnd_timedwait(&fg->cond, &fg->lock, &ts);
         }
         mtx_unlock(&fg->lock);
      }
      res = fg_worse(res, fg_present_one(fg, pr.queue, pr.sc, pr.index, fg->sem_app[pr.slot]));

      mtx_lock(&fg->lock);
      fg->result = fg_worse(fg->result, res);
      fg->pbusy = false;
      cnd_broadcast(&fg->cond);
   }
   mtx_unlock(&fg->lock);
   return 0;
}

static int
fg_worker(void *arg)
{
   struct radv_xclipse_fg *fg = arg;
   fg_tls_worker = true;
   bool enn_failed_logged = false;
   uint64_t st[5] = {0};
   unsigned st_n = 0;

   mtx_lock(&fg->lock);
   for (;;) {
      while (!fg->jq_n && !fg->quit)
         cnd_wait(&fg->cond, &fg->lock);
      if (!fg->jq_n)
         break;
      struct fg_job job = fg->jq[fg->jq_head];
      fg->jq_head = (fg->jq_head + 1) % FG_SLOTS;
      fg->jq_n--;
      fg->inflight = true;
      if (job.plain) {
         /* nothing of ours to wait for: straight on to the presenter, in order */
         struct fg_pair pr = {job.queue, job.sc, job.index, 0, job.slot, false};
         fg_pair_push(fg, &pr);
         fg->inflight = false;
         cnd_broadcast(&fg->cond);
         continue;
      }
      mtx_unlock(&fg->lock);

      uint64_t t0 = os_time_get_nano();
      D->WaitForFences(fg->dev, 1, &fg->fence[job.slot], VK_TRUE, UINT64_MAX);
      D->ResetFences(fg->dev, 1, &fg->fence[job.slot]);
      uint64_t t1 = os_time_get_nano();

      bool gen = job.gen;
      if (gen) {
         int er = fg->EnnExecuteModel(fg->model);
         if (er) {
            gen = false;
            if (!enn_failed_logged)
               FG_LOG("EnnExecuteModel %d", er);
            enn_failed_logged = true;
         }
      }
      uint64_t t2 = os_time_get_nano(), t3 = t2;
      struct fg_pair pr = {job.queue, job.sc, job.index, 0, job.slot, false};
      if (gen) {
         /* a spare image, without waiting for one: two were added to the swapchain for this */
         PFN_vkAcquireNextImageKHR acquire = fg->orig[S_ACQUIRE];
         VkResult r = acquire(fg->dev, job.sc, 0, fg->sem_acq[job.slot], VK_NULL_HANDLE, &pr.gen_index);
         t3 = os_time_get_nano();
         if ((r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) && pr.gen_index < fg->nimages &&
             fg_record_s2(fg, fg->cmd2[job.slot], fg->images[pr.gen_index], job.parity)) {
            VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                               .waitSemaphoreCount = 1,
                               .pWaitSemaphores = &fg->sem_acq[job.slot],
                               .pWaitDstStageMask = &stage,
                               .commandBufferCount = 1,
                               .pCommandBuffers = &fg->cmd2[job.slot],
                               .signalSemaphoreCount = 1,
                               .pSignalSemaphores = &fg->sem_gen[job.slot]};
            mtx_lock(&fg->qlock);
            pr.gen_ok = D->QueueSubmit(job.queue, 1, &si, fg->fence_gen[job.slot]) == VK_SUCCESS;
            mtx_unlock(&fg->qlock);
         }
      }

      /* stage times, logged now and then while debug.radv_xclipse_log is set: in milliseconds,
       * queued (app present to worker), copy pass (its fence), NPU, acquire, record + submit */
      uint64_t t4 = os_time_get_nano();
      st[0] += t0 - job.t;
      st[1] += t1 - t0;
      st[2] += t2 - t1;
      st[3] += t3 - t2;
      st[4] += t4 - t3;
      if (++st_n == 120) {
         FG_LOG("worker, mean of 120 copy-pass frames: queued %.2f copy %.2f npu %.2f acquire %.2f submit %.2f ms",
                st[0] / 120e6, st[1] / 120e6, st[2] / 120e6, st[3] / 120e6, st[4] / 120e6);
         memset(st, 0, sizeof(st));
         st_n = 0;
      }

      /* to the presenter; then the app may record its next copy pass: ours are all queued */
      mtx_lock(&fg->lock);
      fg_pair_push(fg, &pr);
      fg->inflight = false;
      cnd_broadcast(&fg->cond);
   }
   mtx_unlock(&fg->lock);
   return 0;
}

static void
fg_drain(struct radv_xclipse_fg *fg)
{
   mtx_lock(&fg->lock);
   while (fg_outstanding(fg))
      cnd_wait(&fg->cond, &fg->lock);
   mtx_unlock(&fg->lock);
}

static const struct fg_swapchain *
fg_find_sc(struct radv_xclipse_fg *fg, VkSwapchainKHR sc)
{
   for (unsigned i = 0; i < fg->nsc; i++)
      if (fg->scs[i].sc == sc)
         return &fg->scs[i];
   return NULL;
}

static void
fg_forget_sc(struct radv_xclipse_fg *fg, VkSwapchainKHR sc)
{
   for (unsigned i = 0; i < fg->nsc; i++)
      if (fg->scs[i].sc == sc) {
         fg->scs[i] = fg->scs[--fg->nsc];
         return;
      }
}

/* ---- the loader's slots ---- */

static VKAPI_ATTR VkResult VKAPI_CALL
fg_QueueSubmit(VkQueue queue, uint32_t n, const VkSubmitInfo *s, VkFence f)
{
   struct radv_xclipse_fg *fg = fg_from_queue(queue);
   PFN_vkQueueSubmit fn = fg->orig[S_SUBMIT];
   mtx_lock(&fg->qlock);
   VkResult r = fn(queue, n, s, f);
   mtx_unlock(&fg->qlock);
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_QueueSubmit2(VkQueue queue, uint32_t n, const VkSubmitInfo2 *s, VkFence f)
{
   struct radv_xclipse_fg *fg = fg_from_queue(queue);
   PFN_vkQueueSubmit2 fn = fg->orig[S_SUBMIT2];
   mtx_lock(&fg->qlock);
   VkResult r = fn(queue, n, s, f);
   mtx_unlock(&fg->qlock);
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_QueueBindSparse(VkQueue queue, uint32_t n, const VkBindSparseInfo *s, VkFence f)
{
   struct radv_xclipse_fg *fg = fg_from_queue(queue);
   PFN_vkQueueBindSparse fn = fg->orig[S_SPARSE];
   mtx_lock(&fg->qlock);
   VkResult r = fn(queue, n, s, f);
   mtx_unlock(&fg->qlock);
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_QueueWaitIdle(VkQueue queue)
{
   struct radv_xclipse_fg *fg = fg_from_queue(queue);
   PFN_vkQueueWaitIdle fn = fg->orig[S_QWAIT];
   fg_drain(fg);
   mtx_lock(&fg->qlock);
   VkResult r = fn(queue);
   mtx_unlock(&fg->qlock);
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_DeviceWaitIdle(VkDevice device)
{
   struct radv_xclipse_fg *fg = fg_from_device(device);
   PFN_vkDeviceWaitIdle fn = fg->orig[S_DWAIT];
   fg_drain(fg);
   mtx_lock(&fg->qlock);
   VkResult r = fn(device);
   mtx_unlock(&fg->qlock);
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_CreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR *ci, const VkAllocationCallbacks *alloc,
                      VkSwapchainKHR *psc)
{
   struct radv_xclipse_fg *fg = fg_from_device(device);
   PFN_vkCreateSwapchainKHR fn = fg->orig[S_CREATE_SC];
   fg_drain(fg);
   if (ci->oldSwapchain && ci->oldSwapchain == fg->active)
      fg_teardown_swapchain(fg);

   bool swap_rb;
   bool ok = !fg->disabled && fg_unorm(ci->imageFormat, &swap_rb) != VK_FORMAT_UNDEFINED &&
             ci->imageArrayLayers == 1 && ci->presentMode != VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR &&
             ci->presentMode != VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR &&
             fg->nsc < FG_MAX_SWAPCHAINS;
   FG_LOG("vkCreateSwapchainKHR format %d %ux%u min %u mode %d: %s", ci->imageFormat, ci->imageExtent.width,
          ci->imageExtent.height, ci->minImageCount, ci->presentMode, ok ? "frame generation" : "passed through");
   if (ok) {
      /* FG_EXTRA_IMAGES for the generated frame and the app frames we hold. The loader raises the
       * count to the surface's minimum (min undequeued + 2) and only that many beyond the
       * consumer's share can be held at once, so they go on top of that minimum. */
      VkSwapchainCreateInfoKHR m = *ci;
      VkSurfaceCapabilitiesKHR caps = {0};
      uint32_t base = ci->minImageCount;
      if (fg->surface_caps && fg->surface_caps(fg->pdev, ci->surface, &caps) == VK_SUCCESS)
         base = MAX2(base, caps.minImageCount);
      m.minImageCount = base + FG_EXTRA_IMAGES;
      if (caps.maxImageCount)
         m.minImageCount = MIN2(m.minImageCount, caps.maxImageCount);
      m.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      VkResult r = fn(device, &m, alloc, psc);
      if (r == VK_SUCCESS) {
         fg->scs[fg->nsc++] = (struct fg_swapchain){*psc, ci->imageFormat, ci->imageExtent, base};
         return r;
      }
      FG_LOG("swapchain with more images failed (%d), plain one instead", r);
   }
   return fn(device, ci, alloc, psc);
}

static VKAPI_ATTR void VKAPI_CALL
fg_DestroySwapchainKHR(VkDevice device, VkSwapchainKHR sc, const VkAllocationCallbacks *alloc)
{
   struct radv_xclipse_fg *fg = fg_from_device(device);
   PFN_vkDestroySwapchainKHR fn = fg->orig[S_DESTROY_SC];
   fg_drain(fg);
   if (sc && sc == fg->active)
      fg_teardown_swapchain(fg);
   fg_forget_sc(fg, sc);
   fn(device, sc, alloc);
}

static VkResult
fg_present_direct(struct radv_xclipse_fg *fg, VkQueue queue, const VkPresentInfoKHR *info)
{
   PFN_vkQueuePresentKHR fn = fg->orig[S_PRESENT];
   fg_drain(fg);
   mtx_lock(&fg->qlock);
   VkResult r = fn(queue, info);
   mtx_unlock(&fg->qlock);
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *info)
{
   struct radv_xclipse_fg *fg = fg_from_queue(queue);
   VK_FROM_HANDLE(radv_queue, rq, queue);
   const struct fg_swapchain *s = NULL;
   if (!fg->disabled && !p_atomic_read(&fg->device->xclipse_fg_users) && info->swapchainCount == 1 && !info->pNext && info->waitSemaphoreCount <= FG_MAX_WAITS &&
       rq->state.qf == RADV_QUEUE_GENERAL)
      s = fg_find_sc(fg, info->pSwapchains[0]);
   if (!s) {
      if (!fg->logged_direct)
         FG_LOG("present passed through: %u swapchains, pNext sType %d, %u waits, qf %d, known %d, disabled %d",
                info->swapchainCount, info->pNext ? (int)((const VkBaseInStructure *)info->pNext)->sType : 0,
                info->waitSemaphoreCount, rq->state.qf,
                info->swapchainCount ? fg_find_sc(fg, info->pSwapchains[0]) != NULL : 0, fg->disabled);
      fg->logged_direct = true;
      fg->have_prev = false;
      return fg_present_direct(fg, queue, info);
   }

   if (fg->active != s->sc) {
      fg_drain(fg);
      fg_teardown_swapchain(fg);
      if (!fg_init_static(fg)) {
         FG_LOG("frame generation off: setup failed");
         fg->disabled = true;
         return fg_present_direct(fg, queue, info);
      }
      struct fg_swapchain copy = *s;
      if (!fg_setup_swapchain(fg, &copy)) {
         fg_teardown_swapchain(fg);
         fg_forget_sc(fg, copy.sc);
         return fg_present_direct(fg, queue, info);
      }
   }

   uint64_t now = os_time_get_nano();
   mtx_lock(&fg->lock);
   uint64_t dt = now - fg->last_call_ns;
   fg->last_call_ns = now;
   if (dt > 250000000ull || !fg->interval_ns)
      fg->interval_ns = MIN2(dt, 33333333ull);
   else
      fg->interval_ns = (fg->interval_ns * 3 + dt) / 4;
   /* With a target, generate below it only: on under 87% of it, off again over 95%, each over two
    * half-second windows in a row. A per-frame average flipped on every single slow frame (Eden:
    * 99 flips in 50 s at a steady 60, none long enough to generate a frame). */
   if (fg->target_ns) {
      if (!fg->win_start || now - fg->win_start > 1000000000ull) {
         fg->win_start = now;
         fg->win_frames = 0;
      }
      fg->win_frames++;
      uint64_t span = now - fg->win_start;
      if (span >= 500000000ull) {
         /* frames per second of the window against the target's, times 100 */
         uint64_t pct = (uint64_t)(fg->win_frames - 1) * fg->target_ns * 100 / span;
         bool want = fg->below ? pct < 95 : pct < 87;
         fg->streak = want != fg->below ? fg->streak + 1 : 0;
         if (fg->streak >= 2) {
            fg->below = want;
            fg->streak = 0;
            FG_LOG("app at %.1f fps: frame generation %s", (fg->win_frames - 1) * 1e9 / span,
                   want ? "on" : "off");
         }
         fg->win_start = now;
         fg->win_frames = 1;
      }
      bool below = fg->below;
      if (!below && !fg_outstanding(fg)) {
         /* at the target and nothing of ours in flight: the app's present as it is, at once */
         fg->have_prev = false;
         VkResult ret = fg->result;
         fg->result = VK_SUCCESS;
         mtx_unlock(&fg->lock);
         PFN_vkQueuePresentKHR fn = fg->orig[S_PRESENT];
         mtx_lock(&fg->qlock);
         VkResult r = fn(queue, info);
         mtx_unlock(&fg->qlock);
         return fg_worse(ret, r);
      }
   }
   /* Never wait for our GPU or NPU work here: apps present under their own submit lock (Eden
    * does), so a wait in here stalls their next frame's submits and the GPU idles. It waits only
    * while max_out frames are held already, which takes three frames of backlog. If the worker is still
    * on an earlier frame, this one is presented as it is, without a copy pass: the copy would
    * overwrite the frame the worker's blend still has to read, and the NPU's input with it. */
   while (fg_outstanding(fg) >= fg->max_out)
      cnd_wait(&fg->cond, &fg->lock);
   bool busy = fg->jq_n || fg->inflight || (fg->target_ns && !fg->below);
   VkResult ret = fg->result;
   fg->result = VK_SUCCESS;
   mtx_unlock(&fg->lock);

   int slot = fg->slot_n = (fg->slot_n + 1) % FG_SLOTS;
   uint32_t index = info->pImageIndices[0];
   if (index >= fg->nimages) {
      fg->have_prev = false;
      return fg_present_direct(fg, queue, info);
   }
   int p = fg->parity;
   bool match = fg->have_prev;
   bool plain = busy;
   if (!plain) {
      p = fg->parity = !fg->parity;
      if (!fg_record_s1(fg, fg->cmd1[slot], fg->images[index], p, match)) {
         fg->have_prev = false;
         return fg_present_direct(fg, queue, info);
      }
   }

   VkPipelineStageFlags stages[FG_MAX_WAITS];
   for (uint32_t i = 0; i < info->waitSemaphoreCount; i++)
      stages[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
   /* a plain frame's submit only turns the app's semaphores into the one we present with */
   VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                      .waitSemaphoreCount = info->waitSemaphoreCount,
                      .pWaitSemaphores = info->pWaitSemaphores,
                      .pWaitDstStageMask = stages,
                      .commandBufferCount = plain ? 0 : 1,
                      .pCommandBuffers = &fg->cmd1[slot],
                      .signalSemaphoreCount = 1,
                      .pSignalSemaphores = &fg->sem_app[slot]};
   mtx_lock(&fg->qlock);
   VkResult r = D->QueueSubmit(queue, 1, &si, plain ? VK_NULL_HANDLE : fg->fence[slot]);
   mtx_unlock(&fg->qlock);
   if (r != VK_SUCCESS) {
      FG_LOG("frame generation off: submit %d", r);
      fg->disabled = true;
      return r;
   }
   /* the next frame matches against this one's pyramid, which a plain frame did not build */
   fg->have_prev = !plain;
   fg->n_frames++;
   fg->n_plain += plain;
   if (fg->n_frames == 600) {
      FG_LOG("600 app frames, %u presented without generation (the worker was still busy)", fg->n_plain);
      fg->n_frames = fg->n_plain = 0;
   }

   mtx_lock(&fg->lock);
   fg->jq[(fg->jq_head + fg->jq_n) % FG_SLOTS] = (struct fg_job){queue, s->sc, index, slot, p, match && !plain, plain, now};
   fg->jq_n++;
   cnd_broadcast(&fg->cond);
   mtx_unlock(&fg->lock);

   if (info->pResults)
      info->pResults[0] = ret;
   return ret;
}

static void *const fg_hooks[FG_NSLOTS] = {
   [S_SUBMIT] = (void *)fg_QueueSubmit,
   [S_SUBMIT2] = (void *)fg_QueueSubmit2,
   [S_SPARSE] = (void *)fg_QueueBindSparse,
   [S_QWAIT] = (void *)fg_QueueWaitIdle,
   [S_DWAIT] = (void *)fg_DeviceWaitIdle,
   [S_CREATE_SC] = (void *)fg_CreateSwapchainKHR,
   [S_DESTROY_SC] = (void *)fg_DestroySwapchainKHR,
   [S_IMAGES] = NULL, /* called, not replaced */
   [S_ACQUIRE] = NULL,
   [S_PRESENT] = (void *)fg_QueuePresentKHR,
};

static __thread int fg_tls_busy;

/* RADV_XCLIPSE_FG_TARGET / debug.radv_xclipse_fg_target: generate only while the app runs below
 * this many frames per second (0 or unset: always) */
static unsigned
fg_target_fps(void)
{
   const char *e = getenv("RADV_XCLIPSE_FG_TARGET");
   char val[PROP_VALUE_MAX] = {0};
   if (!e || !e[0]) {
      if (__system_property_get("debug.radv_xclipse_fg_target", val) <= 0)
         return 0;
      e = val;
   }
   long v = strtol(e, NULL, 10);
   return v > 0 && v <= 1000 ? (unsigned)v : 0;
}

/* The trampolines libvulkan.so exports (apps that link vkQueuePresentKHR) call through the API
 * table's other slots: those are found by value, once the table is complete. */
static void
fg_patch_slots(struct radv_xclipse_fg *fg)
{
   if (p_atomic_cmpxchg(&fg->slots_done, 0, 1) != 0)
      return;
   /* 215 entries in Android 16's table, then more of the loader's device data */
   for (int s = 0; s < FG_NSLOTS; s++) {
      if (!fg->orig[s] || !fg_hooks[s])
         continue;
      for (int i = 1; i < 256; i++)
         if (fg->table[i] == fg->orig[s]) {
            fg->slot[s] = i;
            p_atomic_set(&fg->table[i], fg_hooks[s]);
            break;
         }
   }
   FG_LOG("frame generation hooked (present slot %d)", fg->slot[S_PRESENT]);
}

/* What vkGetDeviceProcAddr returns: the loader's api::GetDeviceProcAddr hands every name but two to
 * the table's first slot at call time, so this is where apps that load their entry points (most of
 * them) get the frame generator's. */
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
fg_GetDeviceProcAddr(VkDevice device, const char *name)
{
   struct radv_xclipse_fg *fg = fg_from_device(device);
   if (name && !strncmp(name, "vk", 2)) {
      for (int s = 0; s < FG_NSLOTS; s++) {
         if (!fg_hooks[s] || !fg->orig[s])
            continue;
         if (!strcmp(name, fg_slot_names[s]) || (s == S_SUBMIT2 && !strcmp(name, "vkQueueSubmit2KHR")))
            return fg->orig_gdpa(device, name) ? (PFN_vkVoidFunction)fg_hooks[s] : NULL;
      }
   }
   return fg->orig_gdpa(device, name);
}

/* Called from vkGetDeviceProcAddr, and from vkGetDeviceQueue2 (app_phase). The loader asks the
 * driver for its core entry points while it fills the API table, right after it has written the
 * first slot: the first moment the table can be hooked, and before the app can ask for anything. */
void
radv_xclipse_fg_install(struct radv_device *device, bool app_phase)
{
   if (!radv_device_physical(device)->xclipse_fg || fg_tls_busy)
      return;
   struct radv_xclipse_fg *fg = device->xclipse_fg;
   if (fg) {
      if (app_phase && !fg->slots_done) {
         fg_tls_busy++;
         fg_patch_slots(fg);
         fg_tls_busy--;
      }
      return;
   }
   uintptr_t data = device->vk.base._loader_data.loaderMagic;
   if (data == ICD_LOADER_MAGIC || data < 4096)
      return; /* not (yet) the Android loader's: a probe that dlopens the driver, or too early */
   void **table = (void **)data;
   if (!table[0])
      return; /* the loader has not started filling its API table */
   if (device->xclipse_fg_tries >= FG_MAX_TRIES)
      return;
   p_atomic_inc(&device->xclipse_fg_tries);
   Dl_info di;
   if (!dladdr(table[0], &di))
      return;

   fg_tls_busy++;
   fg = calloc(1, sizeof(*fg));
   if (!fg)
      goto out;
   fg->device = device;
   fg->dev = radv_device_to_handle(device);
   fg->table = table;
   fg->orig_gdpa = (PFN_vkGetDeviceProcAddr)table[0];
   unsigned target = fg_target_fps();
   fg->target_ns = target ? 1000000000ull / target : 0;
   if (target)
      FG_LOG("frame generation only below %u fps", target);
   /* the loader implements the surface: its exported entry point, from the library it is in */
   fg->pdev = radv_physical_device_to_handle(radv_device_physical(device));
   void *lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_NOLOAD);
   if (!lib && di.dli_fname)
      lib = dlopen(di.dli_fname, RTLD_NOW | RTLD_NOLOAD);
   if (lib) {
      fg->surface_caps =
         (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)dlsym(lib, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
      dlclose(lib); /* NOLOAD took a reference to a library that stays loaded */
   }
   if (!fg->surface_caps)
      FG_LOG("no vkGetPhysicalDeviceSurfaceCapabilitiesKHR: swapchains get 2 more than asked");
   for (int s = 0; s < FG_NSLOTS; s++) {
      fg->slot[s] = -1;
      fg->orig[s] = (void *)fg->orig_gdpa(fg->dev, fg_slot_names[s]);
   }
   for (int s = 0; s < FG_NSLOTS; s++)
      if (!fg->orig[s] && s != S_SUBMIT2 && s != S_SPARSE) {
         FG_LOG("frame generation off: no %s", fg_slot_names[s]);
         free(fg);
         goto out;
      }
   mtx_init(&fg->qlock, mtx_plain);
   mtx_init(&fg->lock, mtx_plain);
   cnd_init(&fg->cond);
   if (thrd_create(&fg->thread, fg_worker, fg) != thrd_success) {
      mtx_destroy(&fg->qlock);
      mtx_destroy(&fg->lock);
      cnd_destroy(&fg->cond);
      free(fg);
      goto out;
   }
   fg->thread_ok = true;
   if (thrd_create(&fg->pthread, fg_presenter, fg) == thrd_success)
      fg->pthread_ok = true;

   /* the hooks find fg through the device, so it is published before the table points at them */
   if (p_atomic_cmpxchg(&device->xclipse_fg, NULL, fg) != NULL) {
      mtx_lock(&fg->lock);
      fg->quit = true;
      cnd_broadcast(&fg->cond);
      mtx_unlock(&fg->lock);
      thrd_join(fg->thread, NULL);
      if (fg->pthread_ok)
         thrd_join(fg->pthread, NULL);
      free(fg);
      goto out;
   }
   p_atomic_set(&table[0], (void *)fg_GetDeviceProcAddr);
   FG_LOG("frame generation: vkGetDeviceProcAddr hooked");
   if (app_phase)
      fg_patch_slots(fg);
out:
   fg_tls_busy--;
}

void
radv_xclipse_fg_finish(struct radv_device *device)
{
   struct radv_xclipse_fg *fg = device->xclipse_fg;
   if (!fg)
      return;
   /* the loader still owns its table until vkDestroyDevice returns */
   p_atomic_set(&fg->table[0], (void *)fg->orig_gdpa);
   for (int s = 0; s < FG_NSLOTS; s++)
      if (fg->slot[s] >= 0 && fg_hooks[s])
         p_atomic_set(&fg->table[fg->slot[s]], fg->orig[s]);
   mtx_lock(&fg->lock);
   fg->quit = true;
   cnd_broadcast(&fg->cond);
   mtx_unlock(&fg->lock);
   if (fg->thread_ok)
      thrd_join(fg->thread, NULL);
   if (fg->pthread_ok)
      thrd_join(fg->pthread, NULL);
   fg_teardown_swapchain(fg);
   fg_free_static(fg);
   mtx_destroy(&fg->qlock);
   mtx_destroy(&fg->lock);
   cnd_destroy(&fg->cond);
   device->xclipse_fg = NULL;
   free(fg);
}

/* ---- vkGetFrameGenerationXCLIPSE: the passes and the network without the hooks ---- */

static inline struct radv_xclipse_fg *
fg_from_api(XclipseFrameGeneration generation)
{
   return (struct radv_xclipse_fg *)generation;
}

static VKAPI_ATTR void VKAPI_CALL
fg_api_destroy(XclipseFrameGeneration generation)
{
   struct radv_xclipse_fg *fg = fg_from_api(generation);
   if (!fg)
      return;
   fg_free_frames(fg);
   fg_free_static(fg);
   p_atomic_dec(&fg->device->xclipse_fg_users);
   free(fg);
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_api_create(VkDevice _device, const XclipseFrameGenerationCreateInfo *info, XclipseFrameGeneration *out)
{
   VK_FROM_HANDLE(radv_device, device, _device);
   bool swap_rb;
   *out = NULL;
   if (fg_unorm(info->format, &swap_rb) == VK_FORMAT_UNDEFINED)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   const uint32_t max_dim = radv_device_physical(device)->vk.properties.maxImageDimension2D;
   if (!info->width || !info->height || info->width > max_dim || info->height > max_dim)
      return VK_ERROR_INITIALIZATION_FAILED;

   struct radv_xclipse_fg *fg = calloc(1, sizeof(*fg));
   if (!fg)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   fg->device = device;
   fg->dev = _device;
   /* the hooks (debug.radv_xclipse_fg) leave the frames to the app from here on */
   p_atomic_inc(&device->xclipse_fg_users);

   VkResult result = VK_SUCCESS;
   if (!fg_init_passes(fg))
      result = VK_ERROR_FEATURE_NOT_PRESENT;
   else if (!fg_setup_frames(fg, info->format, (VkExtent2D){info->width, info->height}))
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (result != VK_SUCCESS) {
      fg_api_destroy((XclipseFrameGeneration)fg);
      return result;
   }
   *out = (XclipseFrameGeneration)fg;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_api_record_input(XclipseFrameGeneration generation, VkCommandBuffer cmd, VkImage image, VkImageLayout layout,
                    VkBool32 *pair)
{
   struct radv_xclipse_fg *fg = fg_from_api(generation);
   const bool match = fg->have_prev;
   fg->parity = !fg->parity;
   fg_cmd_s1(fg, cmd, image, layout, fg->parity, match);
   fg->have_prev = true;
   fg->pair = match ? FG_PAIR_RECORDED : FG_NO_PAIR;
   *pair = match;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_api_run_network(XclipseFrameGeneration generation)
{
   struct radv_xclipse_fg *fg = fg_from_api(generation);
   if (fg->pair != FG_PAIR_RECORDED)
      return VK_ERROR_VALIDATION_FAILED_EXT;
   int r = fg->EnnExecuteModel(fg->model);
   if (r) {
      FG_LOG("EnnExecuteModel %d", r);
      fg->pair = FG_NO_PAIR;
      return VK_ERROR_UNKNOWN;
   }
   fg->pair = FG_PAIR_READY;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_api_record_output(XclipseFrameGeneration generation, VkCommandBuffer cmd, VkImage image, VkImageLayout layout)
{
   struct radv_xclipse_fg *fg = fg_from_api(generation);
   if (fg->pair != FG_PAIR_READY)
      return VK_ERROR_VALIDATION_FAILED_EXT;
   fg_cmd_s2(fg, cmd, image, layout, fg->parity);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
fg_api_reset(XclipseFrameGeneration generation)
{
   struct radv_xclipse_fg *fg = fg_from_api(generation);
   fg->have_prev = false;
   fg->pair = FG_NO_PAIR;
}

static VKAPI_ATTR VkResult VKAPI_CALL
fg_api_get(VkDevice device, uint32_t version, XclipseFrameGenerationFunctions *f)
{
   (void)device;
   if (version != XCLIPSE_FRAME_GENERATION_VERSION)
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   *f = (XclipseFrameGenerationFunctions){
      .create = fg_api_create,
      .destroy = fg_api_destroy,
      .recordInput = fg_api_record_input,
      .runNetwork = fg_api_run_network,
      .recordOutput = fg_api_record_output,
      .reset = fg_api_reset,
   };
   return VK_SUCCESS;
}

PFN_vkVoidFunction
radv_xclipse_fg_proc_addr(struct radv_device *device, const char *name)
{
   if (!name || strcmp(name, VK_GET_FRAME_GENERATION_XCLIPSE_NAME) ||
       radv_device_physical(device)->info.xclipse_model == AC_XCLIPSE_NONE)
      return NULL;
   return (PFN_vkVoidFunction)fg_api_get;
}

#endif
