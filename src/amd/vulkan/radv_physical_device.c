/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include <fcntl.h>
#include <strings.h>
#include "ac_xclipse_log.h"
#include <unistd.h>
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/os_misc.h"
#include "vulkan/vulkan_core.h"

#ifdef MAJOR_IN_SYSMACROS
#include <sys/sysmacros.h>
#endif

#include "vk_drm_syncobj.h"
#include "vk_log.h"
#include "vk_shader_module.h"

#include "tools/radv_debug.h"
#include "util/disk_cache.h"
#include "util/hex.h"
#include "util/u_debug.h"
#include "radv_android.h"
#include "radv_device.h"
#include "radv_entrypoints.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_pipeline_rt.h"
#include "radv_video.h"
#include "radv_wsi.h"

#ifdef _WIN32
typedef void *drmDevicePtr;
#else
#include "drm-uapi/amdgpu_drm.h"
#include "util/os_drm.h"
#include "winsys/amdgpu/radv_amdgpu_winsys_public.h"
#include "radv_xclipse_swap.h"
#endif
#include "git_sha1.h"

#if AMD_LLVM_AVAILABLE
#include <llvm-c/TargetMachine.h>
#endif

#ifdef _WIN32
#define RADV_SUPPORT_CALIBRATED_TIMESTAMPS 0
#else
#define RADV_SUPPORT_CALIBRATED_TIMESTAMPS 1
#endif

#if DETECT_OS_ANDROID
#include <sys/system_properties.h>
#include <android/log.h>
#include <dlfcn.h>
#endif

/* Xclipse flags: env var, or `setprop debug.<prop> 1` for GUI emulators that cannot set our
 * environment. `prop` omits the "debug." prefix. True if either is non-empty and not "0".
 * Keep `prop` <= 25 chars: "debug." + prop must fit PROP_NAME_MAX (32) or the lookup silently
 * fails. */
static bool
radv_xclipse_flag(const char *env, const char *prop)
{
   const char *e = getenv(env);
   if (e && e[0] && e[0] != '0')
      return true;
#if DETECT_OS_ANDROID
   char full[PROP_NAME_MAX], val[PROP_VALUE_MAX] = {0};
   snprintf(full, sizeof(full), "debug.%s", prop);
   int n = __system_property_get(full, val);
   if (n > 0 && val[0] && val[0] != '0')
      return true;
#else
   (void)prop;
#endif
   return false;
}

/* For default-on Xclipse features: true only if the env var or debug.<prop> is set to "0". */
static bool
radv_xclipse_flag_off(const char *env, const char *prop)
{
   const char *e = getenv(env);
   if (e && e[0])
      return e[0] == '0';
#if DETECT_OS_ANDROID
   char full[PROP_NAME_MAX], val[PROP_VALUE_MAX] = {0};
   snprintf(full, sizeof(full), "debug.%s", prop);
   if (__system_property_get(full, val) > 0 && val[0])
      return val[0] == '0';
#else
   (void)prop;
#endif
   return false;
}

/* Allocatable system memory from /proc/meminfo MemAvailable; 0 if unavailable (callers must treat
 * 0 as "don't clamp"). Queried per frame, possibly from a thread the GPU waits on: raw
 * open/read/close, no stdio or malloc, cached ~500ms. */
static uint64_t
radv_xclipse_mem_available_bytes(void)
{
   static uint64_t cached_bytes;
   static int64_t cached_at;

   const int64_t now = os_time_get_nano();
   const int64_t age = now - cached_at;
   if (cached_at && age >= 0 && age < 500000000ll)
      return cached_bytes;

   uint64_t out = 0;
   int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
   if (fd >= 0) {
      char buf[2048];
      ssize_t n = read(fd, buf, sizeof(buf) - 1);
      close(fd);
      if (n > 0) {
         buf[n] = '\0';
         const char *p = strstr(buf, "MemAvailable:");
         if (p) {
            p += strlen("MemAvailable:");
            out = (uint64_t)strtoull(p, NULL, 10) * 1024ull; /* the field is in kB */
         }
      }
   }

   cached_bytes = out;
   cached_at = now;
   return out;
}

static bool
radv_perf_query_supported(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   /* SQTT / SPM interfere with the register states for perf counters. */
   return pdev->info.gfx_level >= GFX10_3 && pdev->info.gfx_level <= GFX12 &&
          !(instance->vk.trace_mode & RADV_TRACE_MODE_RGP);
}

static bool
radv_taskmesh_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   if (RADV_DEBUG(instance, NO_MESH_SHADER) || !ac_xclipse_mesh_shaders(&pdev->info))
      return false;

   return pdev->use_ngg && !pdev->use_llvm && pdev->info.gfx_level >= GFX10_3 && radv_compute_queue_enabled(pdev);
}

bool
radv_spm_trace_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   return (instance->vk.trace_mode & RADV_TRACE_MODE_RGP) &&
          debug_get_bool_option("RADV_THREAD_TRACE_CACHE_COUNTERS", pdev->info.gfx_level >= GFX10);
}

bool
radv_tmz_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   /* TODO: Fix GFX/SDMA rings hang on GFX9 APUs. */
   const bool radv_supports_tmz = pdev->info.gfx_level >= GFX10 || pdev->info.family == CHIP_VEGA10;

   return pdev->info.has_tmz_support && radv_supports_tmz && !(RADV_DEBUG(instance, NO_TMZ));
}

bool
radv_sparse_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   if (instance->queue_disable_flags & RADV_QUEUE_DISABLE_SPARSE)
      return false;

   return pdev->info.has_sparse || (instance->experimental_flags & RADV_EXPERIMENTAL_SPARSE);
}

bool
radv_transfer_queue_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   /* Check if the GPU has SDMA support and transfer queues are allowed. The queue
    * is exposed when the experimental flag is set or when a per-application drirc
    * profile opts in (radv_enable_transfer_queue). */
   if (pdev->info.sdma_ip_version == SDMA_UNKNOWN || !pdev->info.ip[AMD_IP_SDMA].num_queues ||
       (!(instance->experimental_flags & RADV_EXPERIMENTAL_TRANSFER_QUEUE) &&
        !pdev->drirc.performance.enable_transfer_queue))
      return false;

   if (!radv_compute_queue_enabled(pdev))
      return false;

   return pdev->info.gfx_level >= GFX7 && !(instance->queue_disable_flags & RADV_QUEUE_DISABLE_TRANSFER);
}

static bool
radv_video_decode_queue_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   return pdev->video_decode_enabled && pdev->info.ip[pdev->vid_decode_ip].num_queues > 0 &&
          !(instance->queue_disable_flags & RADV_QUEUE_DISABLE_VIDEO_DEC);
}

static bool
radv_video_encode_queue_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   return pdev->video_encode_enabled && pdev->info.ip[AMD_IP_VCN_ENC].num_queues > 0 &&
          !(instance->queue_disable_flags & RADV_QUEUE_DISABLE_VIDEO_ENC);
}

bool
radv_compute_queue_enabled(const struct radv_physical_device *pdev)
{
   /* Compute queues may hang on GFX6, need further investigation before enabling them. */
   if (pdev->info.gfx_level == GFX6)
      return false;

   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   return pdev->info.ip[AMD_IP_COMPUTE].num_queues > 0 &&
          (!(instance->queue_disable_flags & RADV_QUEUE_DISABLE_COMPUTE) || !pdev->info.has_graphics);
}

bool
radv_graphics_queue_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   return pdev->info.ip[AMD_IP_GFX].num_queues > 0 && !(instance->queue_disable_flags & RADV_QUEUE_DISABLE_GENERAL);
}

static bool
radv_vrs_attachment_enabled(const struct radv_physical_device *pdev)
{
   return pdev->info.gfx_level >= GFX11 || pdev->use_hiz;
}

static bool
radv_calibrated_timestamps_enabled(const struct radv_physical_device *pdev)
{
   return RADV_SUPPORT_CALIBRATED_TIMESTAMPS && !(pdev->info.family == CHIP_RAVEN || pdev->info.family == CHIP_RAVEN2);
}

static bool
radv_filter_minmax_enabled(const struct radv_physical_device *pdev)
{
   /* Tahiti and Verde only: reduction mode is unsupported due to a bug
    * (it might work sometimes, but that's not enough)
    */
   return !(pdev->info.family == CHIP_TAHITI || pdev->info.family == CHIP_VERDE);
}

/* Xclipse 530: the kernel maps every BO write-combined (the SoC is not dma-coherent) and the CPU
 * faults (SIGBUS) on any atomic or exclusive access to such memory, with our driver and the
 * vendor's (probe/gfx/mapatom on the A55). Apps that place guest memory in a mapped BO through
 * placed maps (BOTWRecompAndroid, radv-xclipse#29) crash on their first lock; the vendor driver
 * lacks the extension, so they copy through the CPU instead. Hide it there too, unless
 * RADV_XCLIPSE_PLACED_MAPS=1 / debug.radv_xclipse_placed_maps 1. */
static bool
radv_map_memory_placed_enabled(const struct radv_physical_device *pdev)
{
   if (pdev->info.xclipse_model == AC_XCLIPSE_530)
      return radv_xclipse_flag("RADV_XCLIPSE_PLACED_MAPS", "radv_xclipse_placed_maps");
   return true;
}

static bool
radv_cooperative_matrix_enabled(const struct radv_physical_device *pdev)
{
   /* Xclipse: the shader core decodes GFX11 WMMA, but the 920 returned zeros (10-27). Opt-in with
    * RADV_XCLIPSE_COOPMAT=1 / debug.radv_xclipse_coopmat 1 until a chip passes probe/gfx/coopmat. */
   if (pdev->info.gfx11_shader_core && pdev->info.gfx_level < GFX11)
      return !pdev->use_llvm && radv_xclipse_flag("RADV_XCLIPSE_COOPMAT", "radv_xclipse_coopmat");
   return pdev->info.gfx_level >= GFX11 && !pdev->use_llvm;
}

static bool
radv_cooperative_matrix2_nv_enabled(const struct radv_physical_device *pdev)
{
   if (!radv_cooperative_matrix_enabled(pdev))
      return false;

   return pdev->drirc.features.cooperative_matrix2_nv;
}

static bool
radv_bfloat16_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   if (pdev->info.gfx_level < GFX11)
      return false;

   /* GFX11-11.5 has precision issues. */
   return (instance->experimental_flags & RADV_EXPERIMENTAL_BFLOAT16) || pdev->info.gfx_level >= GFX12;
}

static bool
radv_shader_fp16_enabled(const struct radv_physical_device *pdev)
{
   /* GFX8 supports fp16, but not double rate packed math.  We don't enable
    * that by default because it can sometimes hurt perf.
    */
   return pdev->info.compiler_info.has_packed_math_16bit ||
          (pdev->info.gfx_level == GFX8 && pdev->drirc.features.enable_float16_gfx8);
}

bool
radv_host_image_copy_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   /* TODO: HIC is supported on GFX10 but the recent addrlib bump introduced few regressions that
    * should be fixed soon, it's also still missing AVX for some formats. Let's not enable it by
    * default for now.
    */
   return pdev->info.gfx_level >= GFX10_3 ||
          (pdev->info.gfx_level == GFX10 && (instance->experimental_flags & RADV_EXPERIMENTAL_HIC));
}

static bool
radv_split_barrier_enabled(const struct radv_physical_device *pdev)
{
   return pdev->info.gfx_level >= GFX12 && !pdev->use_llvm;
}

static bool
radv_compression_control_enabled(const struct radv_physical_device *pdev)
{
   /* Not useful on GFX12. */
   return pdev->info.gfx_level < GFX12;
}

bool
radv_is_rt_wave64_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   return instance->perftest_flags & RADV_PERFTEST_RT_WAVE_64 || pdev->drirc.debug.rt_wave64;
}

bool
radv_enable_rt(const struct radv_physical_device *pdev)
{
   if (!pdev->info.compiler_info.has_image_bvh_intersect_ray && !radv_emulate_rt(pdev))
      return false;

   if (pdev->use_llvm)
      return false;

   return true;
}

bool
radv_emulate_rt(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   if (instance->experimental_flags & RADV_EXPERIMENTAL_EMULATE_RT)
      return true;

   /* Do not force emulated RT on GPUs that have native support. */
   return !pdev->info.compiler_info.has_image_bvh_intersect_ray && pdev->drirc.features.emulate_rt;
}

bool
radv_use_bvh8(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   return pdev->info.gfx_level >= GFX12 && !radv_emulate_rt(pdev) && !(RADV_DEBUG(instance, BVH4));
}

/* The ray hardware of the Xclipse 950 and 960 is AMD's RT IP 3.0. It never hits the children of a box32 node, and
 * node type 4 isn't box16 but a high precision box node (HP64): 64 bytes for 4 children, which have to be
 * next to each other in memory. Leaf nodes are the same as before. image_bvh64_intersect_ray doesn't do
 * anything either, image_bvh_dual_intersect_ray replaces it. (probe/gfx/rt/bvh3probe)
 * The 960 gives the same results for all of that, but can also test a pair of these nodes with 8 children at once
 * (image_bvh8_intersect_ray), see xclipse_bvh_hp64_wide.
 */
bool
radv_use_bvh_hp64(const struct radv_physical_device *pdev)
{
   return (pdev->info.xclipse_model == AC_XCLIPSE_950 || pdev->info.xclipse_model == AC_XCLIPSE_960) &&
          !radv_emulate_rt(pdev);
}

bool
radv_is_dcc_disabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   /* Xclipse: off unless RADV_XCLIPSE_DCC. It was disabled for black sampled render targets in Dark
    * Souls, which turned out to be occlusion queries; the vendor driver compresses its render
    * targets on the 530 (DCC_ENABLE, 128B independent blocks), which is most of why the same draws
    * and clears cost it a half to a quarter of the GPU time. */
   return RADV_DEBUG(instance, NO_DCC) || (pdev->info.gfx11_shader_core && !pdev->xclipse_dcc) ||
          pdev->drirc.debug.disable_dcc;
}

static bool
radv_device_coherent_memory_enabled(const struct radv_physical_device *pdev)
{
   return pdev->info.has_l2_uncached &&
          (!pdev->info.has_out_of_order_uncached_l2 || pdev->drirc.features.device_coherent_memory);
}

static void
parse_hex(char *out, const char *in, unsigned length)
{
   for (unsigned i = 0; i < length; ++i)
      out[i] = 0;

   for (unsigned i = 0; i < 2 * length; ++i) {
      unsigned v = in[i] <= '9' ? in[i] - '0' : (in[i] >= 'a' ? (in[i] - 'a' + 10) : (in[i] - 'A' + 10));
      out[i / 2] |= v << (4 * (1 - i % 2));
   }
}

#if DETECT_OS_ANDROID
extern char **environ;

struct radv_xclipse_knob_list {
   char *items[256];
   unsigned count;
};

static bool radv_xclipse_knob_is_diagnostic(const char *entry);

static void
radv_xclipse_knob_prop_value(void *cookie, const char *name, const char *value, uint32_t serial)
{
   struct radv_xclipse_knob_list *l = cookie;
   (void)serial;
   if (strncmp(name, "debug.radv", 10) || !value[0] || l->count >= ARRAY_SIZE(l->items) ||
       radv_xclipse_knob_is_diagnostic(name))
      return;
   size_t n = strlen(name) + strlen(value) + 2;
   char *s = malloc(n);
   if (!s)
      return;
   snprintf(s, n, "%s=%s", name, value);
   l->items[l->count++] = s;
}

static void
radv_xclipse_knob_prop(const prop_info *pi, void *cookie)
{
   __system_property_read_callback(pi, radv_xclipse_knob_prop_value, cookie);
}

/* Knobs that only log or manage memory are excluded, so setting them does not invalidate every cached shader.
 * Matched exactly on the name ("NAME=value" for env). */
static bool
radv_xclipse_knob_is_diagnostic(const char *entry)
{
   static const char *const diag[] = {
      "RADV_XCLIPSE_LOG",     "debug.radv_xclipse_log",
      "RADV_XCLIPSE_PERF",    "debug.radv_xclipse_perf",
      "RADV_XCLIPSE_PERF_MS", "debug.radv_xclipse_perf_ms",
      "RADV_XCLIPSE_MEMSTAT", "RADV_XCLIPSE_SWAP_DIR",
   };
   const size_t len = strcspn(entry, "=");
   for (unsigned i = 0; i < ARRAY_SIZE(diag); i++) {
      if (strlen(diag[i]) == len && !strncmp(entry, diag[i], len))
         return true;
   }
   return false;
}

static int
radv_xclipse_knob_cmp(const void *a, const void *b)
{
   return strcmp(*(char *const *)a, *(char *const *)b);
}

/* Fold every live RADV knob into the cache UUID (disk cache directory and pipelineCacheUUID).
 * debug.radv_* properties and RADV_* / ACO_* / AMD_* / NIR_* env can change codegen without
 * changing the build. Empty env vars count (some sites test getenv() != NULL); empty properties
 * don't. Sorted, so enumeration order does not matter. */
static void
radv_xclipse_hash_knobs(blake3_hasher *ctx)
{
   struct radv_xclipse_knob_list l = {0};
   for (char **e = environ; e && *e; e++) {
      if ((!strncmp(*e, "RADV_", 5) || !strncmp(*e, "ACO_", 4) || !strncmp(*e, "AMD_", 4) ||
           !strncmp(*e, "NIR_", 4)) &&
          l.count < ARRAY_SIZE(l.items) && !radv_xclipse_knob_is_diagnostic(*e)) {
         char *s = strdup(*e);
         if (s)
            l.items[l.count++] = s;
      }
   }
   __system_property_foreach(radv_xclipse_knob_prop, &l);
   qsort(l.items, l.count, sizeof(l.items[0]), radv_xclipse_knob_cmp);
   for (unsigned i = 0; i < l.count; i++)
      _mesa_blake3_update(ctx, l.items[i], strlen(l.items[i]) + 1);
   AC_XCLIPSE_LOGP(ANDROID_LOG_INFO, "RADV_ARM", "[ARM] cache_uuid folds %u knob(s)%s", l.count,
                       l.count ? "" : " -- none set, UUID = build-id only");
   for (unsigned i = 0; i < l.count; i++)
      free(l.items[i]);
}

/* Android disk shader cache. Upstream disables it on Android and apps have no HOME, so the builtin
 * BCn decoders recompiled every launch (0.5-0.8 s on the recording thread).
 * Directory: $TMPDIR, else the directory our .so was loaded from. Only /data/ paths (never FUSE
 * external storage: cache reads run on the compiling thread). Writes use the cache's own thread,
 * without fsync. MESA_SHADER_CACHE_DISABLE still turns it off. */
static void
radv_xclipse_android_disk_cache(const struct radv_physical_device *pdev)
{
   if (pdev->info.pci_id != 0x73a0)
      return;

   char dir[512] = {0};
   const char *how = "no writable app-private dir, cache stays off";
   const char *t = getenv("TMPDIR");
   if (t && !strncmp(t, "/data/", 6) && access(t, W_OK) == 0) {
      snprintf(dir, sizeof(dir), "%s", t);
      how = "TMPDIR";
   } else {
      Dl_info info;
      if (dladdr(radv_xclipse_android_disk_cache, &info) && info.dli_fname &&
          !strncmp(info.dli_fname, "/data/", 6)) {
         snprintf(dir, sizeof(dir), "%s", info.dli_fname);
         char *slash = strrchr(dir, '/');
         if (slash)
            *slash = '\0';
         if (access(dir, W_OK) == 0)
            how = "driver dir";
         else
            dir[0] = '\0';
      }
   }

   /* A driver installed read-only (system, or inside an APK's lib dir): fall back to the app's own
    * cache dir, named after the package in cmdline. Skipped for Wine processes, whose cmdline is a
    * Windows path or an .exe name. */
   if (!dir[0]) {
      char pkg[256] = {0};
      FILE *f = fopen("/proc/self/cmdline", "re");
      if (f) {
         if (!fgets(pkg, sizeof(pkg), f))
            pkg[0] = '\0';
         fclose(f);
      }
      char *colon = strchr(pkg, ':');
      if (colon)
         *colon = '\0';
      size_t len = strlen(pkg);
      if (len && strchr(pkg, '.') && !strchr(pkg, '/') && !strchr(pkg, '\\') &&
          !(len > 4 && !strcasecmp(pkg + len - 4, ".exe"))) {
         snprintf(dir, sizeof(dir), "/data/data/%s/cache", pkg);
         if (access(dir, W_OK) == 0)
            how = "app cache dir";
         else
            dir[0] = '\0';
      }
   }

   disk_cache_set_default_dir(dir[0] ? dir : NULL);
   AC_XCLIPSE_LOGP(ANDROID_LOG_INFO, "RADV_ARM", "[ARM] diskcache dir=%s (%s)", dir[0] ? dir : "NONE", how);
}
#endif

static int
radv_device_get_cache_uuid(struct radv_physical_device *pdev, void *uuid)
{
   blake3_hasher ctx;
   unsigned char blake3[BLAKE3_KEY_LEN];

   memset(uuid, 0, VK_UUID_SIZE);
   _mesa_blake3_init(&ctx);

#ifdef RADV_BUILD_ID_OVERRIDE
   {
      unsigned size = strlen(RADV_BUILD_ID_OVERRIDE) / 2;
      char *data = alloca(size);
      parse_hex(data, RADV_BUILD_ID_OVERRIDE, size);
      _mesa_blake3_update(&ctx, data, size);
   }
#else
   if (!disk_cache_get_function_identifier(radv_device_get_cache_uuid, &ctx))
      return -1;
#endif

#if DETECT_OS_ANDROID
   if (pdev->info.pci_id == 0x73a0)
      radv_xclipse_hash_knobs(&ctx);
#endif

#if AMD_LLVM_AVAILABLE
   if (pdev->use_llvm && !disk_cache_get_function_identifier(LLVMInitializeAMDGPUTargetInfo, &ctx))
      return -1;
#endif

   _mesa_blake3_final(&ctx, blake3);

   memcpy(uuid, blake3, VK_UUID_SIZE);
   return 0;
}

static void
radv_get_driver_uuid(void *uuid)
{
   ac_compute_driver_uuid(uuid, VK_UUID_SIZE);
}

static void
radv_get_device_uuid(const struct radeon_info *gpu_info, void *uuid)
{
   ac_compute_device_uuid(gpu_info, uuid, VK_UUID_SIZE);
}

static void
radv_get_optimal_tiling_layout_uuid(struct radv_physical_device *pdev, void *uuid)
{
   unsigned char blake3[BLAKE3_KEY_LEN];
   uint8_t cache_uuid[VK_UUID_SIZE];
   blake3_hasher ctx;

   radv_device_get_cache_uuid(pdev, cache_uuid);

   /* The block memcpy optimization in addrlib is chip-specific. */
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, cache_uuid, sizeof(cache_uuid));
   _mesa_blake3_update(&ctx, &pdev->info.family, sizeof(pdev->info.family));
   _mesa_blake3_final(&ctx, blake3);

   memcpy(uuid, blake3, VK_UUID_SIZE);
}

static void
radv_physical_device_init_queue_table(struct radv_physical_device *pdev)
{
   int idx = 0;

   for (unsigned i = 0; i < RADV_MAX_QUEUE_FAMILIES; i++)
      pdev->vk_queue_to_radv[i] = RADV_MAX_QUEUE_FAMILIES + 1;

   if (radv_graphics_queue_enabled(pdev)) {
      pdev->vk_queue_to_radv[idx] = RADV_QUEUE_GENERAL;
      idx++;
   }

   if (radv_compute_queue_enabled(pdev)) {
      pdev->vk_queue_to_radv[idx] = RADV_QUEUE_COMPUTE;
      idx++;
   }

   if (radv_video_decode_queue_enabled(pdev)) {
      pdev->vk_queue_to_radv[idx] = RADV_QUEUE_VIDEO_DEC;
      idx++;
   }

   if (radv_transfer_queue_enabled(pdev)) {
      pdev->vk_queue_to_radv[idx] = RADV_QUEUE_TRANSFER;
      idx++;
   }

   if (radv_video_encode_queue_enabled(pdev)) {
      pdev->vk_queue_to_radv[idx] = RADV_QUEUE_VIDEO_ENC;
      idx++;
   }

   if (radv_dedicated_sparse_queue_enabled(pdev)) {
      pdev->vk_queue_to_radv[idx] = RADV_QUEUE_SPARSE;
      idx++;
   }

   pdev->num_queues = idx;
}

enum radv_heap {
   RADV_HEAP_VRAM = 1 << 0,
   RADV_HEAP_GTT = 1 << 1,
   RADV_HEAP_VRAM_VIS = 1 << 2,
   RADV_HEAP_MAX = 1 << 3,
};

static uint64_t
radv_get_adjusted_vram_size(struct radv_physical_device *pdev)
{
   int ov = pdev->drirc.misc.override_vram_size;
   if (ov >= 0)
      return MIN2((uint64_t)pdev->info.vram_size_kb * 1024, (uint64_t)ov << 20);
   return (uint64_t)pdev->info.vram_size_kb * 1024;
}

static uint64_t
radv_get_visible_vram_size(struct radv_physical_device *pdev)
{
   return MIN2(radv_get_adjusted_vram_size(pdev), (uint64_t)pdev->info.vram_vis_size_kb * 1024);
}

static uint64_t
radv_get_vram_size(struct radv_physical_device *pdev)
{
   uint64_t total_size = radv_get_adjusted_vram_size(pdev);
   return total_size - MIN2(total_size, (uint64_t)pdev->info.vram_vis_size_kb * 1024);
}

/* PAL-parity heap topology. The vendor exposes two DEVICE_LOCAL heaps on this zero-VRAM chip:
 * 8192 MB and a synthesized 64 MB one. Types on the second heap allocate identically to their
 * heap-0 twins (same GEM_CREATE and VA maps), its size is not enforced, and PAL never steers
 * memory there, so it only changes what apps see. The big heap keeps its full size; the new types
 * are appended so no type index moves. The synthesized heap reports a 60 MB budget and no usage.
 * Default on for 0x73a0. RADV_XCLIPSE_PAL_HEAPS=0 / debug.radv_xclipse_pal_heaps 0 restores the
 * single heap. Both arms log [ARM]. */
static bool
radv_xclipse_pal_heaps(const struct radv_physical_device *pdev)
{
   if (pdev->info.pci_id != 0x73a0)
      return false;

   const char *src = "default";
   int v = 1;
   const char *e = getenv("RADV_XCLIPSE_PAL_HEAPS");
   if (e) {
      v = atoi(e);
      src = "env";
   }
#ifdef __ANDROID__
   else {
      char pbuf[PROP_VALUE_MAX] = {0};
      if (__system_property_get("debug.radv_xclipse_pal_heaps", pbuf) > 0 && pbuf[0]) {
         v = atoi(pbuf);
         src = "prop";
      }
   }
   AC_XCLIPSE_LOGP(ANDROID_LOG_INFO, "RADV_ARM", "[ARM] pal_heaps=%d (%s) -- %s", v, src,
                       v ? "8192MB heap + synthesized 64MB heap, like PAL" : "single heap (v193 layout)");
#endif
   return v != 0;
}

static void
radv_physical_device_init_mem_types(struct radv_physical_device *pdev)
{
   uint64_t visible_vram_size = radv_get_visible_vram_size(pdev);
   uint64_t vram_size = radv_get_vram_size(pdev);
   uint64_t gtt_size = (uint64_t)pdev->info.gart_size_kb * 1024;
   int vram_index = -1, visible_vram_index = -1, gart_index = -1;

   pdev->memory_properties.memoryHeapCount = 0;
   pdev->heaps = 0;
   pdev->xclipse_pal_heap_index = -1;

   if (!pdev->info.has_dedicated_vram) {
      const uint64_t total_size = gtt_size + visible_vram_size;

      if (pdev->drirc.performance.enable_unified_heap_on_apu) {
         /* Some applications seem better when the driver exposes only one heap of VRAM on APUs. */
         visible_vram_size = total_size;
         gtt_size = 0;
      } else {
         /* On APUs, the carveout is usually too small for games that request a minimum VRAM size
          * greater than it. To workaround this, we compute the total available memory size (GTT +
          * visible VRAM size) and report 2/3 as VRAM and 1/3 as GTT.
          */
         visible_vram_size = align64((total_size * 2) / 3, pdev->info.gart_page_size);
         gtt_size = total_size - visible_vram_size;
      }

      vram_size = 0;
   } else {
      if (pdev->info.all_vram_visible && pdev->drirc.debug.hide_rebar_on_dgpu) {
         const uint32_t carveout_size = 256 * 1024 * 1024; /* 256 MiB for virtual carveout */

         vram_size = visible_vram_size - carveout_size;
         visible_vram_size = carveout_size;
      }
   }

   /* Only get a VRAM heap if it is significant, not if it is a 16 MiB
    * remainder above visible VRAM. */
   if (vram_size > 0 && vram_size * 9 >= visible_vram_size) {
      vram_index = pdev->memory_properties.memoryHeapCount++;
      pdev->heaps |= RADV_HEAP_VRAM;
      pdev->memory_properties.memoryHeaps[vram_index] = (VkMemoryHeap){
         .size = vram_size,
         .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
      };
   }

   if (gtt_size > 0) {
      gart_index = pdev->memory_properties.memoryHeapCount++;
      pdev->heaps |= RADV_HEAP_GTT;
      /* On SoC amdgpu forks with no VRAM (e.g. Samsung Xclipse 920) the only heap is GTT. Mark it
       * DEVICE_LOCAL so apps see a usable local heap; BO placement stays RADEON_DOMAIN_GTT.
       * Tests visible_vram_size: visible_vram_index is not set yet here.
       */
      const VkMemoryHeapFlags gtt_heap_flags =
         (vram_index < 0 && visible_vram_size == 0) ? VK_MEMORY_HEAP_DEVICE_LOCAL_BIT : 0;
      pdev->memory_properties.memoryHeaps[gart_index] = (VkMemoryHeap){
         .size = gtt_size,
         .flags = gtt_heap_flags,
      };
   }

   if (visible_vram_size) {
      visible_vram_index = pdev->memory_properties.memoryHeapCount++;
      pdev->heaps |= RADV_HEAP_VRAM_VIS;
      pdev->memory_properties.memoryHeaps[visible_vram_index] = (VkMemoryHeap){
         .size = visible_vram_size,
         .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
      };
   }

   unsigned type_count = 0;

   if (vram_index >= 0 || visible_vram_index >= 0) {
      pdev->memory_domains[type_count] = RADEON_DOMAIN_VRAM;
      pdev->memory_flags[type_count] = RADEON_FLAG_NO_CPU_ACCESS;
      pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
         .heapIndex = vram_index >= 0 ? vram_index : visible_vram_index,
      };

      pdev->memory_domains[type_count] = RADEON_DOMAIN_VRAM;
      pdev->memory_flags[type_count] = RADEON_FLAG_NO_CPU_ACCESS | RADEON_FLAG_32BIT;
      pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
         .heapIndex = vram_index >= 0 ? vram_index : visible_vram_index,
      };
   }

   if (gart_index >= 0) {
      pdev->memory_domains[type_count] = RADEON_DOMAIN_GTT;
      pdev->memory_flags[type_count] = RADEON_FLAG_GTT_WC | RADEON_FLAG_CPU_ACCESS;
      pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .heapIndex = gart_index,
      };
   }
   if (visible_vram_index >= 0) {
      pdev->memory_domains[type_count] = RADEON_DOMAIN_VRAM;
      pdev->memory_flags[type_count] = RADEON_FLAG_CPU_ACCESS;
      pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .heapIndex = visible_vram_index,
      };

      pdev->memory_domains[type_count] = RADEON_DOMAIN_VRAM;
      pdev->memory_flags[type_count] = RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_32BIT;
      pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .heapIndex = visible_vram_index,
      };
   }

   if (gart_index >= 0) {
      pdev->memory_domains[type_count] = RADEON_DOMAIN_GTT;
      pdev->memory_flags[type_count] = RADEON_FLAG_CPU_ACCESS;
      pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
         .heapIndex = gart_index,
      };

      pdev->memory_domains[type_count] = RADEON_DOMAIN_GTT;
      pdev->memory_flags[type_count] = RADEON_FLAG_CPU_ACCESS | RADEON_FLAG_32BIT;
      pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
         .heapIndex = gart_index,
      };

      /* DEVICE_LOCAL-only type (no HOST_VISIBLE). With vram_size_kb == 0 RADV only advertised
       * host-visible types; the vendor advertises device-local-only ones too, and allocators like
       * DXVK use them for memory that never needs CPU mapping. Appended so existing type indices
       * don't move. Only on a DEVICE_LOCAL GTT heap (not in the two-heap APU layout). */
      if (pdev->info.gfx11_shader_core &&
          (pdev->memory_properties.memoryHeaps[gart_index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
         pdev->memory_domains[type_count] = RADEON_DOMAIN_GTT;
         pdev->memory_flags[type_count] = RADEON_FLAG_NO_CPU_ACCESS;
         pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
            .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            .heapIndex = gart_index,
         };
      }
   }
   /* If the only heap is the GTT heap relabeled DEVICE_LOCAL above, propagate the bit to its types:
    * UMA apps need a DEVICE_LOCAL | HOST_VISIBLE type (Winlator aborts without one), and the vendor
    * marks every type DEVICE_LOCAL. Placement stays GTT. */
   if (gart_index >= 0 &&
       (pdev->memory_properties.memoryHeaps[gart_index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
      for (unsigned i = 0; i < type_count; i++) {
         if (pdev->memory_properties.memoryTypes[i].heapIndex == (uint32_t)gart_index)
            pdev->memory_properties.memoryTypes[i].propertyFlags |= VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
      }
   }

   pdev->memory_properties.memoryTypeCount = type_count;

   if (radv_tmz_enabled(pdev)) {
      if (vram_index >= 0 || visible_vram_index >= 0) {
         pdev->memory_domains[type_count] = RADEON_DOMAIN_VRAM;
         pdev->memory_flags[type_count] = RADEON_FLAG_ENCRYPTED | RADEON_FLAG_NO_CPU_ACCESS;
         pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
            .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT,
            .heapIndex = vram_index >= 0 ? vram_index : visible_vram_index,
         };

         pdev->memory_domains[type_count] = RADEON_DOMAIN_VRAM;
         pdev->memory_flags[type_count] = RADEON_FLAG_ENCRYPTED | RADEON_FLAG_NO_CPU_ACCESS | RADEON_FLAG_32BIT;
         pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
            .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT,
            .heapIndex = vram_index >= 0 ? vram_index : visible_vram_index,
         };
      }

      if (visible_vram_index >= 0) {
         pdev->memory_domains[type_count] = RADEON_DOMAIN_VRAM;
         pdev->memory_flags[type_count] = RADEON_FLAG_ENCRYPTED;
         pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
            .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT,
            .heapIndex = visible_vram_index,
         };

         pdev->memory_domains[type_count] = RADEON_DOMAIN_VRAM;
         pdev->memory_flags[type_count] = RADEON_FLAG_ENCRYPTED | RADEON_FLAG_32BIT;
         pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
            .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT,
            .heapIndex = visible_vram_index,
         };
      }

      if (gart_index >= 0) {
         pdev->memory_domains[type_count] = RADEON_DOMAIN_GTT;
         pdev->memory_flags[type_count] = RADEON_FLAG_ENCRYPTED;
         pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
            .propertyFlags = VK_MEMORY_PROPERTY_PROTECTED_BIT,
            .heapIndex = gart_index,
         };

         pdev->memory_domains[type_count] = RADEON_DOMAIN_GTT;
         pdev->memory_flags[type_count] = RADEON_FLAG_ENCRYPTED | RADEON_FLAG_32BIT;
         pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
            .propertyFlags = VK_MEMORY_PROPERTY_PROTECTED_BIT,
            .heapIndex = gart_index,
         };
      }

      pdev->memory_properties.memoryTypeCount = type_count;
   }

   if (radv_device_coherent_memory_enabled(pdev)) {
      for (int i = 0; i < pdev->memory_properties.memoryTypeCount; i++) {
         VkMemoryType mem_type = pdev->memory_properties.memoryTypes[i];

         if (((mem_type.propertyFlags & (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ||
              mem_type.propertyFlags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
             !(pdev->memory_flags[i] & RADEON_FLAG_32BIT)) {

            VkMemoryPropertyFlags property_flags = mem_type.propertyFlags | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
                                                   VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;

            pdev->memory_domains[type_count] = pdev->memory_domains[i];
            pdev->memory_flags[type_count] = pdev->memory_flags[i] | RADEON_FLAG_GL2_BYPASS;
            pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
               .propertyFlags = property_flags,
               .heapIndex = mem_type.heapIndex,
            };
         }
      }
      pdev->memory_properties.memoryTypeCount = type_count;
   }

   /* PAL-parity second heap, see radv_xclipse_pal_heaps(). Only on the single device-local GTT heap
    * layout, never with real or APU-split VRAM. */
   if (gart_index >= 0 && vram_index < 0 && visible_vram_index < 0 &&
       (pdev->memory_properties.memoryHeaps[gart_index].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
       pdev->memory_properties.memoryHeapCount < VK_MAX_MEMORY_HEAPS && type_count + 2 <= VK_MAX_MEMORY_TYPES &&
       radv_xclipse_pal_heaps(pdev)) {
      const int pal_heap = pdev->memory_properties.memoryHeapCount++;
      pdev->xclipse_pal_heap_index = pal_heap;
      pdev->memory_properties.memoryHeaps[pal_heap] = (VkMemoryHeap){
         .size = 64ull << 20,
         .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
      };

      /* host-visible twin of type 0 (same domain and flags => the same GEM_CREATE) */
      pdev->memory_domains[type_count] = RADEON_DOMAIN_GTT;
      pdev->memory_flags[type_count] = RADEON_FLAG_GTT_WC | RADEON_FLAG_CPU_ACCESS;
      pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .heapIndex = pal_heap,
      };

      /* device-local-only twin */
      pdev->memory_domains[type_count] = RADEON_DOMAIN_GTT;
      pdev->memory_flags[type_count] = RADEON_FLAG_NO_CPU_ACCESS;
      pdev->memory_properties.memoryTypes[type_count++] = (VkMemoryType){
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
         .heapIndex = pal_heap,
      };

      pdev->memory_properties.memoryTypeCount = type_count;
   }

   for (unsigned i = 0; i < type_count; ++i) {
      if (pdev->memory_flags[i] & RADEON_FLAG_32BIT)
         pdev->memory_types_32bit |= BITFIELD_BIT(i);
      if (pdev->memory_flags[i] & RADEON_FLAG_CPU_ACCESS)
         pdev->memory_types_host_visible |= BITFIELD_BIT(i);
      if (pdev->memory_flags[i] & RADEON_FLAG_ENCRYPTED)
         pdev->memory_types_protected |= BITFIELD_BIT(i);
   }
}

static void
radv_get_binning_settings(const struct radv_physical_device *pdev, struct radv_binning_settings *settings)
{
   if ((pdev->info.has_dedicated_vram && pdev->info.max_render_backends > 4) || pdev->info.gfx_level >= GFX10) {
      /* Using higher settings on GFX10+ can cause random GPU hangs. */
      settings->context_states_per_bin = 1;
      settings->persistent_states_per_bin = 1;
   } else {
      settings->context_states_per_bin = pdev->info.has_gfx9_scissor_bug ? 1 : 3;
      settings->persistent_states_per_bin = 1;
   }

   settings->fpovs_per_batch = 63;
}

static bool
radv_msrtss_enabled(const struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   return DETECT_OS_ANDROID || (instance->experimental_flags & RADV_EXPERIMENTAL_MSRTSS);
}

static void
radv_physical_device_get_supported_extensions(const struct radv_physical_device *pdev,
                                              struct vk_device_extension_table *out_ext)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   const struct vk_device_extension_table ext = {
      .KHR_8bit_storage = true,
      .KHR_16bit_storage = true,
      .KHR_acceleration_structure = radv_enable_rt(pdev),
      .KHR_calibrated_timestamps = radv_calibrated_timestamps_enabled(pdev),
      .KHR_compute_shader_derivatives = true,
      .KHR_cooperative_matrix = radv_cooperative_matrix_enabled(pdev),
      .KHR_bind_memory2 = true,
      .KHR_buffer_device_address = true,
      .KHR_copy_commands2 = true,
      .KHR_copy_memory_indirect = pdev->info.gfx_level >= GFX8,
      .KHR_create_renderpass2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_deferred_host_operations = true,
      .KHR_depth_clamp_zero_one = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_address_commands = true,
      .KHR_device_fault = true,
      .KHR_device_group = true,
      .KHR_draw_indirect_count = true,
      .KHR_driver_properties = true,
      .KHR_dynamic_rendering = true,
      .KHR_dynamic_rendering_local_read = true,
      .KHR_extended_flags = true,
      .KHR_external_fence = true,
      .KHR_external_fence_fd = true,
      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .KHR_external_semaphore = true,
      .KHR_external_semaphore_fd = true,
      .KHR_format_feature_flags2 = true,
      .KHR_fragment_shader_barycentric = pdev->info.gfx_level >= GFX10_3,
      .KHR_fragment_shading_rate = pdev->info.gfx_level >= GFX10_3,
      .KHR_get_memory_requirements2 = true,
      .KHR_global_priority = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
#ifdef RADV_USE_WSI_PLATFORM
      .KHR_incremental_present = true,
#endif
      .KHR_index_type_uint8 = pdev->info.gfx_level >= GFX8,
      .KHR_internally_synchronized_queues = true,
      .KHR_line_rasterization = true,
      .KHR_load_store_op_none = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_maintenance4 = true,
      .KHR_maintenance5 = true,
      .KHR_maintenance6 = true,
      .KHR_maintenance7 = true,
      .KHR_maintenance8 = true,
      .KHR_maintenance9 = true,
      .KHR_maintenance10 = true,
      .KHR_maintenance11 = true,
      .KHR_maintenance12 = true,
      .KHR_map_memory2 = true,
      .KHR_multiview = true,
      .KHR_performance_query = radv_perf_query_supported(pdev),
      .KHR_pipeline_binary = true,
      .KHR_pipeline_executable_properties = true,
      .KHR_pipeline_library = true,
#ifdef RADV_USE_WSI_PLATFORM
      .KHR_present_id = true,
      .KHR_present_id2 = true,
      .KHR_present_wait = pdev->info.has_timeline_syncobj,
      .KHR_present_wait2 = true,
#endif
      .KHR_push_descriptor = true,
      .KHR_ray_query = radv_enable_rt(pdev),
      .KHR_ray_tracing_maintenance1 = radv_enable_rt(pdev),
      .KHR_ray_tracing_pipeline = radv_enable_rt(pdev),
      .KHR_ray_tracing_position_fetch = radv_enable_rt(pdev),
      .KHR_relaxed_block_layout = true,
      .KHR_robustness2 = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_shader_abort = true,
      .KHR_shader_atomic_int64 = true,
      .KHR_shader_bfloat16 = radv_bfloat16_enabled(pdev),
      .KHR_shader_clock = true,
      .KHR_shader_constant_data = true,
      .KHR_shader_draw_parameters = true,
      .KHR_shader_expect_assume = true,
      .KHR_shader_float16_int8 = true,
      .KHR_shader_float_controls = true,
      .KHR_shader_float_controls2 = true,
      .KHR_shader_fma = true,
      .KHR_shader_integer_dot_product = true,
      .KHR_shader_maximal_reconvergence = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_shader_quad_control = true,
      .KHR_shader_relaxed_extended_instruction = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_shader_subgroup_rotate = true,
      .KHR_shader_subgroup_uniform_control_flow = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_shader_untyped_pointers = true,
      .KHR_spirv_1_4 = true,
      .KHR_storage_buffer_storage_class = true,
#ifdef RADV_USE_WSI_PLATFORM
      .KHR_swapchain = true,
      .KHR_swapchain_maintenance1 = true,
      .KHR_swapchain_mutable_format = true,
#endif
      .KHR_synchronization2 = true,
      .KHR_timeline_semaphore = pdev->info.has_timeline_syncobj,
      .KHR_unified_image_layouts = pdev->info.gfx_level >= GFX11,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_variable_pointers = true,
      .KHR_vertex_attribute_divisor = true,
      .KHR_video_maintenance1 = pdev->video_decode_enabled || pdev->video_encode_enabled,
      .KHR_video_maintenance2 = pdev->video_decode_enabled || pdev->video_encode_enabled,
      .KHR_video_queue = pdev->video_decode_enabled || pdev->video_encode_enabled,
      .KHR_video_decode_av1 =
         VIDEO_CODEC_AV1DEC && pdev->video_decode_enabled && pdev->info.video_caps.dec[AC_VIDEO_CODEC_AV1].supported,
      .KHR_video_decode_queue = pdev->video_decode_enabled,
      .KHR_video_decode_h264 =
         VIDEO_CODEC_H264DEC && pdev->video_decode_enabled && pdev->info.video_caps.dec[AC_VIDEO_CODEC_AVC].supported,
      .KHR_video_decode_h265 =
         VIDEO_CODEC_H265DEC && pdev->video_decode_enabled && pdev->info.video_caps.dec[AC_VIDEO_CODEC_HEVC].supported,
      .KHR_video_decode_vp9 = VIDEO_CODEC_VP9DEC && pdev->video_decode_enabled &&
                              pdev->info.video_caps.dec[AC_VIDEO_CODEC_VP9].supported &&
                              pdev->info.video_caps.dec[AC_VIDEO_CODEC_VP9].vp9.uncompressed_header_offset,
      .KHR_video_encode_h264 =
         VIDEO_CODEC_H264ENC && pdev->video_encode_enabled && pdev->info.video_caps.enc[AC_VIDEO_CODEC_AVC].supported,
      .KHR_video_encode_h265 =
         VIDEO_CODEC_H265ENC && pdev->video_encode_enabled && pdev->info.video_caps.enc[AC_VIDEO_CODEC_HEVC].supported,
      .KHR_video_encode_av1 =
         VIDEO_CODEC_AV1ENC && pdev->video_encode_enabled && pdev->info.video_caps.enc[AC_VIDEO_CODEC_AV1].supported,
      .KHR_video_encode_feedback2 = pdev->video_encode_enabled &&
                                    pdev->info.video_caps.enc[AC_VIDEO_CODEC_AVC].feedback.avg_qp &&
                                    pdev->info.video_caps.enc[AC_VIDEO_CODEC_AVC].feedback.partition_count,
      .KHR_video_encode_intra_refresh = pdev->video_encode_enabled,
      .KHR_video_encode_quantization_map =
         pdev->video_encode_enabled && pdev->info.video_caps.enc[AC_VIDEO_CODEC_AVC].qp_map,
      .KHR_video_encode_queue = pdev->video_encode_enabled,
      .KHR_vulkan_memory_model = true,
      .KHR_workgroup_memory_explicit_layout = true,
      .KHR_zero_initialize_workgroup_memory = true,
      .EXT_4444_formats = true,
      .EXT_attachment_feedback_loop_dynamic_state = true,
      .EXT_attachment_feedback_loop_layout = true,
      .EXT_border_color_swizzle = pdev->info.gfx_level >= GFX10,
      .EXT_buffer_device_address = true,
      .EXT_calibrated_timestamps = radv_calibrated_timestamps_enabled(pdev),
      .EXT_color_write_enable = true,
      .EXT_conditional_rendering = true,
      .EXT_conservative_rasterization = pdev->info.gfx_level >= GFX9,
      .EXT_cooperative_matrix_maintenance1 = radv_cooperative_matrix_enabled(pdev),
      .EXT_custom_border_color = true,
      .EXT_custom_resolve = true,
      .EXT_debug_marker = instance->vk.trace_mode & RADV_TRACE_MODE_RGP,
      .EXT_depth_bias_control = true,
      .EXT_depth_clamp_zero_one = true,
      .EXT_depth_clamp_control = true,
      .EXT_depth_clip_control = true,
      .EXT_depth_clip_enable = true,
      .EXT_depth_range_unrestricted = true,
      .EXT_descriptor_buffer = true,
      .EXT_descriptor_heap = !(RADV_DEBUG(instance, NO_HEAP)),
      .EXT_descriptor_indexing = true,
      .EXT_device_address_binding_report = true,
      .EXT_device_fault = true,
      .EXT_device_generated_commands = pdev->info.gfx_level >= GFX8,
      .EXT_device_memory_report = true,
      .EXT_discard_rectangles = true,
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
      .EXT_display_control = true,
#endif
      .EXT_dynamic_rendering_unused_attachments = true,
      .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_extended_dynamic_state3 = true,
      .EXT_external_memory_acquire_unmodified = true,
      .EXT_external_memory_dma_buf = true,
      .EXT_external_memory_host = pdev->info.has_userptr,
      .EXT_fragment_shader_interlock = radv_has_pops(pdev),
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      .EXT_graphics_pipeline_library = !pdev->use_llvm && !(RADV_DEBUG(instance, NO_GPL)),
#ifdef RADV_USE_WSI_PLATFORM
      /* Needs VK_KHR_swapchain; on Android the platform loader provides both. */
      .EXT_hdr_metadata = true,
#endif
      .EXT_host_image_copy = radv_host_image_copy_enabled(pdev),
      .EXT_host_query_reset = true,
      .EXT_image_2d_view_of_3d = true,
      .EXT_image_compression_control = radv_compression_control_enabled(pdev),
#ifdef RADV_USE_WSI_PLATFORM
      .EXT_image_compression_control_swapchain = radv_compression_control_enabled(pdev),
#endif
      .EXT_image_drm_format_modifier = true,
      .EXT_image_robustness = true,
      .EXT_image_sliced_view_of_3d = pdev->info.gfx_level >= GFX10,
      .EXT_image_view_min_lod = true,
      .EXT_index_type_uint8 = pdev->info.gfx_level >= GFX8,
      .EXT_inline_uniform_block = true,
      .EXT_legacy_vertex_attributes = !pdev->use_llvm,
      .EXT_line_rasterization = true,
      .EXT_load_store_op_none = true,
      .EXT_map_memory_placed = radv_map_memory_placed_enabled(pdev),
      .EXT_memory_budget = true,
      .EXT_memory_priority = true,
      .EXT_mesh_shader = radv_taskmesh_enabled(pdev),
      .EXT_multi_draw = true,
      .EXT_multisampled_render_to_single_sampled = radv_msrtss_enabled(pdev),
      .EXT_mutable_descriptor_type = true, /* Trivial promotion from VALVE. */
      .EXT_nested_command_buffer = true,
      .EXT_non_seamless_cube_map = true,
      .EXT_pageable_device_local_memory = radv_xclipse_swap_requested(pdev),
      .EXT_pci_bus_info = true,
#ifndef _WIN32
      .EXT_physical_device_drm = true,
#endif
      .EXT_pipeline_creation_cache_control = true,
      .EXT_pipeline_creation_feedback = true,
      .EXT_pipeline_library_group_handles = radv_enable_rt(pdev),
      .EXT_pipeline_protected_access = radv_tmz_enabled(pdev),
      .EXT_pipeline_robustness = !pdev->use_llvm,
      .EXT_post_depth_coverage = pdev->info.gfx_level >= GFX10,
#ifdef RADV_USE_WSI_PLATFORM
      /* KHR_calibrated_timestamps is a requirement to expose EXT_present_timing. */
      .EXT_present_timing = radv_calibrated_timestamps_enabled(pdev),
#endif
      .EXT_primitive_restart_index = true,
      .EXT_primitive_topology_list_restart = true,
      .EXT_primitives_generated_query = true,
      .EXT_private_data = true,
      .EXT_provoking_vertex = true,
      .EXT_queue_family_foreign = true,
      .EXT_robustness2 = true,
      .EXT_sample_locations = true,
      .EXT_sampler_filter_minmax = radv_filter_minmax_enabled(pdev),
      .EXT_scalar_block_layout = true,
      .EXT_separate_stencil_usage = true,
      .EXT_shader_atomic_float = true,
      .EXT_shader_atomic_float2 = true,
      .EXT_shader_demote_to_helper_invocation = true,
      .EXT_shader_float8 = pdev->info.gfx_level >= GFX11_7 && !pdev->use_llvm,
      .EXT_shader_image_atomic_int64 = true,
      .EXT_shader_module_identifier = true,
      .EXT_shader_object = !pdev->use_llvm && !(RADV_DEBUG(instance, NO_ESO)),
      .EXT_shader_replicated_composites = true,
      .EXT_shader_split_barrier = radv_split_barrier_enabled(pdev),
      .EXT_shader_stencil_export = true,
      .EXT_shader_subgroup_ballot = true,
      .EXT_shader_subgroup_vote = true,
      .EXT_shader_uniform_buffer_unsized_array = true,
      .EXT_shader_viewport_index_layer = true,
      .EXT_subgroup_size_control = true,
#ifdef RADV_USE_WSI_PLATFORM
      .EXT_swapchain_maintenance1 = true,
#endif
      .EXT_texel_buffer_alignment = true,
      .EXT_tooling_info = true,
      .EXT_transform_feedback = true,
      .EXT_vertex_address_binding_unrestricted = true,
      .EXT_vertex_attribute_divisor = true,
      .EXT_vertex_input_dynamic_state = !pdev->use_llvm,
      .EXT_ycbcr_2plane_444_formats = true,
      .EXT_ycbcr_image_arrays = true,
      .EXT_zero_initialize_device_memory = true,
      .AMD_anti_lag = true,
      .AMD_buffer_marker = true,
      .AMD_device_coherent_memory = radv_device_coherent_memory_enabled(pdev),
      .AMD_draw_indirect_count = true,
      .AMD_gcn_shader = true,
      .AMD_gpu_shader_half_float = pdev->info.compiler_info.has_packed_math_16bit,
      .AMD_gpu_shader_int16 = pdev->info.compiler_info.has_packed_math_16bit,
      .AMD_memory_overallocation_behavior = true,
      .AMD_mixed_attachment_samples = true,
      .AMD_rasterization_order = pdev->info.has_out_of_order_rast,
      .AMD_shader_ballot = true,
      .AMD_shader_core_properties = true,
      .AMD_shader_core_properties2 = true,
      .AMD_shader_early_and_late_fragment_tests = true,
      .AMD_shader_explicit_vertex_parameter = true,
      .AMD_shader_fragment_mask = pdev->use_fmask,
      .AMD_shader_image_load_store_lod = true,
      .AMD_shader_trinary_minmax = true,
      .AMD_texture_gather_bias_lod = pdev->info.gfx_level < GFX11,
#if DETECT_OS_ANDROID
      .ANDROID_external_memory_android_hardware_buffer = RADV_SUPPORT_ANDROID_HARDWARE_BUFFER,
      .ANDROID_native_buffer = true,
#endif
      .GOOGLE_decorate_string = true,
#ifdef RADV_USE_WSI_PLATFORM
      .GOOGLE_display_timing = wsi_instance_supports_google_display_timing(pdev->vk.instance, &pdev->drirc.options),
#endif
      .GOOGLE_hlsl_functionality1 = true,
      .GOOGLE_user_type = true,
      .INTEL_shader_integer_functions2 = true,
      .MESA_image_alignment_control = pdev->info.gfx_level >= GFX9,
      .NV_compute_shader_derivatives = true,
      .NV_cooperative_matrix2 = radv_cooperative_matrix2_nv_enabled(pdev),
      /* NV extensions, lowered in NIR: a passthrough GS is rebuilt as an ordinary one,
       * gl_ViewportMask[] becomes gl_ViewportIndex (multi-bit broadcast is not implemented), and
       * the swizzle is folded into the last pre-raster stage. */
      .NV_geometry_shader_passthrough = true,
      .NV_raw_access_chains = true,
      .NV_viewport_array2 = true,
      .NV_viewport_swizzle = true,
      .VALVE_mutable_descriptor_type = true,
      .VALVE_shader_mixed_float_dot_product = pdev->info.compiler_info.has_accelerated_dot_product,
      .VALVE_video_encode_rgb_conversion =
         pdev->video_encode_enabled && pdev->info.video_caps.enc[AC_VIDEO_CODEC_AVC].efc,
   };
   *out_ext = ext;
}

static void
radv_physical_device_get_features(const struct radv_physical_device *pdev, struct vk_features *features)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   bool taskmesh_en = radv_taskmesh_enabled(pdev);
   bool has_perf_query = radv_perf_query_supported(pdev);
   bool has_shader_image_float_minmax = pdev->info.gfx_level <= GFX7 || pdev->info.gfx_level == GFX10 ||
                                        pdev->info.gfx_level == GFX10_3 || pdev->info.gfx_level >= GFX12;
   bool has_fragment_shader_interlock = radv_has_pops(pdev);
   const bool enable_sparse = radv_sparse_enabled(pdev);

   *features = (struct vk_features){
      /* Vulkan 1.0 */
      .robustBufferAccess = true,
      .fullDrawIndexUint32 = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .geometryShader = true,
      .tessellationShader = true,
      .sampleRateShading = true,
      .dualSrcBlend = true,
      .logicOp = true,
      .multiDrawIndirect = true,
      .drawIndirectFirstInstance = true,
      .depthClamp = true,
      .depthBiasClamp = true,
      .fillModeNonSolid = true,
      .depthBounds = true,
      .wideLines = true,
      .largePoints = true,
      .alphaToOne = true,
      .multiViewport = true,
      .samplerAnisotropy = true,
      .textureCompressionETC2 = pdev->info.has_etc_support || pdev->emulate_etc2 || pdev->xclipse_native_etc2,
      .textureCompressionASTC_LDR = pdev->emulate_astc || pdev->xclipse_native_astc,
      /* The feature covers all BC formats; Xclipse 920 decodes only BC1-BC3 in hardware, so it
       * needs the BC4-BC7 GPU decoder. */
      .textureCompressionBC = !pdev->info.gfx11_shader_core || pdev->emulate_bc,
      .occlusionQueryPrecise = true,
      .pipelineStatisticsQuery = true,
      .vertexPipelineStoresAndAtomics = true,
      .fragmentStoresAndAtomics = true,
      .shaderTessellationAndGeometryPointSize = true,
      .shaderImageGatherExtended = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageMultisample = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderStorageImageReadWithoutFormat = true,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderClipDistance = true,
      .shaderCullDistance = true,
      .shaderFloat64 = true,
      .shaderInt64 = true,
      .shaderInt16 = true,
      .sparseBinding = enable_sparse,
      .sparseResidencyBuffer = enable_sparse,
      .sparseResidencyImage2D = enable_sparse,
      .sparseResidencyImage3D = enable_sparse && pdev->info.has_sparse_image_3d,
      .sparseResidencyAliased = enable_sparse,
      .variableMultisampleRate = true,
      .shaderResourceMinLod = enable_sparse,
      .shaderResourceResidency = enable_sparse,
      .inheritedQueries = true,

      /* Vulkan 1.1 */
      .storageBuffer16BitAccess = true,
      .uniformAndStorageBuffer16BitAccess = true,
      .storagePushConstant16 = true,
      .storageInputOutput16 = pdev->info.compiler_info.has_packed_math_16bit,
      .multiview = true,
      .multiviewGeometryShader = true,
      .multiviewTessellationShader = true,
      .variablePointersStorageBuffer = true,
      .variablePointers = true,
      .protectedMemory = radv_tmz_enabled(pdev),
      .samplerYcbcrConversion = true,
      .shaderDrawParameters = true,

      /* Vulkan 1.2 */
      .samplerMirrorClampToEdge = true,
      .drawIndirectCount = true,
      .storageBuffer8BitAccess = true,
      .uniformAndStorageBuffer8BitAccess = true,
      .storagePushConstant8 = true,
      .shaderBufferInt64Atomics = true,
      .shaderSharedInt64Atomics = true,
      .shaderFloat16 = radv_shader_fp16_enabled(pdev),
      .shaderInt8 = true,

      .descriptorIndexing = true,
      .shaderInputAttachmentArrayDynamicIndexing = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .shaderUniformBufferArrayNonUniformIndexing = true,
      .shaderSampledImageArrayNonUniformIndexing = true,
      .shaderStorageBufferArrayNonUniformIndexing = true,
      .shaderStorageImageArrayNonUniformIndexing = true,
      .shaderInputAttachmentArrayNonUniformIndexing = true,
      .shaderUniformTexelBufferArrayNonUniformIndexing = true,
      .shaderStorageTexelBufferArrayNonUniformIndexing = true,
      .descriptorBindingUniformBufferUpdateAfterBind = true,
      .descriptorBindingSampledImageUpdateAfterBind = true,
      .descriptorBindingStorageImageUpdateAfterBind = true,
      .descriptorBindingStorageBufferUpdateAfterBind = true,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = true,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = true,
      .descriptorBindingUpdateUnusedWhilePending = true,
      .descriptorBindingPartiallyBound = true,
      .descriptorBindingVariableDescriptorCount = true,
      .runtimeDescriptorArray = true,

      .samplerFilterMinmax = radv_filter_minmax_enabled(pdev),
      .scalarBlockLayout = true,
      .imagelessFramebuffer = true,
      .uniformBufferStandardLayout = true,
      .shaderSubgroupExtendedTypes = true,
      .separateDepthStencilLayouts = true,
      .hostQueryReset = true,
      .timelineSemaphore = pdev->info.has_timeline_syncobj,
      .bufferDeviceAddress = true,
      .bufferDeviceAddressCaptureReplay = true,
      .bufferDeviceAddressMultiDevice = false,
      .vulkanMemoryModel = true,
      .vulkanMemoryModelDeviceScope = true,
      .vulkanMemoryModelAvailabilityVisibilityChains = false,
      .shaderOutputViewportIndex = true,
      .shaderOutputLayer = true,
      .subgroupBroadcastDynamicId = true,

      /* Vulkan 1.3 */
      .robustImageAccess = true,
      .inlineUniformBlock = true,
      .descriptorBindingInlineUniformBlockUpdateAfterBind = true,
      .pipelineCreationCacheControl = true,
      .privateData = true,
      .shaderDemoteToHelperInvocation = true,
      .shaderTerminateInvocation = true,
      .subgroupSizeControl = true,
      .computeFullSubgroups = true,
      .synchronization2 = true,
      .textureCompressionASTC_HDR = false,
      .shaderZeroInitializeWorkgroupMemory = true,
      .dynamicRendering = true,
      .shaderIntegerDotProduct = true,
      .maintenance4 = true,

      /* Vulkan 1.4 */
      .globalPriorityQuery = true,
      .shaderSubgroupRotate = true,
      .shaderSubgroupRotateClustered = true,
      .shaderFloatControls2 = true,
      .shaderExpectAssume = true,
      .rectangularLines = true,
      .bresenhamLines = true,
      .smoothLines = true,
      .stippledRectangularLines = false,
      .stippledBresenhamLines = true,
      .stippledSmoothLines = false,
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,
      .indexTypeUint8 = pdev->info.gfx_level >= GFX8,
      .dynamicRenderingLocalRead = true,
      .maintenance5 = true,
      .maintenance6 = true,

      /* The pipeline flags are ignored because it's not really possible to
       * control this at pipeline level.
       */
      .pipelineProtectedAccess = radv_tmz_enabled(pdev),
      .pipelineRobustness = true,
      .hostImageCopy = radv_host_image_copy_enabled(pdev),
      .pushDescriptor = true,

      /* VK_EXT_conditional_rendering */
      .conditionalRendering = true,
      .inheritedConditionalRendering = false,

      /* VK_KHR_vertex_attribute_divisor */
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,

      /* VK_EXT_transform_feedback */
      .transformFeedback = true,
      .geometryStreams = true,

      /* VK_EXT_memory_priority */
      .memoryPriority = true,

      /* VK_EXT_pageable_device_local_memory */
      .pageableDeviceLocalMemory = radv_xclipse_swap_requested(pdev),

      /* VK_EXT_depth_clip_enable */
      .depthClipEnable = true,

      /* VK_KHR_compute_shader_derivatives */
      .computeDerivativeGroupQuads = true,
      .computeDerivativeGroupLinear = true,

      /* VK_NV_raw_access_chains */
      .shaderRawAccessChains = true,

      /* VK_EXT_ycbcr_image_arrays */
      .ycbcrImageArrays = true,

      /* VK_KHR_index_type_uint8 */
      .indexTypeUint8 = pdev->info.gfx_level >= GFX8,

      /* VK_KHR_pipeline_executable_properties */
      .pipelineExecutableInfo = true,

      /* VK_KHR_shader_clock */
      .shaderSubgroupClock = true,
      .shaderDeviceClock = pdev->info.gfx_level >= GFX8,

      /* VK_EXT_texel_buffer_alignment */
      .texelBufferAlignment = true,

      /* VK_AMD_device_coherent_memory */
      .deviceCoherentMemory = radv_device_coherent_memory_enabled(pdev),

      /* VK_KHR_line_rasterization */
      .rectangularLines = true,
      .bresenhamLines = true,
      .smoothLines = true,
      .stippledRectangularLines = false,
      .stippledBresenhamLines = true,
      .stippledSmoothLines = false,

      /* VK_KHR_robustness2 */
      .robustBufferAccess2 = true,
      .robustImageAccess2 = true,
      .nullDescriptor = true,

      /* VK_EXT_custom_border_color */
      .customBorderColors = true,
      .customBorderColorWithoutFormat = true,

      /* VK_EXT_extended_dynamic_state */
      .extendedDynamicState = true,

      /* VK_EXT_shader_atomic_float */
      .shaderBufferFloat32Atomics = true,
      .shaderBufferFloat32AtomicAdd = pdev->info.gfx_level >= GFX11,
      .shaderBufferFloat64Atomics = true,
      .shaderBufferFloat64AtomicAdd = false,
      .shaderSharedFloat32Atomics = true,
      .shaderSharedFloat32AtomicAdd = pdev->info.gfx_level >= GFX8,
      .shaderSharedFloat64Atomics = true,
      .shaderSharedFloat64AtomicAdd = false,
      .shaderImageFloat32Atomics = true,
      .shaderImageFloat32AtomicAdd = pdev->info.gfx_level >= GFX12 && !pdev->use_llvm,
      .sparseImageFloat32Atomics = enable_sparse,
      .sparseImageFloat32AtomicAdd = enable_sparse && pdev->info.gfx_level >= GFX12 && !pdev->use_llvm,

      /* VK_EXT_4444_formats */
      .formatA4R4G4B4 = true,
      .formatA4B4G4R4 = true,

      /* VK_EXT_shader_image_atomic_int64 */
      .shaderImageInt64Atomics = true,
      .sparseImageInt64Atomics = enable_sparse,

      /* VK_EXT_mutable_descriptor_type */
      .mutableDescriptorType = true,

      /* VK_KHR_fragment_shading_rate */
      .pipelineFragmentShadingRate = true,
      .primitiveFragmentShadingRate = true,
      .attachmentFragmentShadingRate = radv_vrs_attachment_enabled(pdev),

      /* VK_KHR_workgroup_memory_explicit_layout */
      .workgroupMemoryExplicitLayout = true,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = true,
      .workgroupMemoryExplicitLayout8BitAccess = true,
      .workgroupMemoryExplicitLayout16BitAccess = true,

      /* VK_EXT_provoking_vertex */
      .provokingVertexLast = true,
      .transformFeedbackPreservesProvokingVertex = true,

      /* VK_EXT_extended_dynamic_state2 */
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = true,
      .extendedDynamicState2PatchControlPoints = true,

      /* VK_EXT_global_priority_query */
      .globalPriorityQuery = true,

      /* VK_KHR_acceleration_structure */
      .accelerationStructure = true,
      .accelerationStructureCaptureReplay = true,
      .accelerationStructureIndirectBuild = false,
      .accelerationStructureHostCommands = false,
      .descriptorBindingAccelerationStructureUpdateAfterBind = true,

      /* VK_EXT_buffer_device_address */
      .bufferDeviceAddressCaptureReplayEXT = false,

      /* VK_KHR_shader_subgroup_uniform_control_flow */
      .shaderSubgroupUniformControlFlow = true,

      /* VK_EXT_map_memory_placed */
      .memoryMapPlaced = radv_map_memory_placed_enabled(pdev),
      .memoryMapRangePlaced = false,
      .memoryUnmapReserve = radv_map_memory_placed_enabled(pdev),

      /* VK_EXT_multi_draw */
      .multiDraw = true,

      /* VK_EXT_color_write_enable */
      .colorWriteEnable = true,

      /* VK_EXT_shader_atomic_float2 */
      .shaderBufferFloat16Atomics = false,
      .shaderBufferFloat16AtomicAdd = false,
      .shaderBufferFloat16AtomicMinMax = false,
      .shaderBufferFloat32AtomicMinMax = radv_has_shader_buffer_float_minmax(pdev, 32),
      .shaderBufferFloat64AtomicMinMax = radv_has_shader_buffer_float_minmax(pdev, 64),
      .shaderSharedFloat16Atomics = false,
      .shaderSharedFloat16AtomicAdd = false,
      .shaderSharedFloat16AtomicMinMax = false,
      .shaderSharedFloat32AtomicMinMax = true,
      .shaderSharedFloat64AtomicMinMax = true,
      .shaderImageFloat32AtomicMinMax = has_shader_image_float_minmax,
      .sparseImageFloat32AtomicMinMax = enable_sparse && has_shader_image_float_minmax,

#ifdef RADV_USE_WSI_PLATFORM
      /* VK_KHR_present_id */
      .presentId = true,

      /* VK_KHR_present_wait */
      .presentWait = pdev->vk.supported_extensions.KHR_present_wait,
#endif

      /* VK_EXT_primitive_topology_list_restart */
      .primitiveTopologyListRestart = true,
      .primitiveTopologyPatchListRestart = false,

      /* VK_KHR_ray_query */
      .rayQuery = true,

      /* VK_EXT_pipeline_library_group_handles */
      .pipelineLibraryGroupHandles = true,

      /* VK_KHR_ray_tracing_pipeline */
      .rayTracingPipeline = true,
      .rayTracingPipelineShaderGroupHandleCaptureReplay = true,
      .rayTracingPipelineShaderGroupHandleCaptureReplayMixed = false,
      .rayTracingPipelineTraceRaysIndirect = pdev->info.gfx_level >= GFX7,
      .rayTraversalPrimitiveCulling = true,

      /* VK_KHR_ray_tracing_maintenance1 */
      .rayTracingMaintenance1 = true,
      .rayTracingPipelineTraceRaysIndirect2 = radv_enable_rt(pdev) && pdev->info.gfx_level >= GFX7,

      /* VK_KHR_ray_tracing_position_fetch */
      .rayTracingPositionFetch = true,

      /* VK_EXT_vertex_input_dynamic_state */
      .vertexInputDynamicState = true,

      /* VK_EXT_image_view_min_lod */
      .minLod = true,

      /* VK_EXT_mesh_shader */
      .meshShader = taskmesh_en,
      .taskShader = taskmesh_en,
      .multiviewMeshShader = taskmesh_en,
      .primitiveFragmentShadingRateMeshShader = taskmesh_en,
      .meshShaderQueries = false,

      /* VK_EXT_depth_clip_control */
      .depthClipControl = true,

      /* VK_EXT_image_2d_view_of_3d  */
      .image2DViewOf3D = true,
      .sampler2DViewOf3D = pdev->info.gfx11_shader_core,

      /* VK_INTEL_shader_integer_functions2 */
      .shaderIntegerFunctions2 = true,

      /* VK_EXT_primitives_generated_query */
      .primitivesGeneratedQuery = true,
      .primitivesGeneratedQueryWithRasterizerDiscard = true,
      .primitivesGeneratedQueryWithNonZeroStreams = true,

      /* VK_EXT_non_seamless_cube_map */
      .nonSeamlessCubeMap = true,

      /* VK_EXT_border_color_swizzle */
      .borderColorSwizzle = true,
      .borderColorSwizzleFromImage = true,

      /* VK_EXT_shader_module_identifier */
      .shaderModuleIdentifier = true,

      /* VK_KHR_performance_query */
      .performanceCounterQueryPools = has_perf_query,
      .performanceCounterMultipleQueryPools = has_perf_query,

      /* VK_EXT_attachment_feedback_loop_layout */
      .attachmentFeedbackLoopLayout = true,

      /* VK_EXT_graphics_pipeline_library */
      .graphicsPipelineLibrary = true,

      /* VK_EXT_extended_dynamic_state3 */
      .extendedDynamicState3TessellationDomainOrigin = true,
      .extendedDynamicState3PolygonMode = true,
      .extendedDynamicState3SampleMask = true,
      .extendedDynamicState3AlphaToCoverageEnable = !pdev->use_llvm,
      .extendedDynamicState3LogicOpEnable = true,
      .extendedDynamicState3LineStippleEnable = true,
      .extendedDynamicState3ColorBlendEnable = !pdev->use_llvm,
      .extendedDynamicState3DepthClipEnable = true,
      .extendedDynamicState3ConservativeRasterizationMode = pdev->info.gfx_level >= GFX9,
      .extendedDynamicState3DepthClipNegativeOneToOne = true,
      .extendedDynamicState3ProvokingVertexMode = true,
      .extendedDynamicState3DepthClampEnable = true,
      .extendedDynamicState3ColorWriteMask = !pdev->use_llvm,
      .extendedDynamicState3RasterizationSamples = true,
      .extendedDynamicState3ColorBlendEquation = !pdev->use_llvm,
      .extendedDynamicState3SampleLocationsEnable = true,
      .extendedDynamicState3LineRasterizationMode = true,
      .extendedDynamicState3ExtraPrimitiveOverestimationSize = false,
      .extendedDynamicState3AlphaToOneEnable = !pdev->use_llvm,
      .extendedDynamicState3RasterizationStream = false,
      .extendedDynamicState3ColorBlendAdvanced = false,
      .extendedDynamicState3ViewportWScalingEnable = false,
      .extendedDynamicState3ViewportSwizzle = false,
      .extendedDynamicState3CoverageToColorEnable = false,
      .extendedDynamicState3CoverageToColorLocation = false,
      .extendedDynamicState3CoverageModulationMode = false,
      .extendedDynamicState3CoverageModulationTableEnable = false,
      .extendedDynamicState3CoverageModulationTable = false,
      .extendedDynamicState3CoverageReductionMode = false,
      .extendedDynamicState3RepresentativeFragmentTestEnable = false,
      .extendedDynamicState3ShadingRateImageEnable = false,

      /* VK_EXT_descriptor_buffer */
      .descriptorBuffer = true,
      .descriptorBufferCaptureReplay = true,
      .descriptorBufferImageLayoutIgnored = true,
      .descriptorBufferPushDescriptors = true,

      /* VK_AMD_shader_early_and_late_fragment_tests */
      .shaderEarlyAndLateFragmentTestsAMD = true,

      /* VK_EXT_image_sliced_view_of_3d */
      .imageSlicedViewOf3D = true,

#ifdef RADV_USE_WSI_PLATFORM
      /* VK_KHR_swapchain_maintenance1 */
      .swapchainMaintenance1 = true,
#endif

      /* VK_EXT_attachment_feedback_loop_dynamic_state */
      .attachmentFeedbackLoopDynamicState = true,

      /* VK_EXT_dynamic_rendering_unused_attachments */
      .dynamicRenderingUnusedAttachments = true,

      /* VK_KHR_fragment_shader_barycentric */
      .fragmentShaderBarycentric = true,

      /* VK_EXT_depth_bias_control */
      .depthBiasControl = true,
      .leastRepresentableValueForceUnormRepresentation = true,
      .floatRepresentation = true,
      .depthBiasExact = true,

      /* VK_EXT_fragment_shader_interlock */
      .fragmentShaderSampleInterlock = has_fragment_shader_interlock,
      .fragmentShaderPixelInterlock = has_fragment_shader_interlock,
      .fragmentShaderShadingRateInterlock = false,

      /* VK_EXT_pipeline_robustness */
      .pipelineRobustness = true,

      /* VK_KHR_maintenance5 */
      .maintenance5 = true,

      /* VK_KHR_cooperative_matrix */
      .cooperativeMatrix = radv_cooperative_matrix_enabled(pdev),
      .cooperativeMatrixRobustBufferAccess = false,

      /* VK_EXT_cooperative_matrix_maintenance1 */
      .cooperativeMatrixProperties2 = true,
      .cooperativeMatrixReductions = true,
      .cooperativeMatrixConversions = true,
      .cooperativeMatrixPerElementOperations = true,
      .cooperativeMatrixGetCoordinate = true,

      /* VK_EXT_image_compression_control */
      .imageCompressionControl = radv_compression_control_enabled(pdev),

#ifdef RADV_USE_WSI_PLATFORM
      /* VK_EXT_image_compression_control_swapchain */
      .imageCompressionControlSwapchain = radv_compression_control_enabled(pdev),
#endif

      /* VK_EXT_device_fault */
      .deviceFaultEXT = true,
      .deviceFaultVendorBinaryEXT = RADV_DEBUG(instance, HANG),

      /* VK_KHR_depth_clamp_zero_one */
      .depthClampZeroOne = true,

      /* VK_KHR_maintenance6 */
      .maintenance6 = true,

      /* VK_KHR_shader_subgroup_rotate */
      .shaderSubgroupRotate = true,
      .shaderSubgroupRotateClustered = true,

      /* VK_EXT_shader_object */
      .shaderObject = true,

      /* VK_KHR_shader_expect_assume */
      .shaderExpectAssume = true,

      /* VK_KHR_shader_maximal_reconvergence */
      .shaderMaximalReconvergence = true,

      /* VK_KHR_shader_quad_control */
      .shaderQuadControl = true,

      /* VK_EXT_address_binding_report */
      .reportAddressBinding = true,

      /* VK_EXT_nested_command_buffer */
      .nestedCommandBuffer = true,
      .nestedCommandBufferRendering = true,
      .nestedCommandBufferSimultaneousUse = true,

      /* VK_KHR_dynamic_rendering_local_read */
      .dynamicRenderingLocalRead = true,

      /* VK_EXT_legacy_vertex_attributes */
      .legacyVertexAttributes = true,

      /* VK_MESA_image_alignment_control */
      .imageAlignmentControl = true,

      /* VK_EXT_shader_replicated_composites */
      .shaderReplicatedComposites = true,

      /* VK_KHR_maintenance7 */
      .maintenance7 = true,

      /* VK_KHR_video_maintenance1 */
      .videoMaintenance1 = true,

      /* VK_KHR_video_maintenance2 */
      .videoMaintenance2 = true,

      /* VK_KHR_pipeline_binary */
      .pipelineBinaries = true,

      /* VK_KHR_shader_relaxed_extended_instruction */
      .shaderRelaxedExtendedInstruction = true,

      /* VK_KHR_shader_float_controls2 */
      .shaderFloatControls2 = true,

      /* VK_EXT_depth_clamp_control */
      .depthClampControl = true,

      /* VK_EXT_device_generated_commands */
      .deviceGeneratedCommands = true,
      .dynamicGeneratedPipelineLayout = true,

      /* VK_KHR_maintenance8 */
      .maintenance8 = true,

      /* VK_EXT_device_memory_report */
      .deviceMemoryReport = true,

      /* VK_KHR_shader_bfloat16 */
      .shaderBFloat16Type = true,
      .shaderBFloat16DotProduct = pdev->info.gfx_level >= GFX12,
      .shaderBFloat16CooperativeMatrix = radv_cooperative_matrix_enabled(pdev),

      /* VK_EXT_zero_initialize_device_memory */
      .zeroInitializeDeviceMemory = true,

      /* VK_KHR_video_decode_vp9 */
      .videoDecodeVP9 = true,

      /* VK_KHR_maintenance9 */
      .maintenance9 = true,

      /* VK_KHR_unified_layouts */
      .unifiedImageLayouts = true,
      .unifiedImageLayoutsVideo = true,

      /* VK_EXT_shader_float8 */
      .shaderFloat8 = true,
      .shaderFloat8CooperativeMatrix = radv_cooperative_matrix_enabled(pdev),

      /* VK_NV_cooperative_matrix2 */
      .cooperativeMatrixConversionsNV = true,
      .cooperativeMatrixFlexibleDimensions = true,
      .cooperativeMatrixReductionsNV = true,
      .cooperativeMatrixPerElementOperationsNV = true,
      .cooperativeMatrixTensorAddressing = true,
      .cooperativeMatrixBlockLoads = true,

      /* VK_KHR_video_encode_av1 */
      .videoEncodeAV1 = true,

#ifdef RADV_USE_WSI_PLATFORM
      /* VK_KHR_present_id2 */
      .presentId2 = true,

      /* VK_KHR_present_wait2 */
      .presentWait2 = true,
#endif

      /* VK_KHR_video_encode_feedback2 */
      .videoEncodeFeedback2 = true,

      /* VK_KHR_video_encode_intra_refresh */
      .videoEncodeIntraRefresh = true,

      /* VK_KHR_video_encode_quantization_map */
      .videoEncodeQuantizationMap = true,

      /* VK_KHR_shader_untyped_pointers */
      .shaderUntypedPointers = true,

      /* VK_EXT_ycbcr_2plane_444_formats */
      .ycbcr2plane444Formats = true,

      /* VK_EXT_shader_uniform_buffer_unsized_array */
      .shaderUniformBufferUnsizedArray = true,

      /* VK_KHR_maintenance10 */
      .maintenance10 = true,

      /* VK_VALVE_video_encode_rgb_conversion */
      .videoEncodeRgbConversion = true,

      /* VK_EXT_custom_resolve */
      .customResolve = true,

      /* VK_EXT_multisampled_render_to_single_sampled */
      .multisampledRenderToSingleSampled = radv_msrtss_enabled(pdev),

#ifdef RADV_USE_WSI_PLATFORM
      /* VK_EXT_present_timing */
      /* The actual query is deferred to surface time. */
      .presentTiming = true,
      .presentAtAbsoluteTime = true,
      .presentAtRelativeTime = true,
#endif

      /* VK_KHR_internally_synchronized_queues */
      .internallySynchronizedQueues = true,

      /* VK_VALVE_shader_mixed_float_dot_product */
      .shaderMixedFloatDotProductFloat16AccFloat32 = true,
      .shaderMixedFloatDotProductFloat16AccFloat16 = pdev->info.gfx_level >= GFX11,
      .shaderMixedFloatDotProductBFloat16Acc = radv_bfloat16_enabled(pdev),
      .shaderMixedFloatDotProductFloat8AccFloat32 = pdev->info.gfx_level >= GFX11_7,

      /* VK_KHR_copy_memory_indirect */
      .indirectMemoryCopy = pdev->info.gfx_level >= GFX8,
      .indirectMemoryToImageCopy = pdev->info.gfx_level >= GFX8,

      /* VK_KHR_device_address_commands */
      .deviceAddressCommands = true,

      /* VK_EXT_primitive_restart_index */
      .primitiveRestartIndex = true,

      /* VK_EXT_descriptor_heap */
      .descriptorHeap = true,
      .descriptorHeapCaptureReplay = true,

      /* VK_KHR_shader_constant_data */
      .shaderConstantData = true,

      /* VK_KHR_maintenance11 */
      .maintenance11 = true,

      /* VK_KHR_shader_fma */
      .shaderFmaFloat16 = radv_shader_fp16_enabled(pdev),
      .shaderFmaFloat32 = true,
      .shaderFmaFloat64 = true,

      /* VK_KHR_device_fault */
      .deviceFault = true,
      .deviceFaultVendorBinary = RADV_DEBUG(instance, HANG),
      .deviceFaultReportMasked = true,
      .deviceFaultDeviceLostOnMasked = false,

      /* VK_KHR_shader_abort */
      .shaderAbort = true,

      /* VK_EXT_shader_split_barrier */
      .shaderSplitBarrier = radv_split_barrier_enabled(pdev),

      /* VK_KHR_extended_flags */
      .extendedFlags = true,

      /* VK_AMD_anti_lag */
      .antiLag = true,

      /* VK_KHR_maintenance12 */
      .maintenance12 = true,

      /* VK_EXT_vertex_address_binding_unrestricted */
      .vertexAddressBindingUnrestricted = true,
   };
}

static size_t
radv_max_descriptor_set_size()
{
   /* make sure that the entire descriptor set is addressable with a signed
    * 32-bit int. So the sum of all limits scaled by descriptor size has to
    * be at most 2 GiB. the combined image & samples object count as one of
    * both. This limit is for the pipeline layout, not for the set layout, but
    * there is no set limit, so we just set a pipeline limit. I don't think
    * any app is going to hit this soon. */
   return ((1ull << 31) - 16 * MAX_DYNAMIC_BUFFERS - MAX_INLINE_UNIFORM_BLOCK_SIZE * MAX_INLINE_UNIFORM_BLOCK_COUNT) /
          (32 /* uniform buffer, 32 due to potential space wasted on alignment */ +
           32 /* storage buffer, 32 due to potential space wasted on alignment */ +
           32 /* sampler, largest when combined with image */ + 64 /* sampled image */ + 64 /* storage image */);
}

static uint32_t
radv_uniform_buffer_offset_alignment(const struct radv_physical_device *pdev)
{
   uint32_t uniform_offset_alignment = pdev->drirc.debug.override_uniform_offset_alignment;
   if (!util_is_power_of_two_or_zero(uniform_offset_alignment)) {
      fprintf(stderr,
              "ERROR: invalid radv_override_uniform_offset_alignment setting %d:"
              "not a power of two\n",
              uniform_offset_alignment);
      uniform_offset_alignment = 0;
   }

   /* Take at least the hardware limit. */
   return MAX2(uniform_offset_alignment, 4);
}

static const char *
radv_get_compiler_string(struct radv_physical_device *pdev)
{
   if (!pdev->use_llvm) {
      /* Some games like SotTR apply shader workarounds if the LLVM
       * version is too old or if the LLVM version string is
       * missing. This gives 2-5% performance with SotTR and ACO.
       */
      if (pdev->drirc.performance.report_llvm9_version_string) {
         return " (LLVM 9.0.1)";
      }

      return "";
   }

#if AMD_LLVM_AVAILABLE
   return " (LLVM " MESA_LLVM_VERSION_STRING ")";
#else
   UNREACHABLE("LLVM is not available");
#endif
}

static void
radv_init_image_properties(struct radv_physical_device *pdev)
{
   uint32_t width, height, depth;

   if (pdev->info.gfx_level >= GFX12) {
      /* GFX12 supports 64K but it's not reported because this would prevent 16-bit texture compiler
       * optimizations.
       */
      width = 32768;
      height = 32768;
      depth = 16384;
   } else if (pdev->info.gfx_level >= GFX10) {
      width = 16384;
      height = 16384;
      depth = 8192;
   } else {
      width = 16384;
      height = 16384;
      depth = 2048;
   }

   pdev->image_props.max_dims.width = width;
   pdev->image_props.max_dims.height = height;
   pdev->image_props.max_dims.depth = depth;
   pdev->image_props.max_array_layers = pdev->info.gfx_level >= GFX10 ? 8192 : 2048;
}

/* Every Xclipse kernel reports PCI device ID 0x73a0 (the S24's 940 included), but in Vulkan only
 * the 920 is 0x73a0: the vendor ICD reports the chip revision on the others (940 on the S24:
 * deviceID 0x02600200, MGFX2 EVT1). Report what the vendor reports, so titles and game profiles
 * that key on deviceID do not take every Xclipse for a 920. Kernel-side gates keep pci_id. */
static uint32_t
radv_xclipse_device_id(const struct radv_physical_device *pdev)
{
   if (pdev->info.xclipse_model != AC_XCLIPSE_NONE && pdev->info.xclipse_model != AC_XCLIPSE_920 &&
       pdev->info.chip_rev)
      return pdev->info.chip_rev;
   return pdev->info.pci_id;
}

static void
radv_get_physical_device_properties(struct radv_physical_device *pdev)
{
   /* Xclipse: 8x MSAA resolves garbage; the vendor exposes 1/2/4 only. */
   VkSampleCountFlags sample_counts = pdev->info.gfx11_shader_core ? 0x7 : 0xf;

   size_t max_descriptor_set_size = radv_max_descriptor_set_size();

   VkPhysicalDeviceType device_type;
   /* The Samsung Xclipse 920 is an integrated GPU, but its kernel does not set
    * AMDGPU_IDS_FLAGS_FUSION, so has_dedicated_vram stays true. Report INTEGRATED.
    */
   if (pdev->info.pci_id == 0x73a0) {
      device_type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
   } else if (pdev->info.has_dedicated_vram) {
      device_type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
   } else {
      device_type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
   }

   const bool has_fp16 = radv_shader_fp16_enabled(pdev);
   const bool enable_sparse = radv_sparse_enabled(pdev);

   VkShaderStageFlags taskmesh_stages =
      radv_taskmesh_enabled(pdev) ? VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_TASK_BIT_EXT : 0;
   VkShaderStageFlags rt_stages = radv_enable_rt(pdev) ? RADV_RT_STAGE_BITS : 0;

   bool accel_dot = pdev->info.compiler_info.has_accelerated_dot_product;
   bool gfx11plus = pdev->info.gfx_level >= GFX11;

   VkExtent2D vrs_texel_extent = radv_vrs_attachment_enabled(pdev) ? (VkExtent2D){8, 8} : (VkExtent2D){0, 0};
   const int32_t max_viewport_size = pdev->info.gfx_level >= GFX12 ? 32768 : 16384;

   uint64_t os_page_size = 4096;
   os_get_page_size(&os_page_size);

   radv_init_image_properties(pdev);

   VkQueueFlags copy_memory_indirect_queues = 0;
   if (radv_graphics_queue_enabled(pdev))
      copy_memory_indirect_queues |= VK_QUEUE_GRAPHICS_BIT;
   if (radv_compute_queue_enabled(pdev))
      copy_memory_indirect_queues |= VK_QUEUE_COMPUTE_BIT;

   pdev->vk.properties = (struct vk_properties){
#ifdef ANDROID_STRICT
      .apiVersion = RADV_API_VERSION,
#else
      .apiVersion = pdev->info.gfx_level >= GFX8 ? RADV_API_VERSION : RADV_API_VERSION_1_3,
#endif
      .driverVersion = vk_get_driver_version(),
      /* Xclipse 920: report Samsung's vendor ID (0x144d) like the vendor ICD. With AMD's 0x1002
       * Windows games take AMD-specific paths that fail under Wine/Winlator. */
      .vendorID = pdev->info.gfx11_shader_core ? 0x144d : ATI_VENDOR_ID,
      .deviceID = radv_xclipse_device_id(pdev),
      .deviceType = device_type,
      .maxImageDimension1D = pdev->image_props.max_dims.width,
      .maxImageDimension2D = MIN2(pdev->image_props.max_dims.width, pdev->image_props.max_dims.height),
      .maxImageDimension3D =
         MIN3(pdev->image_props.max_dims.width, pdev->image_props.max_dims.height, pdev->image_props.max_dims.depth),
      .maxImageDimensionCube = MIN2(pdev->image_props.max_dims.width, pdev->image_props.max_dims.height),
      .maxImageArrayLayers = pdev->image_props.max_array_layers,
      .maxTexelBufferElements = 512 * 1024 * 1024,
      .maxUniformBufferRange = UINT32_MAX,
      .maxStorageBufferRange = UINT32_MAX,
      .maxPushConstantsSize = MAX_PUSH_CONSTANTS_SIZE,
      .maxMemoryAllocationCount = UINT32_MAX,
      .maxSamplerAllocationCount = 64 * 1024,
      .bufferImageGranularity = 1,
      .sparseAddressSpaceSize = enable_sparse ? pdev->info.virtual_address_max : 0,
      .maxBoundDescriptorSets = MAX_SETS,
      .maxPerStageDescriptorSamplers = max_descriptor_set_size,
      .maxPerStageDescriptorUniformBuffers = max_descriptor_set_size,
      .maxPerStageDescriptorStorageBuffers = max_descriptor_set_size,
      .maxPerStageDescriptorSampledImages = max_descriptor_set_size,
      .maxPerStageDescriptorStorageImages = max_descriptor_set_size,
      .maxPerStageDescriptorInputAttachments = max_descriptor_set_size,
      .maxPerStageResources = max_descriptor_set_size,
      .maxDescriptorSetSamplers = max_descriptor_set_size,
      .maxDescriptorSetUniformBuffers = max_descriptor_set_size,
      .maxDescriptorSetUniformBuffersDynamic = MAX_DYNAMIC_UNIFORM_BUFFERS,
      .maxDescriptorSetStorageBuffers = max_descriptor_set_size,
      .maxDescriptorSetStorageBuffersDynamic = MAX_DYNAMIC_STORAGE_BUFFERS,
      .maxDescriptorSetSampledImages = max_descriptor_set_size,
      .maxDescriptorSetStorageImages = max_descriptor_set_size,
      .maxDescriptorSetInputAttachments = max_descriptor_set_size,
      .maxVertexInputAttributes = MAX_VERTEX_ATTRIBS,
      .maxVertexInputBindings = MAX_VBS,
      .maxVertexInputAttributeOffset = UINT32_MAX,
      .maxVertexInputBindingStride = 2048,
      .maxVertexOutputComponents = 128,
      .maxTessellationGenerationLevel = 64,
      .maxTessellationPatchSize = 32,
      .maxTessellationControlPerVertexInputComponents = 128,
      .maxTessellationControlPerVertexOutputComponents = 128,
      .maxTessellationControlPerPatchOutputComponents = 120,
      .maxTessellationControlTotalOutputComponents = 4096,
      .maxTessellationEvaluationInputComponents = 128,
      .maxTessellationEvaluationOutputComponents = 128,
      .maxGeometryShaderInvocations = 32,
      .maxGeometryInputComponents = 64,
      .maxGeometryOutputComponents = 128,
      .maxGeometryOutputVertices = 256,
      .maxGeometryTotalOutputComponents = 1024,
      .maxFragmentInputComponents = 128,
      .maxFragmentOutputAttachments = 8,
      .maxFragmentDualSrcAttachments = 1,
      .maxFragmentCombinedOutputResources = max_descriptor_set_size,
      .maxComputeSharedMemorySize = pdev->info.compiler_info.lds_size_per_workgroup,
      .maxComputeWorkGroupCount = {4294967295, 65535, 65535},
      .maxComputeWorkGroupInvocations = 1024,
      .maxComputeWorkGroupSize = {1024, 1024, 1024},
      .subPixelPrecisionBits = 8,
      .subTexelPrecisionBits = 8,
      .mipmapPrecisionBits = 8,
      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = UINT32_MAX,
      .maxSamplerLodBias = 16,
      .maxSamplerAnisotropy = 16,
      .maxViewports = MAX_VIEWPORTS,
      .maxViewportDimensions = {max_viewport_size, max_viewport_size},
      .viewportBoundsRange = {-2 * max_viewport_size, 2 * max_viewport_size - 1},
      .viewportSubPixelBits = 8,
      .minMemoryMapAlignment = 4096, /* A page */
      .minTexelBufferOffsetAlignment = 4,
      .minUniformBufferOffsetAlignment = radv_uniform_buffer_offset_alignment(pdev),
      .minStorageBufferOffsetAlignment = 4,
      .minTexelOffset = -32,
      .maxTexelOffset = 31,
      .minTexelGatherOffset = -32,
      .maxTexelGatherOffset = 31,
      .minInterpolationOffset = -2,
      .maxInterpolationOffset = 2,
      .subPixelInterpolationOffsetBits = 8,
      .maxFramebufferWidth = MAX_FRAMEBUFFER_WIDTH,
      .maxFramebufferHeight = MAX_FRAMEBUFFER_HEIGHT,
      .maxFramebufferLayers = (1 << 10),
      .framebufferColorSampleCounts = sample_counts,
      .framebufferDepthSampleCounts = sample_counts,
      .framebufferStencilSampleCounts = sample_counts,
      .framebufferNoAttachmentsSampleCounts = sample_counts,
      .maxColorAttachments = MAX_RTS,
      .sampledImageColorSampleCounts = sample_counts,
      .sampledImageIntegerSampleCounts = sample_counts,
      .sampledImageDepthSampleCounts = sample_counts,
      .sampledImageStencilSampleCounts = sample_counts,
      .storageImageSampleCounts = sample_counts,
      .maxSampleMaskWords = 1,
      .timestampComputeAndGraphics = true,
      .timestampPeriod = 1000000.0 / pdev->info.clock_crystal_freq,
      .maxClipDistances = 8,
      .maxCullDistances = 8,
      .maxCombinedClipAndCullDistances = 8,
      .discreteQueuePriorities = 2,
      .pointSizeRange = {0.0, 8191.875},
      .lineWidthRange = {0.0, 8.0},
      .pointSizeGranularity = (1.0 / 8.0),
      .lineWidthGranularity = (1.0 / 8.0),
      .strictLines = false, /* FINISHME */
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = 1,
      .optimalBufferCopyRowPitchAlignment = 1,
      .nonCoherentAtomSize = 64,
      .sparseResidencyNonResidentStrict = enable_sparse,
      .sparseResidencyAlignedMipSize = enable_sparse && !pdev->info.has_sparse_unaligned_mip_size,
      .sparseResidencyStandard2DBlockShape = enable_sparse,
      .sparseResidencyStandard3DBlockShape = enable_sparse && pdev->info.has_sparse_image_standard_3d,

      /* Vulkan 1.1 */
      .driverID = VK_DRIVER_ID_MESA_RADV,
      .deviceLUIDValid = false, /* The LUID is for Windows. */
      .deviceNodeMask = 0,
      .subgroupSize = RADV_SUBGROUP_SIZE,
      .subgroupSupportedStages =
         VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT | taskmesh_stages | rt_stages,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
                                     VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                     VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_BIT | VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT,
      .subgroupQuadOperationsInAllStages = true,
      .pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES,
      .maxMultiviewViewCount = AC_MULTIVIEW_MAX_VIEWS,
      .maxMultiviewInstanceIndex = INT_MAX,
      .protectedNoFault = false,
      .maxPerSetDescriptors = RADV_MAX_PER_SET_DESCRIPTORS,
      .maxMemoryAllocationSize = radv_max_allocation_size(pdev),

      /* Vulkan 1.2 */
      /* On AMD hardware, denormals and rounding modes for fp16/fp64 are
       * controlled by the same config register.
       */
      .denormBehaviorIndependence =
         has_fp16 ? VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY : VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      .roundingModeIndependence =
         has_fp16 ? VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY : VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      /* With LLVM, do not allow both preserving and flushing denorms because
       * different shaders in the same pipeline can have different settings and
       * this won't work for merged shaders. To make it work, this requires LLVM
       * support for changing the register. The same logic applies for the
       * rounding modes because they are configured with the same config
       * register.
       */
      .shaderDenormFlushToZeroFloat32 = true,
      .shaderDenormPreserveFloat32 = !pdev->use_llvm,
      .shaderRoundingModeRTEFloat32 = true,
      .shaderRoundingModeRTZFloat32 = !pdev->use_llvm,
      .shaderSignedZeroInfNanPreserveFloat32 = true,
      .shaderDenormFlushToZeroFloat16 = has_fp16 && !pdev->use_llvm,
      .shaderDenormPreserveFloat16 = has_fp16,
      .shaderRoundingModeRTEFloat16 = has_fp16,
      .shaderRoundingModeRTZFloat16 = has_fp16 && !pdev->use_llvm,
      .shaderSignedZeroInfNanPreserveFloat16 = has_fp16,
      /* Xclipse fp64 is software (radv_lower_soft_fp64): round-to-nearest-even with denorms. */
      .shaderDenormFlushToZeroFloat64 = !pdev->use_llvm && !pdev->xclipse_soft_fp64,
      .shaderDenormPreserveFloat64 = true,
      .shaderRoundingModeRTEFloat64 = true,
      .shaderRoundingModeRTZFloat64 = !pdev->use_llvm && !pdev->xclipse_soft_fp64,
      .shaderSignedZeroInfNanPreserveFloat64 = true,
      .maxUpdateAfterBindDescriptorsInAllPools = UINT32_MAX / 64,
      .shaderUniformBufferArrayNonUniformIndexingNative = false,
      .shaderSampledImageArrayNonUniformIndexingNative = false,
      .shaderStorageBufferArrayNonUniformIndexingNative = false,
      .shaderStorageImageArrayNonUniformIndexingNative = false,
      .shaderInputAttachmentArrayNonUniformIndexingNative = false,
      .robustBufferAccessUpdateAfterBind = true,
      .quadDivergentImplicitLod = false,
      .maxPerStageDescriptorUpdateAfterBindSamplers = max_descriptor_set_size,
      .maxPerStageDescriptorUpdateAfterBindUniformBuffers = max_descriptor_set_size,
      .maxPerStageDescriptorUpdateAfterBindStorageBuffers = max_descriptor_set_size,
      .maxPerStageDescriptorUpdateAfterBindSampledImages = max_descriptor_set_size,
      .maxPerStageDescriptorUpdateAfterBindStorageImages = max_descriptor_set_size,
      .maxPerStageDescriptorUpdateAfterBindInputAttachments = max_descriptor_set_size,
      .maxPerStageUpdateAfterBindResources = max_descriptor_set_size,
      .maxDescriptorSetUpdateAfterBindSamplers = max_descriptor_set_size,
      .maxDescriptorSetUpdateAfterBindUniformBuffers = max_descriptor_set_size,
      .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = MAX_DYNAMIC_UNIFORM_BUFFERS,
      .maxDescriptorSetUpdateAfterBindStorageBuffers = max_descriptor_set_size,
      .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = MAX_DYNAMIC_STORAGE_BUFFERS,
      .maxDescriptorSetUpdateAfterBindSampledImages = max_descriptor_set_size,
      .maxDescriptorSetUpdateAfterBindStorageImages = max_descriptor_set_size,
      .maxDescriptorSetUpdateAfterBindInputAttachments = max_descriptor_set_size,
      /* We support all of the depth resolve modes */
      .supportedDepthResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_AVERAGE_BIT |
                                    VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT | VK_RESOLVE_MODE_CUSTOM_BIT_EXT,
      /* Average doesn't make sense for stencil so we don't support that */
      .supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_MIN_BIT |
                                      VK_RESOLVE_MODE_MAX_BIT | VK_RESOLVE_MODE_CUSTOM_BIT_EXT,
      .independentResolveNone = true,
      .independentResolve = true,
      /* GFX6-8 only support single channel min/max filter. */
      .filterMinmaxImageComponentMapping = pdev->info.gfx_level >= GFX9,
      .filterMinmaxSingleComponentFormats = true,
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,
      .framebufferIntegerColorSampleCounts = VK_SAMPLE_COUNT_1_BIT,

      /* Vulkan 1.3 */
      .minSubgroupSize = pdev->info.gfx_level >= GFX10 ? 32 : 64,
      .maxSubgroupSize = 64,
      .maxComputeWorkgroupSubgroups = UINT32_MAX,
      .requiredSubgroupSizeStages = pdev->info.gfx_level >= GFX10
                                       ? VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | taskmesh_stages
                                       : 0,
      .maxInlineUniformBlockSize = MAX_INLINE_UNIFORM_BLOCK_SIZE,
      .maxPerStageDescriptorInlineUniformBlocks = MAX_INLINE_UNIFORM_BLOCK_SIZE * MAX_SETS,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = MAX_INLINE_UNIFORM_BLOCK_SIZE * MAX_SETS,
      .maxDescriptorSetInlineUniformBlocks = MAX_INLINE_UNIFORM_BLOCK_COUNT,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = MAX_INLINE_UNIFORM_BLOCK_COUNT,
      .maxInlineUniformTotalSize = UINT16_MAX,
      .integerDotProduct8BitUnsignedAccelerated = accel_dot,
      .integerDotProduct8BitSignedAccelerated = accel_dot,
      .integerDotProduct8BitMixedSignednessAccelerated = accel_dot && gfx11plus,
      .integerDotProduct4x8BitPackedUnsignedAccelerated = accel_dot,
      .integerDotProduct4x8BitPackedSignedAccelerated = accel_dot,
      .integerDotProduct4x8BitPackedMixedSignednessAccelerated = accel_dot && gfx11plus,
      .integerDotProduct16BitUnsignedAccelerated = accel_dot && !gfx11plus,
      .integerDotProduct16BitSignedAccelerated = accel_dot && !gfx11plus,
      .integerDotProduct16BitMixedSignednessAccelerated = false,
      .integerDotProduct32BitUnsignedAccelerated = false,
      .integerDotProduct32BitSignedAccelerated = false,
      .integerDotProduct32BitMixedSignednessAccelerated = false,
      .integerDotProduct64BitUnsignedAccelerated = false,
      .integerDotProduct64BitSignedAccelerated = false,
      .integerDotProduct64BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = accel_dot,
      .integerDotProductAccumulatingSaturating8BitSignedAccelerated = accel_dot,
      .integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated = accel_dot && gfx11plus,
      .integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated = accel_dot,
      .integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated = accel_dot,
      .integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated = accel_dot && gfx11plus,
      .integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = accel_dot && !gfx11plus,
      .integerDotProductAccumulatingSaturating16BitSignedAccelerated = accel_dot && !gfx11plus,
      .integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated = false,
      .storageTexelBufferOffsetAlignmentBytes = 4,
      .storageTexelBufferOffsetSingleTexelAlignment = true,
      .uniformTexelBufferOffsetAlignmentBytes = 4,
      .uniformTexelBufferOffsetSingleTexelAlignment = true,
      .maxBufferSize = radv_max_allocation_size(pdev),

      /* Vulkan 1.4 */
      .lineSubPixelPrecisionBits = 4,
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,
      .maxPushDescriptors = MAX_PUSH_DESCRIPTORS,
      .dynamicRenderingLocalReadDepthStencilAttachments = true,
      .dynamicRenderingLocalReadMultisampledAttachments = true,
      .earlyFragmentMultisampleCoverageAfterSampleCounting = true,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = true,
      .depthStencilSwizzleOneSupport = true,
      .polygonModePointSize = true,
      .nonStrictSinglePixelWideLinesUseParallelogram = true,
      .nonStrictWideLinesUseParallelogram = true,
      .blockTexelViewCompatibleMultipleLayers = true,
      .maxCombinedImageSamplerDescriptorCount = 3,
      .fragmentShadingRateClampCombinerInputs = true,
      .defaultRobustnessStorageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS,
      .defaultRobustnessUniformBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS,
      .defaultRobustnessVertexInputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessImages = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,

      /* VK_EXT_discard_rectangles */
      .maxDiscardRectangles = MAX_DISCARD_RECTANGLES,

      /* VK_EXT_external_memory_host */
      .minImportedHostPointerAlignment = 4096,

      /* VK_AMD_shader_core_properties */
      /* Shader engines. */
      .shaderEngineCount = pdev->info.max_se,
      .shaderArraysPerEngineCount = pdev->info.max_sa_per_se,
      .computeUnitsPerShaderArray = pdev->info.min_good_cu_per_sa,
      .simdPerComputeUnit = pdev->info.compiler_info.num_simd_per_compute_unit,
      .wavefrontsPerSimd = pdev->info.compiler_info.max_waves_per_simd,
      .wavefrontSize = 64,

      /* SGPR. */
      .sgprsPerSimd = pdev->info.compiler_info.num_physical_sgprs_per_simd,
      .minSgprAllocation = pdev->info.compiler_info.min_sgpr_alloc,
      .maxSgprAllocation = pdev->info.compiler_info.max_sgpr_alloc,
      .sgprAllocationGranularity = pdev->info.compiler_info.sgpr_alloc_granularity,

      /* VGPR. */
      .vgprsPerSimd = pdev->info.compiler_info.num_physical_wave64_vgprs_per_simd,
      .minVgprAllocation = pdev->info.compiler_info.min_wave64_vgpr_alloc,
      .maxVgprAllocation = pdev->info.compiler_info.max_vgpr_alloc,
      .vgprAllocationGranularity = pdev->info.compiler_info.wave64_vgpr_alloc_granularity,

      /* VK_AMD_shader_core_properties2 */
      .shaderCoreFeatures = 0,
      .activeComputeUnitCount = pdev->info.num_cu,

      /* VK_EXT_conservative_rasterization */
      .primitiveOverestimationSize = 0,
      .maxExtraPrimitiveOverestimationSize = 0,
      .extraPrimitiveOverestimationSizeGranularity = 0,
      .primitiveUnderestimation = true,
      .conservativePointAndLineRasterization = false,
      .degenerateTrianglesRasterized = true,
      .degenerateLinesRasterized = false,
      .fullyCoveredFragmentShaderInputVariable = true,
      .conservativeRasterizationPostDepthCoverage =
         pdev->info.gfx_level >= GFX10 &&
         /* The combination of VRS + underestimate conservative rasterization + post depth coverage
          * seem to not behave correctly on few RDNA2 GPUs. It might be similar to
          * has_vrs_ds_export_bug but this isn't documented anywhere. Be conservative here.
          */
         pdev->info.family != CHIP_NAVI21 && pdev->info.family != CHIP_NAVI22 && pdev->info.family != CHIP_VANGOGH,

#ifndef _WIN32
      /* VK_EXT_pci_bus_info */
      .pciDomain = pdev->bus_info.domain,
      .pciBus = pdev->bus_info.bus,
      .pciDevice = pdev->bus_info.dev,
      .pciFunction = pdev->bus_info.func,
#endif

      /* VK_EXT_transform_feedback */
      .maxTransformFeedbackStreams = MAX_SO_STREAMS,
      .maxTransformFeedbackBuffers = MAX_SO_BUFFERS,
      .maxTransformFeedbackBufferSize = UINT32_MAX,
      .maxTransformFeedbackStreamDataSize = 512,
      .maxTransformFeedbackBufferDataSize = 512,
      .maxTransformFeedbackBufferDataStride = 512,
      .transformFeedbackQueries = true,
      .transformFeedbackStreamsLinesTriangles = true,
      .transformFeedbackRasterizationStreamSelect = false,
      .transformFeedbackDraw = true,

      /* VK_EXT_sample_locations */
      .sampleLocationSampleCounts = (pdev->info.gfx_level >= GFX10 ? VK_SAMPLE_COUNT_1_BIT : 0) |
                                    VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT |
                                    (pdev->info.gfx11_shader_core ? 0 : VK_SAMPLE_COUNT_8_BIT),
      .maxSampleLocationGridSize = (VkExtent2D){2, 2},
      .sampleLocationCoordinateRange = {0.0f, 0.9375f},
      .sampleLocationSubPixelBits = 4,
      .variableSampleLocations = true,

      /* VK_KHR_robustness2 */
      .robustStorageBufferAccessSizeAlignment = 4,
      .robustUniformBufferAccessSizeAlignment = 4,

      /* VK_EXT_custom_border_color */
      .maxCustomBorderColorSamplers = RADV_BORDER_COLOR_COUNT,

      /* VK_KHR_fragment_shading_rate */
      .minFragmentShadingRateAttachmentTexelSize = vrs_texel_extent,
      .maxFragmentShadingRateAttachmentTexelSize = vrs_texel_extent,
      .maxFragmentShadingRateAttachmentTexelSizeAspectRatio = 1,
      .primitiveFragmentShadingRateWithMultipleViewports = true,
      .layeredShadingRateAttachments = false,
      .fragmentShadingRateNonTrivialCombinerOps = true,
      .maxFragmentSize = (VkExtent2D){2, 2},
      .maxFragmentSizeAspectRatio = 2,
      .maxFragmentShadingRateCoverageSamples = pdev->info.gfx_level >= GFX12 ? 16 : 32,
      .maxFragmentShadingRateRasterizationSamples =
         pdev->info.gfx_level >= GFX12 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_8_BIT,
      .fragmentShadingRateWithShaderDepthStencilWrites = !pdev->info.has_vrs_ds_export_bug,
      .fragmentShadingRateWithSampleMask = true,
      .fragmentShadingRateWithShaderSampleMask = false,
      .fragmentShadingRateWithConservativeRasterization = true,
      .fragmentShadingRateWithFragmentShaderInterlock = pdev->info.gfx_level >= GFX11 && radv_has_pops(pdev),
      .fragmentShadingRateWithCustomSampleLocations = true,
      .fragmentShadingRateStrictMultiplyCombiner = true,

      /* VK_EXT_provoking_vertex */
      .provokingVertexModePerPipeline = true,
      .transformFeedbackPreservesTriangleFanProvokingVertex = true,

      /* VK_KHR_acceleration_structure */
      .maxGeometryCount = (1 << 24) - 1,
      .maxInstanceCount = (1 << 24) - 1,
      .maxPrimitiveCount = (1 << 29) - 1,
      .maxPerStageDescriptorAccelerationStructures = max_descriptor_set_size,
      .maxPerStageDescriptorUpdateAfterBindAccelerationStructures = max_descriptor_set_size,
      .maxDescriptorSetAccelerationStructures = max_descriptor_set_size,
      .maxDescriptorSetUpdateAfterBindAccelerationStructures = max_descriptor_set_size,
      /* Technically we can work with 128-byte alignment, but DOOM: The Dark Ages breaks if
       * the alignment is lower than this.
       */
      .minAccelerationStructureScratchOffsetAlignment = 256,

      /* VK_EXT_multi_draw */
      .maxMultiDrawCount = 2048,

      /* VK_KHR_ray_tracing_pipeline */
      .shaderGroupHandleSize = RADV_RT_HANDLE_SIZE,
      .maxRayRecursionDepth = 31,    /* Minimum allowed for DXR. */
      .maxShaderGroupStride = 16384, /* dummy */
      /* This isn't strictly necessary, but Doom Eternal breaks if the
       * alignment is any lower. */
      .shaderGroupBaseAlignment = RADV_RT_HANDLE_SIZE,
      .shaderGroupHandleCaptureReplaySize = sizeof(struct radv_rt_capture_replay_handle),
      .maxRayDispatchInvocationCount = 1 << 30, /* Required limit. */
      .shaderGroupHandleAlignment = 16,
      .maxRayHitAttributeSize = RADV_MAX_HIT_ATTRIB_SIZE,

      /* VK_KHR_performance_query */
      .allowCommandBufferQueryCopies = false,

      /* VK_EXT_graphics_pipeline_library */
      .graphicsPipelineLibraryFastLinking = true,
      .graphicsPipelineLibraryIndependentInterpolationDecoration = true,

      /* VK_EXT_mesh_shader */
      .maxTaskWorkGroupTotalCount = 4194304, /* 2^22 min required */
      .maxTaskWorkGroupCount = {65535, 65535, 65535},
      .maxTaskWorkGroupInvocations = 1024,
      .maxTaskWorkGroupSize = {1024, 1024, 1024},
      .maxTaskPayloadSize = 16384, /* 16K min required */
      .maxTaskSharedMemorySize = 65536,
      .maxTaskPayloadAndSharedMemorySize = 65536,

      .maxMeshWorkGroupTotalCount = 4194304, /* 2^22 min required */
      .maxMeshWorkGroupCount = {65535, 65535, 65535},
      .maxMeshWorkGroupInvocations = 256, /* Max NGG HW limit */
      .maxMeshWorkGroupSize = {256, 256, 256},
      .maxMeshOutputMemorySize = 32 * 1024,                   /* 32K min required */
      .maxMeshSharedMemorySize = 28672,                       /* 28K min required */
      .maxMeshPayloadAndSharedMemorySize = 16384 + 28672,     /* 28K min required */
      .maxMeshPayloadAndOutputMemorySize = 16384 + 32 * 1024, /* 47K min required */
      .maxMeshOutputComponents = 128,                         /* 32x vec4 min required */
      .maxMeshOutputVertices = 256,
      .maxMeshOutputPrimitives = 256,
      .maxMeshOutputLayers = 8,
      .maxMeshMultiviewViewCount = AC_MULTIVIEW_MAX_VIEWS,
      .meshOutputPerVertexGranularity = 1,
      .meshOutputPerPrimitiveGranularity = 1,

      .maxPreferredTaskWorkGroupInvocations = 64,
      .maxPreferredMeshWorkGroupInvocations = 128,
      .prefersLocalInvocationVertexOutput = true,
      .prefersLocalInvocationPrimitiveOutput = true,
      .prefersCompactVertexOutput = true,
      .prefersCompactPrimitiveOutput = false,

      /* VK_EXT_extended_dynamic_state3 */
      .dynamicPrimitiveTopologyUnrestricted = false,

      /* VK_EXT_descriptor_buffer */
      .combinedImageSamplerDescriptorSingleArray = true,
      .bufferlessPushDescriptors = true,
      .allowSamplerImageViewPostSubmitCreation = false,
      .descriptorBufferOffsetAlignment = 4,
      .maxDescriptorBufferBindings = MAX_SETS,
      .maxResourceDescriptorBufferBindings = MAX_SETS,
      .maxSamplerDescriptorBufferBindings = MAX_SETS,
      .maxEmbeddedImmutableSamplerBindings = MAX_SETS,
      .maxEmbeddedImmutableSamplers = radv_max_descriptor_set_size(),
      /* No data required for capture/replay (except for sparse buffers/images) but these values
       * need to be non-zero.
       */
      .bufferCaptureReplayDescriptorDataSize = 8,
      .imageCaptureReplayDescriptorDataSize = 8,
      .imageViewCaptureReplayDescriptorDataSize = 1,
      .samplerCaptureReplayDescriptorDataSize = 4,
      .accelerationStructureCaptureReplayDescriptorDataSize = 1,
      .EDBsamplerDescriptorSize = RADV_SAMPLER_DESC_SIZE,
      .combinedImageSamplerDescriptorSize = radv_get_combined_image_sampler_desc_size(pdev),
      .sampledImageDescriptorSize = radv_get_sampled_image_desc_size(pdev),
      .storageImageDescriptorSize = RADV_STORAGE_IMAGE_DESC_SIZE,
      .uniformTexelBufferDescriptorSize = RADV_BUFFER_DESC_SIZE,
      .robustUniformTexelBufferDescriptorSize = RADV_BUFFER_DESC_SIZE,
      .storageTexelBufferDescriptorSize = RADV_BUFFER_DESC_SIZE,
      .robustStorageTexelBufferDescriptorSize = RADV_BUFFER_DESC_SIZE,
      .uniformBufferDescriptorSize = RADV_BUFFER_DESC_SIZE,
      .robustUniformBufferDescriptorSize = RADV_BUFFER_DESC_SIZE,
      .storageBufferDescriptorSize = RADV_BUFFER_DESC_SIZE,
      .robustStorageBufferDescriptorSize = RADV_BUFFER_DESC_SIZE,
      .inputAttachmentDescriptorSize = radv_get_sampled_image_desc_size(pdev),
      .accelerationStructureDescriptorSize = RADV_ACCEL_STRUCT_DESC_SIZE,
      .maxSamplerDescriptorBufferRange = UINT32_MAX,
      .maxResourceDescriptorBufferRange = UINT32_MAX,
      .samplerDescriptorBufferAddressSpaceSize = RADV_MAX_MEMORY_ALLOCATION_SIZE,
      .resourceDescriptorBufferAddressSpaceSize = RADV_MAX_MEMORY_ALLOCATION_SIZE,
      .descriptorBufferAddressSpaceSize = RADV_MAX_MEMORY_ALLOCATION_SIZE,

      /* VK_KHR_fragment_shader_barycentric */
      .triStripVertexOrderIndependentOfProvokingVertex = false,

      /* VK_EXT_pipeline_robustness */
      .defaultRobustnessStorageBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS,
      .defaultRobustnessUniformBuffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS,
      .defaultRobustnessVertexInputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .defaultRobustnessImages = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,

      /* VK_KHR_cooperative_matrix */
      .cooperativeMatrixSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT,

      /* VK_EXT_map_memory_placed */
      .minPlacedMemoryMapAlignment = os_page_size,

      /* VK_EXT_nested_command_buffer */
      .maxCommandBufferNestingLevel = UINT32_MAX,

      /* VK_EXT_legacy_vertex_attributes */
      .nativeUnalignedPerformance = false,

      /* VK_MESA_image_alignment_control */
      .supportedImageAlignmentMask = (4 * 1024) | (64 * 1024) | (gfx11plus ? 256 * 1024 : 0),

      /* VK_KHR_maintenance7 */
      .robustFragmentShadingRateAttachmentAccess = true,
      .separateDepthStencilAttachmentAccess = true,
      .maxDescriptorSetTotalUniformBuffersDynamic = MAX_DYNAMIC_UNIFORM_BUFFERS,
      .maxDescriptorSetTotalStorageBuffersDynamic = MAX_DYNAMIC_STORAGE_BUFFERS,
      .maxDescriptorSetTotalBuffersDynamic = MAX_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = MAX_DYNAMIC_UNIFORM_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = MAX_DYNAMIC_STORAGE_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = MAX_DYNAMIC_BUFFERS,

      /* VK_KHR_pipeline_binary */
      .pipelineBinaryInternalCache = true,
      .pipelineBinaryInternalCacheControl = true,
      .pipelineBinaryPrefersInternalCache = false,
      .pipelineBinaryPrecompiledInternalCache = false,
      .pipelineBinaryCompressedData = false,

      /* VK_KHR_compute_shader_derivatives */
      .meshAndTaskShaderDerivatives = radv_taskmesh_enabled(pdev),

      /* VK_EXT_device_generated_commands */
      .maxIndirectPipelineCount = 4096,
      .maxIndirectShaderObjectCount = 4096,
      .maxIndirectSequenceCount = 1048576,
      .maxIndirectCommandsTokenCount = 128,
      .maxIndirectCommandsTokenOffset = 2047,
      .maxIndirectCommandsIndirectStride = 2048,
      .supportedIndirectCommandsInputModes = VK_INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT |
                                             VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT,
      .supportedIndirectCommandsShaderStages =
         VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT | taskmesh_stages | rt_stages,
      .supportedIndirectCommandsShaderStagesPipelineBinding = VK_SHADER_STAGE_COMPUTE_BIT,
      .supportedIndirectCommandsShaderStagesShaderBinding = VK_SHADER_STAGE_COMPUTE_BIT,
      .deviceGeneratedCommandsTransformFeedback = true,
      .deviceGeneratedCommandsMultiDrawIndirectCount = true,

      /* VK_KHR_maintenance9 */
      .image2DViewOf3DSparse = enable_sparse && pdev->info.has_sparse_image_3d,
      .defaultVertexAttributeValue = VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ZERO_KHR,

      /* VK_NV_cooperative_matrix2 */
      .cooperativeMatrixFlexibleDimensionsMaxDimension = 1024,

      /* VK_KHR_maintenance10 */
      .rgba4OpaqueBlackSwizzled = true,
      .resolveSrgbFormatAppliesTransferFunction = true,
      .resolveSrgbFormatSupportsTransferFunctionControl = true,

      /* VK_KHR_copy_memory_indirect */
      .supportedQueues = copy_memory_indirect_queues,

      /* VK_EXT_descriptor_heap */
      .samplerHeapAlignment = 4,
      .resourceHeapAlignment = 4,
      .maxSamplerHeapSize = ~0,
      .maxResourceHeapSize = ~0,
      .minSamplerHeapReservedRange = 0,
      .minSamplerHeapReservedRangeWithEmbedded = 0,
      .minResourceHeapReservedRange = 0,
      .samplerDescriptorSize = RADV_SAMPLER_DESC_SIZE,
      .imageDescriptorSize = radv_get_sampled_image_desc_size(pdev),
      .bufferDescriptorSize = RADV_BUFFER_DESC_SIZE,
      .samplerDescriptorAlignment = 4,
      .imageDescriptorAlignment = 4,
      .bufferDescriptorAlignment = 4,
      .maxPushDataSize = MAX_PUSH_CONSTANTS_SIZE,
      .imageCaptureReplayOpaqueDataSize = 8,
      .maxDescriptorHeapEmbeddedSamplers = 2048,
      .samplerYcbcrConversionCount = 3,
      .sparseDescriptorHeaps = false,
      .protectedDescriptorHeaps = false,

      /* VK_KHR_device_fault */
      .maxDeviceFaultCount = 1,

      /* VK_KHR_shader_abort */
      .maxShaderAbortMessageSize = RADV_MAX_SHADER_ABORT_MESSAGE_SIZE,

      /* VK_EXT_shader_split_barrier */
      .splitBarrierReservedSharedMemory = 0,

      /* VK_KHR_maintenance12 */
      .maxInputAttachmentIndex = ~0,
   };

   struct vk_properties *p = &pdev->vk.properties;

   if (strlen(pdev->drirc.debug.force_vk_devicename) > 0) {
      snprintf(p->deviceName, sizeof(p->deviceName), "%s", pdev->drirc.debug.force_vk_devicename);
   } else {
      strcpy(p->deviceName, pdev->marketing_name);
   }
   memcpy(p->pipelineCacheUUID, pdev->cache_uuid, VK_UUID_SIZE);

   memcpy(p->deviceUUID, pdev->device_uuid, VK_UUID_SIZE);
   memcpy(p->driverUUID, pdev->driver_uuid, VK_UUID_SIZE);
   memset(p->deviceLUID, 0, VK_LUID_SIZE);

   snprintf(p->driverName, VK_MAX_DRIVER_NAME_SIZE, "radv");
   snprintf(p->driverInfo, VK_MAX_DRIVER_INFO_SIZE, "Mesa " PACKAGE_VERSION MESA_GIT_SHA1 "%s",
            radv_get_compiler_string(pdev));

   p->conformanceVersion = (VkConformanceVersion){
      .major = 1,
      .minor = 4,
      .subminor = 5,
      .patch = 3,
   };

   /* VK_EXT_host_image_copy */
   static const VkImageLayout supported_layouts[] = {
      VK_IMAGE_LAYOUT_UNDEFINED,
      VK_IMAGE_LAYOUT_GENERAL,
      VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      VK_IMAGE_LAYOUT_PREINITIALIZED,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
      VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
      VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ,
      VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
      VK_IMAGE_LAYOUT_VIDEO_DECODE_DST_KHR,
      VK_IMAGE_LAYOUT_VIDEO_DECODE_SRC_KHR,
      VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
      VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
      VK_IMAGE_LAYOUT_VIDEO_ENCODE_DST_KHR,
      VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR,
      VK_IMAGE_LAYOUT_VIDEO_ENCODE_DPB_KHR,
      VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT,
      VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT,
      VK_IMAGE_LAYOUT_VIDEO_ENCODE_QUANTIZATION_MAP_KHR,
   };

   p->copySrcLayoutCount = ARRAY_SIZE(supported_layouts);
   p->pCopySrcLayouts = (VkImageLayout *)supported_layouts;
   p->copyDstLayoutCount = ARRAY_SIZE(supported_layouts);
   p->pCopyDstLayouts = (VkImageLayout *)supported_layouts;
   memcpy(p->optimalTilingLayoutUUID, pdev->optimal_tiling_layout_uuid, VK_UUID_SIZE);
   p->identicalMemoryTypeRequirements = false;

   /* VK_EXT_physical_device_drm */
#ifndef _WIN32
   if (pdev->available_nodes & (1 << DRM_NODE_PRIMARY)) {
      p->drmHasPrimary = true;
      p->drmPrimaryMajor = (int64_t)major(pdev->primary_devid);
      p->drmPrimaryMinor = (int64_t)minor(pdev->primary_devid);
   } else {
      p->drmHasPrimary = false;
   }
   if (pdev->available_nodes & (1 << DRM_NODE_RENDER)) {
      p->drmHasRender = true;
      p->drmRenderMajor = (int64_t)major(pdev->render_devid);
      p->drmRenderMinor = (int64_t)minor(pdev->render_devid);
   } else {
      p->drmHasRender = false;
   }
#endif

   /* VK_EXT_shader_module_identifier */
   STATIC_ASSERT(sizeof(vk_shaderModuleIdentifierAlgorithmUUID) == sizeof(p->shaderModuleIdentifierAlgorithmUUID));
   memcpy(p->shaderModuleIdentifierAlgorithmUUID, vk_shaderModuleIdentifierAlgorithmUUID,
          sizeof(p->shaderModuleIdentifierAlgorithmUUID));

   /* VK_EXT_shader_object */
   radv_device_get_cache_uuid(pdev, p->shaderBinaryUUID);
   p->shaderBinaryVersion = 1;
}

static bool
radv_is_gpu_supported(const struct radeon_info *info)
{
   /* AMD CDNA isn't supported. */
   if (info->gfx_level == GFX9 && !info->has_graphics)
      return false;

   /* Unknown GPU generations aren't supported. */
   if (info->gfx_level > GFX12)
      return false;

   return true;
}

void
radv_physical_device_destroy(struct vk_physical_device *vk_device)
{
   struct radv_physical_device *pdev = container_of(vk_device, struct radv_physical_device, vk);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   driDestroyOptionCache(&pdev->drirc.options);
   driDestroyOptionInfo(&pdev->drirc.available_options);

   radv_finish_wsi(pdev);
   ac_destroy_perfcounters(&pdev->ac_perfcounters);
   free(pdev->perfcounters);
   if (pdev->addrlib)
      ac_addrlib_destroy(pdev->addrlib);
   disk_cache_destroy(pdev->vk.disk_cache);
   disk_cache_destroy(pdev->disk_cache_meta);
   if (pdev->wsi_master_fd != -1)
      close(pdev->wsi_master_fd);
   if (pdev->wsi_syncobj_fd != -1)
      close(pdev->wsi_syncobj_fd);
   simple_mtx_destroy(&pdev->drm_device_mtx);
#ifndef _WIN32
   if (pdev->drm_device)
      ac_drm_device_deinitialize(pdev->drm_device);
#endif
   vk_physical_device_finish(&pdev->vk);
   vk_free(&instance->vk.alloc, pdev);
}

// clang-format off
static const uint32_t driconf_device_versions[] = {
   [GFX6] = 60,
   [GFX7] = 70,
   [GFX8] = 80,
   [GFX9] = 90,
   [GFX10] = 100,
   [GFX10_3] = 103,
   [GFX11] = 110,
   [GFX11_5] = 115,
   [GFX11_7] = 117,
   [GFX12] = 120,
   [GFX12_1] = 121,
};
// clang-format on

static uint32_t
radv_get_driconf_device_version(const struct radv_physical_device *pdev)
{
   assert(pdev->info.gfx_level < ARRAY_SIZE(driconf_device_versions));
   uint32_t device_version = driconf_device_versions[pdev->info.gfx_level];
   assert(device_version != 0 && "Unknown gfx_level for the driconf device version");
   return device_version;
}

static void
radv_init_dri_options(struct radv_physical_device *pdev)
{
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   const uint32_t device_version = radv_get_driconf_device_version(pdev);
   struct radv_drirc *drirc = &pdev->drirc;

   radv_parse_dri_options(drirc, &(driConfigFileParseParams){
                                    .driverName = "radv",
                                    .deviceVersion = device_version,
                                    .applicationName = instance->vk.app_info.app_name,
                                    .applicationVersion = instance->vk.app_info.app_version,
                                    .engineName = instance->vk.app_info.engine_name,
                                    .engineVersion = instance->vk.app_info.engine_version,
                                 });

   if (instance->vk.app_info.engine_name && !strcmp(instance->vk.app_info.engine_name, "DXVK")) {
      /* Since 2.3.1+, DXVK uses the application version to notify the driver about D3D9. */
      const bool is_d3d9 = instance->vk.app_info.app_version & 0x1;

      drirc->debug.disable_trunc_coord &= !is_d3d9;
   }
}

static VkResult
radv_physical_device_try_create(struct radv_instance *instance, drmDevicePtr drm_device,
                                struct radv_physical_device **pdev_out)
{
#ifdef _WIN32
   assert(drm_device == NULL);
   return VK_ERROR_INCOMPATIBLE_DRIVER;
#else
   VkResult result;
   int fd = -1;
   const char *path = drm_device->nodes[DRM_NODE_RENDER];
   enum radv_drm_device_type drm_device_type;
   drmVersionPtr version;

   fd = open(path, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      return vk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER, "Could not open device %s: %m", path);
   }

   version = drmGetVersion(fd);
   if (!version) {
      close(fd);

      return vk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER,
                       "Could not get the kernel driver version for device %s: %m", path);
   }

   if (!strcmp(version->name, "amdgpu")) {
      drm_device_type = RADV_DRM_DEVICE_AMDGPU;
#ifdef HAVE_AMDGPU_VIRTIO
      if (debug_get_bool_option("AMD_FORCE_VPIPE", false)) {
         drm_device_type = RADV_DRM_DEVICE_AMDGPU_VPIPE;
         close(fd);
         fd = -1;
      }
#endif
   } else
#ifdef HAVE_AMDGPU_VIRTIO
      if (!strcmp(version->name, "virtio_gpu")) {
      drm_device_type = RADV_DRM_DEVICE_VIRTIO;
   } else
#endif
   {
      drmFreeVersion(version);
      close(fd);

      return vk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER, "Device '%s' is not using the AMDGPU kernel driver: %m",
                       path);
   }
   drmFreeVersion(version);

   if (RADV_DEBUG(instance, STARTUP))
      fprintf(stderr, "radv: info: Found device '%s'.\n", path);

   struct radv_physical_device *pdev =
      vk_zalloc2(&instance->vk.alloc, NULL, sizeof(*pdev), 8, VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!pdev) {
      result = vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_fd;
   }

   pdev->wsi_master_fd = -1;
   pdev->wsi_syncobj_fd = -1;

   simple_mtx_init(&pdev->drm_device_mtx, mtx_plain);

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(&dispatch_table, &radv_physical_device_entrypoints, true);
   vk_physical_device_dispatch_table_from_entrypoints(&dispatch_table, &wsi_physical_device_entrypoints, false);

   result = vk_physical_device_init(&pdev->vk, &instance->vk, NULL, NULL, NULL, &dispatch_table);
   if (result != VK_SUCCESS) {
      goto fail;
   }

   pdev->drm_device_type = drm_device_type;

   const bool is_virtio =
      pdev->drm_device_type == RADV_DRM_DEVICE_AMDGPU_VPIPE || pdev->drm_device_type == RADV_DRM_DEVICE_VIRTIO;

   struct radeon_winsys_info winsys_info;

   result = radv_amdgpu_winsys_query_info(fd, instance->debug_flags, is_virtio, &winsys_info);
   if (result != VK_SUCCESS) {
      result = vk_errorf(instance, result, "failed to query GPU info");
      goto fail;
   }

   memcpy(&pdev->info, &winsys_info.base, sizeof(pdev->info));
   memcpy(&pdev->syncobj_sync_type, &winsys_info.syncobj_sync_type, sizeof(pdev->syncobj_sync_type));

   for (uint32_t p = RADEON_CTX_PRIORITY_LOW; p <= RADEON_CTX_PRIORITY_REALTIME; p++) {
      if (winsys_info.global_priority_mask & BITFIELD_BIT(p))
         pdev->global_priority_mask |= radeon_to_vk_priority(p);
   }

   radv_init_dri_options(pdev);

   int num_sync_types = 0;
   if (pdev->syncobj_sync_type.features) {
      if (!pdev->info.has_timeline_syncobj && pdev->syncobj_sync_type.features & VK_SYNC_FEATURE_TIMELINE) {
         pdev->syncobj_sync_type.get_value = NULL;
         pdev->syncobj_sync_type.features &= ~VK_SYNC_FEATURE_TIMELINE;
      }
      pdev->sync_types[num_sync_types++] = &pdev->syncobj_sync_type;
      if (!(pdev->syncobj_sync_type.features & VK_SYNC_FEATURE_TIMELINE)) {
         pdev->emulated_timeline_sync_type = vk_sync_timeline_get_type(&pdev->syncobj_sync_type);
         pdev->sync_types[num_sync_types++] = &pdev->emulated_timeline_sync_type.sync;
      }
   }
   pdev->sync_types[num_sync_types++] = NULL;
   pdev->vk.supported_sync_types = pdev->sync_types;

   if (instance->vk.enabled_extensions.KHR_display) {
      pdev->wsi_master_fd = open(drm_device->nodes[DRM_NODE_PRIMARY], O_RDWR | O_CLOEXEC);
      if (pdev->wsi_master_fd >= 0) {
         uint32_t accel_working = 0;
         struct drm_amdgpu_info request = {.return_pointer = (uintptr_t)&accel_working,
                                           .return_size = sizeof(accel_working),
                                           .query = AMDGPU_INFO_ACCEL_WORKING};

         if (drm_ioctl_write(pdev->wsi_master_fd, DRM_AMDGPU_INFO, &request, sizeof(struct drm_amdgpu_info)) < 0 ||
             !accel_working) {
            close(pdev->wsi_master_fd);
            pdev->wsi_master_fd = -1;
         }
      }

      if (fd != -1)
         pdev->wsi_syncobj_fd = os_dupfd_cloexec(fd);
   }

   /* Allow all devices on a virtual winsys, otherwise do a basic support check. */
   if (!radv_is_gpu_supported(&pdev->info)) {
      if (RADV_DEBUG(instance, STARTUP))
         fprintf(stderr, "radv: info: device '%s' is not supported by RADV.\n", ac_get_family_name(pdev->info.family));
      result = VK_ERROR_INCOMPATIBLE_DRIVER;
      goto fail;
   }

   /* Vulkan requires either gfx or compute queues to be available.
    * Fail initialization if neither are present (e.g., decode-only configurations).
    */
   if (!pdev->info.ip[AMD_IP_GFX].num_queues && !pdev->info.ip[AMD_IP_COMPUTE].num_queues) {
      if (RADV_DEBUG(instance, STARTUP))
         fprintf(stderr, "radv: info: device '%s' has no gfx or compute queues available.\n",
                 ac_get_family_name(pdev->info.family));
      result = VK_ERROR_INCOMPATIBLE_DRIVER;
      goto fail;
   }

   pdev->addrlib = ac_addrlib_create(&pdev->info, &pdev->info.max_alignment);
   if (!pdev->addrlib) {
      result = VK_ERROR_INITIALIZATION_FAILED;
      goto fail;
   }

   pdev->use_llvm = RADV_DEBUG(instance, LLVM);
#if !AMD_LLVM_AVAILABLE
   if (pdev->use_llvm) {
      fprintf(stderr, "ERROR: LLVM compiler backend selected for radv, but LLVM support was not "
                      "enabled at build time.\n");
      abort();
   }
#elif NDEBUG
   if (pdev->use_llvm) {
      fprintf(stderr, "ERROR: The LLVM compiler backend is only for debugging and not supported "
                      "in release builds of RADV!\n");
      pdev->use_llvm = false;
   }
#endif

#if DETECT_OS_ANDROID
   pdev->emulate_etc2 = !pdev->info.has_etc_support;
   /* BC4-BC7 GPU decode (radv_meta_bc_decode.c). Apps that re-upload every frame (Eden) can drown
    * the GPU in decode dispatches; disabling makes them use BC1/BC3, decoded in hardware.
    * RADV_XCLIPSE_NO_BC_EMU=1 or setprop debug.radv_xclipse_no_bc_emu 1. */
   pdev->emulate_bc =
      pdev->info.gfx11_shader_core && !radv_xclipse_flag("RADV_XCLIPSE_NO_BC_EMU", "radv_xclipse_no_bc_emu");
   pdev->xclipse_bc5_alias =
      pdev->emulate_bc && !radv_xclipse_flag_off("RADV_XCLIPSE_BC5_ALIAS", "radv_xclipse_bc5_alias");
   pdev->xclipse_bc7_alias =
      pdev->emulate_bc && !radv_xclipse_flag_off("RADV_XCLIPSE_BC7_ALIAS", "radv_xclipse_bc7_alias");
   pdev->xclipse_dcc = pdev->info.gfx11_shader_core && !radv_xclipse_flag_off("RADV_XCLIPSE_DCC", "radv_xclipse_dcc");
   pdev->xclipse_dcc_small =
      pdev->xclipse_dcc && !radv_xclipse_flag_off("RADV_XCLIPSE_DCC_SMALL", "radv_xclipse_dcc_small");
   pdev->xclipse_llc = pdev->info.xclipse_model == AC_XCLIPSE_960 &&
                       radv_xclipse_flag("RADV_XCLIPSE_LLC", "radv_xclipse_llc");
   pdev->xclipse_antilag = pdev->info.xclipse_model != AC_XCLIPSE_NONE &&
                           radv_xclipse_flag("RADV_XCLIPSE_ANTILAG", "radv_xclipse_antilag");
   pdev->xclipse_fg = pdev->info.xclipse_model != AC_XCLIPSE_NONE &&
                      radv_xclipse_flag("RADV_XCLIPSE_FG", "radv_xclipse_fg");
   /* The texture unit decodes ASTC and ETC2/EAC in hardware (codes measured, see
    * ac_xclipse_astc_img_format() and ac_xclipse_etc2_img_format()), so neither is emulated. */
   pdev->xclipse_native_astc = pdev->info.gfx11_shader_core;
   pdev->emulate_astc = !pdev->xclipse_native_astc;
   pdev->xclipse_native_etc2 = pdev->info.gfx11_shader_core;
   if (pdev->xclipse_native_etc2)
      pdev->emulate_etc2 = false;
#else
   pdev->emulate_etc2 = !pdev->info.has_etc_support && pdev->drirc.features.require_etc2;
   /* BC4-BC7 GPU decode, see above. */
   pdev->emulate_bc =
      pdev->info.gfx11_shader_core && !radv_xclipse_flag("RADV_XCLIPSE_NO_BC_EMU", "radv_xclipse_no_bc_emu");
   pdev->xclipse_bc5_alias =
      pdev->emulate_bc && !radv_xclipse_flag_off("RADV_XCLIPSE_BC5_ALIAS", "radv_xclipse_bc5_alias");
   pdev->xclipse_bc7_alias =
      pdev->emulate_bc && !radv_xclipse_flag_off("RADV_XCLIPSE_BC7_ALIAS", "radv_xclipse_bc7_alias");
   pdev->emulate_astc = pdev->drirc.features.require_astc;
#endif

   const char *name = ac_get_gpu_display_name(&pdev->info);
   snprintf(pdev->name, sizeof(pdev->name), "AMD RADV %s%s", name, radv_get_compiler_string(pdev));
   snprintf(pdev->marketing_name, sizeof(pdev->name), "%s (RADV %s%s)", pdev->info.marketing_name, name,
            radv_get_compiler_string(pdev));

   if (pdev->info.gfx_level >= GFX12)
      vk_warn_non_conformant_implementation("radv");

   radv_get_driver_uuid(&pdev->driver_uuid);
   radv_get_device_uuid(&pdev->info, &pdev->device_uuid);
   radv_get_optimal_tiling_layout_uuid(pdev, &pdev->optimal_tiling_layout_uuid);

   pdev->dcc_msaa_allowed = (instance->perftest_flags & RADV_PERFTEST_DCC_MSAA);

   /* Xclipse: FMASK + CMASK where ac_xclipse_fmask() says so (920, 960), else MSAA the GFX11 way with
    * planar fragments and no metadata. */
   pdev->use_fmask = pdev->info.compiler_info.has_fmask && !(RADV_DEBUG(instance, NO_FMASK)) &&
                     (!pdev->info.gfx11_shader_core || ac_xclipse_fmask(&pdev->info));

   pdev->force_64_byte_sampled_image = !pdev->use_fmask && pdev->drirc.debug.force_64_byte_sampled_image;

   pdev->use_hiz = !(RADV_DEBUG(instance, NO_HIZ));

   if (pdev->info.gfx_level == GFX12) {
      const char *gfx12_hiz_wa_str = pdev->drirc.performance.gfx12_hiz_wa;

      pdev->gfx12_hiz_wa = RADV_GFX12_HIZ_WA_FULL; /* Default */

      if (strlen(gfx12_hiz_wa_str) > 0) {
         if (!strcmp(gfx12_hiz_wa_str, "disabled")) {
            pdev->gfx12_hiz_wa = RADV_GFX12_HIZ_WA_DISABLED;
         } else if (!strcmp(gfx12_hiz_wa_str, "partial")) {
            pdev->gfx12_hiz_wa = RADV_GFX12_HIZ_WA_PARTIAL;
         } else if (!strcmp(gfx12_hiz_wa_str, "full")) {
            pdev->gfx12_hiz_wa = RADV_GFX12_HIZ_WA_FULL;
         } else if (!strcmp(gfx12_hiz_wa_str, "full_rez")) {
            pdev->gfx12_hiz_wa = RADV_GFX12_HIZ_WA_FULL_REZ;
         } else {
            fprintf(stderr, "radv: Invalid value found for radv_gfx12_hiz_wa. "
                            "Accepted values are: disabled, partial, full or full_rez.\n");
         }
      }
   }

   pdev->use_ngg =
      (pdev->info.gfx_level >= GFX10 && pdev->info.family != CHIP_NAVI14 && !(RADV_DEBUG(instance, NO_NGG))) ||
      pdev->info.gfx_level >= GFX11;

   /* TODO: Investigate if NGG culling helps on GFX11. Xclipse: off unless RADV_PERFTEST=nggc. It
    * lost to no culling on the 920 and the 940 except with few, huge draws (2000 draws x 400 tris
    * half back-facing: 2.21 vs 1.19 ms on the 920, 2.34 vs 0.73 ms on the 940), and on the 920 it
    * also needs a VGT_FLUSH per draw (radv_before_draw). */
   pdev->use_ngg_culling = pdev->use_ngg &&
                           (pdev->info.gfx_level == GFX10 ||
                            (pdev->info.gfx_level == GFX10_3 && pdev->info.family != CHIP_RAPHAEL_MENDOCINO &&
                             pdev->info.xclipse_model == AC_XCLIPSE_NONE) ||
                            instance->perftest_flags & RADV_PERFTEST_NGGC) &&
                           !(RADV_DEBUG(instance, NO_NGGC));

   pdev->emulate_ngg_gs_query_pipeline_stat = pdev->use_ngg && pdev->info.gfx_level < GFX11;

   /* Xclipse: GDS atomics from NGG shaders hang the GPU, so use the GFX11
    * memory counters. Must match shader_query_mem in radv_shader_args.c. */
   pdev->shader_query_mem = pdev->info.gfx_level >= GFX11 || pdev->info.gfx11_shader_core;

   pdev->emulate_mesh_shader_queries = pdev->info.gfx_level == GFX10_3;

   /* PKT3_LOAD_SH_REG_INDEX is supported on GFX8+, but it hangs with compute queues until GFX10.3. */
   pdev->load_grid_size_from_user_sgpr = pdev->info.gfx_level >= GFX10_3;

   /* It stalls the compute queue of the Xclipse chips too, until the kernel cancels the submission: every
    * indirect dispatch there whose shader reads the group count was lost (CTS compute.*.indirect_dispatch,
    * 920 and 550), and COPY_DATA from memory to the registers has no effect on that queue. Compute shaders
    * get the address of the group count instead. Task shaders run on the graphics queue and keep it in
    * SGPRs. */
   if (pdev->info.xclipse_model != AC_XCLIPSE_NONE)
      pdev->load_grid_size_from_user_sgpr = false;
   pdev->xclipse_taskmesh_emul = pdev->info.xclipse_model != AC_XCLIPSE_NONE;
   /* 128-bit LDS loads: on the 920 one ds_read_b128 beats two ds_read_b64 at every lane stride
    * (probe/gfx/roofline: 4.43 -> 3.60 ms conflict-free, 8.71 -> 4.73 at stride 2, 17.3 -> 8.75 at
    * stride 4; the vendor driver gives 3.95 / 5.08 / 9.11). The 530 gains too: 13.4 -> 10.1 ms
    * conflict-free, 26.3 -> 13.4 at stride 2, 52.2 -> 26.4 at stride 4. The 940: 2.64 -> 2.1, 5.20 ->
    * 2.7-2.9, 10.3 -> 5.2-5.7 (vendor 2.21 / 2.88 / 5.44). The 950: 2.17 -> 1.73, 4.27 -> 2.32, 8.48 ->
    * 4.55 (vendor 2.13 / 2.79 / 4.95). The 550: 7.21 -> 5.42, 14.2 -> 7.26, 28.2 -> 14.25 (vendor 6.13 /
    * 7.88 / 14.86). The 540: 6.68 -> 5.02, 13.2 -> 6.72, 26.1 -> 13.2 (vendor 5.61 / 7.28 / 13.76). On by
    * default on these six, the models measured;
    * RADV_XCLIPSE_LDS128=0|1 / debug.radv_xclipse_lds128 overrides on any Xclipse. */
   const bool compute_tuned = pdev->info.xclipse_model == AC_XCLIPSE_920 ||
                              pdev->info.xclipse_model == AC_XCLIPSE_530 ||
                              pdev->info.xclipse_model == AC_XCLIPSE_540 ||
                              pdev->info.xclipse_model == AC_XCLIPSE_550 ||
                              pdev->info.xclipse_model == AC_XCLIPSE_940 || pdev->info.xclipse_model == AC_XCLIPSE_950;
   if (compute_tuned)
      pdev->xclipse_lds128 = !radv_xclipse_flag_off("RADV_XCLIPSE_LDS128", "radv_xclipse_lds128");
   else
      pdev->xclipse_lds128 = pdev->info.xclipse_model != AC_XCLIPSE_NONE &&
                             radv_xclipse_flag("RADV_XCLIPSE_LDS128", "radv_xclipse_lds128");
   /* Speculative LICM (descriptor loads out of loops whose body follows the exit test) and runtime
    * unroll of counted loops: roofline tex_point8 1.335 -> 1.074 ms (vendor 1.257), l2_rd 0.217 ->
    * 0.149 ms (vendor 0.206). On the 530: tex_point8 3.96 -> 3.24 ms, l2_rd 0.78 -> 0.44 ms. The
    * 530 halves streaming DRAM reads when a grid-stride walk is unrolled (dram_rd 6.8 -> 12.3 ms;
    * one wave's loads land in rows far apart), so there such loops are left alone
    * (key.xclipse_runroll_nostream) and dram_rd stays at 6.7 ms. The 920 shows no such loss.
    * Neither does the 940, where the unroll takes l2_rd 0.111 -> 0.088 ms, tex_bil16f 0.756 -> 0.646
    * (vendor 0.748) and tex_point8 0.670 -> 0.643 (vendor 0.673), nor the 950: l2_rd 0.093 -> 0.077
    * (vendor 0.140), tex_bil16f 0.80 -> 0.57 (vendor 0.73).
    * On the 550 l2_rd takes 0.42 -> 0.265 ms (vendor 0.366), tex_bil16f 2.7 -> 1.76 (2.28) and
    * tex_point8 2.08 -> 1.77 (2.01), but unrolled streaming loops cost it too (dram_rd 6.1 -> 6.7-7.1),
    * so it leaves them alone like the 530: 6.0 (vendor 7.0). The 540 likewise: l2_rd 0.40 -> 0.244
    * (vendor 0.375), tex_bil16f 2.83 -> 1.63 (2.25), tex_point8 1.95 -> 1.62 (1.78), dram_rd 6.4 -> 7.3
    * with streaming loops unrolled and 6.4 without.
    * On by default on the 920, 530, 540, 550, 940 and 950; RADV_XCLIPSE_LICM / RADV_XCLIPSE_RUNROLL = 0|1
    * (debug.radv_xclipse_licm / _runroll) override on any Xclipse. */
   if (compute_tuned) {
      pdev->xclipse_licm_spec = !radv_xclipse_flag_off("RADV_XCLIPSE_LICM", "radv_xclipse_licm");
      pdev->xclipse_runroll = !radv_xclipse_flag_off("RADV_XCLIPSE_RUNROLL", "radv_xclipse_runroll");
   } else {
      pdev->xclipse_licm_spec = pdev->info.xclipse_model != AC_XCLIPSE_NONE &&
                                radv_xclipse_flag("RADV_XCLIPSE_LICM", "radv_xclipse_licm");
      pdev->xclipse_runroll = pdev->info.xclipse_model != AC_XCLIPSE_NONE &&
                              radv_xclipse_flag("RADV_XCLIPSE_RUNROLL", "radv_xclipse_runroll");
   }
   /* Atomic-bound compute shaders at wave32 (radv_xclipse_atomic_bound()). 530 perfax: cs_atom
    * 34.3 -> 26.5 ms (vendor 30.2), cs_hist 11.7 -> 9.75 (vendor 10.6); compute ALU stays wave64,
    * which runs it at twice the rate (cs_calu 1.67 at wave64, 3.54 at wave32). Default on the 530;
    * RADV_XCLIPSE_CSATOMW32=0|1 / debug.radv_xclipse_csatomw32 overrides on any Xclipse. */
   if (pdev->info.xclipse_model == AC_XCLIPSE_530)
      pdev->xclipse_cs_atomic_w32 = !radv_xclipse_flag_off("RADV_XCLIPSE_CSATOMW32", "radv_xclipse_csatomw32");
   else
      pdev->xclipse_cs_atomic_w32 = pdev->info.xclipse_model != AC_XCLIPSE_NONE &&
                                    radv_xclipse_flag("RADV_XCLIPSE_CSATOMW32", "radv_xclipse_csatomw32");
   /* Scattered texture reads: the waves in flight compete for the small texture caches. perfgame ssao
    * (16 reads with a rotation per pixel), all 16 waves per SIMD -> this limit -> vendor, by radius:
    * 530 pixel (6)   4 px 2.60 -> 2.69 -> 2.72 ms, 12 px 3.61 -> 2.70 -> 3.03, 24 px  9.13 -> 5.28 -> 4.53
    * 530 compute (10)     5.04 -> 5.00 -> 5.86,          8.23 -> 5.97 -> 6.30,        16.9 -> 12.4 -> 10.4
    * 550 pixel (6)        1.42 -> 1.45 -> 1.52,          5.47 -> 1.48 -> 1.68,        10.0 -> 5.72 -> 5.44
    * 550 compute (4)      4.97 -> 4.07 -> 3.37,          10.1 -> 4.70 -> 3.67,        17.8 -> 8.64 -> 7.60
    * Below 10 waves the scheduler has the registers to join all the reads of a compute shader into one
    * clause, which costs the 530 more than the lower limit brings. Other shaders want all their waves.
    * The 550 also gains with fixed patterns, a disc of 32 reads: 12 pixels wide 5.30 -> 1.76 ms (2.59), 32
    * pixels 8.05 -> 6.47 (6.04), compute 14.1 -> 12.5 (12.3); 24 reads along a ray 3.56 -> 2.27 (2.34). The
    * other models are not measured with those. */
   switch (pdev->info.xclipse_model) {
   case AC_XCLIPSE_530:
      pdev->xclipse_scatter_waves = 6;
      pdev->xclipse_scatter_waves_cs = 10;
      break;
   case AC_XCLIPSE_550:
      pdev->xclipse_scatter_waves = 6;
      pdev->xclipse_scatter_waves_cs = 4;
      pdev->xclipse_scatter_fixed = true;
      break;
   default:
      break;
   }
   if (pdev->info.xclipse_model != AC_XCLIPSE_NONE) {
      pdev->xclipse_scatter_waves =
         CLAMP(debug_get_num_option("RADV_XCLIPSE_SCATTER_WAVES", pdev->xclipse_scatter_waves), 0, 15);
      pdev->xclipse_scatter_waves_cs =
         CLAMP(debug_get_num_option("RADV_XCLIPSE_SCATTER_WAVES_CS", pdev->xclipse_scatter_waves_cs), 0, 15);
   }
   /* 8-entry LDS traversal stack instead of 16 (probe/gfx/rtbench, 65536 tris x 16 instances,
    * 1024x1024): ray query primary 21.1 -> 15.6 ms (vendor 13.9), trace rays + shadow 34.3 -> 32.6.
    * 4 entries overflow too often, 32 halve occupancy; the vendor also sizes its LDS stack for
    * occupancy (EnableOptimalLdsStackSizeForUnified). Xclipse 940: ray query primary 11.5 -> 8.7 ms
    * (vendor 9.3), trace rays + shadow 18.9 -> 13.8 (vendor 36.3). Default on the 920 and 940;
    * RADV_XCLIPSE_RTSTACK8=0|1 / debug.radv_xclipse_rtstack8 overrides on any other Xclipse, but never on
    * the 950 and 960: rays lose hits with 8 entries and ds_bvh_stack_push8_pop2_rtn. */
   const bool rt_8_entries = pdev->info.xclipse_model == AC_XCLIPSE_920 || pdev->info.xclipse_model == AC_XCLIPSE_940;
   if (rt_8_entries)
      pdev->xclipse_rt_stack8 = !radv_xclipse_flag_off("RADV_XCLIPSE_RTSTACK8", "radv_xclipse_rtstack8");
   else
      pdev->xclipse_rt_stack8 = pdev->info.xclipse_model != AC_XCLIPSE_NONE && !radv_use_bvh_hp64(pdev) &&
                                radv_xclipse_flag("RADV_XCLIPSE_RTSTACK8", "radv_xclipse_rtstack8");
   /* The vendor gives pixel shaders with a ray query 8 LDS entries per lane too: EXTRA_LDS_SIZE = 2
    * (512-byte units) at wave32, 4 at wave64. probe/gfx/rtbench frag, 1024x1024: 18.1 -> 14.1 ms on
    * the 920 (vendor 13.5), 12.1 -> 9.3 ms on the 940. The 950 and 960 need 16 entries, like in compute
    * shaders; the vendor has EXTRA_LDS_SIZE = 8 at wave64 there. */
   if (rt_8_entries || radv_use_bvh_hp64(pdev))
      pdev->xclipse_ps_lds_stack = !radv_xclipse_flag_off("RADV_XCLIPSE_PSLDS", "radv_xclipse_pslds");
   else
      pdev->xclipse_ps_lds_stack =
         pdev->info.xclipse_model != AC_XCLIPSE_NONE && radv_xclipse_flag("RADV_XCLIPSE_PSLDS", "radv_xclipse_pslds");

   /* Box nodes with 8 children on the 960, like the vendor. rtbench, 65536 tris x 16 instances, 1024x1024: ray query
    * primary 4.24 -> 3.73 ms (vendor 3.67), 5 rays 14.5 -> 13.0 (13.3), trace rays + shadow 8.15 -> 6.36 (22.7).
    * RADV_XCLIPSE_BVH8=0 / debug.radv_xclipse_bvh8 goes back to the nodes with 4 children of the 950. Other models never
    * get them. */
   pdev->xclipse_bvh_hp64_wide = pdev->info.xclipse_model == AC_XCLIPSE_960 && radv_use_bvh_hp64(pdev) &&
                                 !radv_xclipse_flag_off("RADV_XCLIPSE_BVH8", "radv_xclipse_bvh8");

   /* The first f64 VALU instruction hangs the GPU on the Xclipse 920 and on the 940 (f64ops op 0,
    * v_cvt_f64_f32, one lane); the vendor hides shaderFloat64 on both. Lower fp64 to integer code on
    * every Xclipse: the other models are unmeasured and a hang costs far more than the slow path.
    * RADV_XCLIPSE_SOFT_FP64=0/1 overrides.
    */
   pdev->xclipse_soft_fp64 = pdev->info.xclipse_model != AC_XCLIPSE_NONE && !pdev->use_llvm;
   if (pdev->info.xclipse_model != AC_XCLIPSE_NONE && getenv("RADV_XCLIPSE_SOFT_FP64") &&
       getenv("RADV_XCLIPSE_SOFT_FP64")[0])
      pdev->xclipse_soft_fp64 = atoi(getenv("RADV_XCLIPSE_SOFT_FP64")) != 0 && !pdev->use_llvm;

   /* Determine the number of threads per wave for all stages. */
   pdev->cs_wave_size = 64;
   pdev->ps_wave_size = 64;
   pdev->ge_wave_size = 64;
   pdev->rt_wave_size = 64;

   if (pdev->info.gfx_level >= GFX10) {
      if (instance->perftest_flags & RADV_PERFTEST_CS_WAVE_32)
         pdev->cs_wave_size = 32;

      /* For pixel shaders, wave64 is recommended. */
      if (instance->perftest_flags & RADV_PERFTEST_PS_WAVE_32)
         pdev->ps_wave_size = 32;

      if (instance->perftest_flags & RADV_PERFTEST_GE_WAVE_32)
         pdev->ge_wave_size = 32;

      /* Default to 32 on RDNA as that gives better perf due to less issues with divergence.
       * On GFX12+, wave32 will also be required for a future dynamic VGPR allocation implementation.
       */
      if (radv_is_rt_wave64_enabled(pdev))
         pdev->rt_wave_size = 64;
      else
         pdev->rt_wave_size = 32;
   }

   radv_probe_video_decode(pdev);
   radv_probe_video_encode(pdev);

   radv_physical_device_init_mem_types(pdev);

   /* The vendor driver reports 2 GB. Tried as the 530 default for radv-xclipse#29 (BOTW in an NVN
    * emulator); it did not change that crash, so it is opt-in. */
   pdev->max_alloc_size = radv_xclipse_flag("RADV_XCLIPSE_ALLOC_2GB", "radv_xclipse_alloc_2gb")
                             ? (2048ull << 20)
                             : RADV_MAX_MEMORY_ALLOCATION_SIZE;

   radv_physical_device_get_supported_extensions(pdev, &pdev->vk.supported_extensions);
   radv_physical_device_get_features(pdev, &pdev->vk.supported_features);

   struct stat primary_stat = {0}, render_stat = {0};

   pdev->available_nodes = drm_device->available_nodes;
   pdev->bus_info = *drm_device->businfo.pci;

   if ((drm_device->available_nodes & (1 << DRM_NODE_PRIMARY)) &&
       stat(drm_device->nodes[DRM_NODE_PRIMARY], &primary_stat) != 0) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED, "failed to stat DRM primary node %s",
                         drm_device->nodes[DRM_NODE_PRIMARY]);
      goto fail;
   }
   pdev->primary_devid = primary_stat.st_rdev;

   if ((drm_device->available_nodes & (1 << DRM_NODE_RENDER)) &&
       stat(drm_device->nodes[DRM_NODE_RENDER], &render_stat) != 0) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED, "failed to stat DRM render node %s",
                         drm_device->nodes[DRM_NODE_RENDER]);
      goto fail;
   }
   pdev->render_devid = render_stat.st_rdev;

   if (radv_device_get_cache_uuid(pdev, pdev->cache_uuid)) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED, "cannot generate UUID");
      goto fail;
   }

   /* The gpu id is already embedded in the uuid so we just pass "radv"
    * when creating the cache.
    */
   char buf[VK_UUID_SIZE * 2 + 1];
   mesa_bytes_to_hex(buf, pdev->cache_uuid, VK_UUID_SIZE);
#if DETECT_OS_ANDROID
   radv_xclipse_android_disk_cache(pdev);
#endif
   pdev->vk.disk_cache = disk_cache_create("RADV", buf, 0);

   pdev->disk_cache_meta =
      disk_cache_create_custom("RADV", buf, 0, "radv_builtin_shaders", 1024 * 1024 * 32 /* 32MiB */);

   radv_get_physical_device_properties(pdev);

   if ((RADV_DEBUG(instance, INFO)))
      ac_print_gpu_info(stdout, &pdev->info, fd);

   radv_init_physical_device_decoder(pdev);
   radv_init_physical_device_encoder(pdev);

   radv_physical_device_init_queue_table(pdev);

   /* We don't check the error code, but later check if it is initialized. */
   ac_init_perfcounters(&pdev->info, false, false, &pdev->ac_perfcounters);

   /* The WSI is structured as a layer on top of the driver, so this has
    * to be the last part of initialization (at least until we get other
    * semi-layers).
    */
   result = radv_init_wsi(pdev);
   if (result != VK_SUCCESS) {
      vk_error(instance, result);
      goto fail;
   }

   pdev->gs_table_depth = ac_get_gs_table_depth(pdev->info.gfx_level, pdev->info.family);

   ac_get_task_info(&pdev->info, &pdev->task_info);
   radv_get_binning_settings(pdev, &pdev->binning_settings);

   if (pdev->info.has_distributed_tess) {
      if (pdev->info.family == CHIP_FIJI || pdev->info.family >= CHIP_POLARIS10)
         pdev->tess_distribution_mode = V_028B6C_TRAPEZOIDS;
      else
         pdev->tess_distribution_mode = V_028B6C_DONUTS;
   } else {
      pdev->tess_distribution_mode = V_028B6C_NO_DIST;
   }

   *pdev_out = pdev;

   if (fd != -1)
      close(fd);
   fd = -1;

   return VK_SUCCESS;

fail:
   radv_physical_device_destroy(&pdev->vk);
fail_fd:
   if (fd != -1)
      close(fd);
   return result;
#endif
}

VkResult
create_drm_physical_device(struct vk_instance *vk_instance, struct _drmDevice *device, struct vk_physical_device **out)
{
#ifndef _WIN32
   bool supported_device = false;

   if (!(device->available_nodes & (1 << DRM_NODE_RENDER)))
      return VK_ERROR_INCOMPATIBLE_DRIVER;

#ifdef HAVE_AMDGPU_VIRTIO
   supported_device |= device->bustype == DRM_BUS_PCI && device->deviceinfo.pci->vendor_id == VIRTGPU_PCI_VENDOR_ID;
   supported_device |= device->bustype == DRM_BUS_PLATFORM; /* virtio-mmio */
#endif

   supported_device |= device->bustype == DRM_BUS_PCI && device->deviceinfo.pci->vendor_id == ATI_VENDOR_ID;

   supported_device |= device->bustype == DRM_BUS_PLATFORM;

   if (!supported_device)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   return radv_physical_device_try_create((struct radv_instance *)vk_instance, device,
                                          (struct radv_physical_device **)out);
#else
   return VK_SUCCESS;
#endif
}

static VkQueueFlags
radv_queue_family_protected_flag(const struct radv_physical_device *pdev, enum radv_queue_family qf)
{
   if (!radv_tmz_enabled(pdev))
      return 0;

   switch (qf) {
   /* Only GFX and SDMA support TMZ. */
   case RADV_QUEUE_GENERAL:
   case RADV_QUEUE_TRANSFER:
      return VK_QUEUE_PROTECTED_BIT;
   default:
      return 0;
   }
}

static void
radv_get_physical_device_queue_family_properties(struct radv_physical_device *pdev, uint32_t *pCount,
                                                 VkQueueFamilyProperties **pQueueFamilyProperties)
{
   int num_queue_families = 0;
   int idx;

   if (radv_graphics_queue_enabled(pdev))
      num_queue_families++;

   if (radv_compute_queue_enabled(pdev))
      num_queue_families++;

   if (radv_video_decode_queue_enabled(pdev))
      num_queue_families++;

   if (radv_transfer_queue_enabled(pdev)) {
      num_queue_families++;
   }

   if (radv_video_encode_queue_enabled(pdev))
      num_queue_families++;

   if (radv_dedicated_sparse_queue_enabled(pdev)) {
      num_queue_families++;
   }

   if (pQueueFamilyProperties == NULL) {
      *pCount = num_queue_families;
      return;
   }

   if (!*pCount)
      return;

   idx = 0;
   if (radv_graphics_queue_enabled(pdev)) {
      if (*pCount >= 1) {
         VkQueueFlags gfx_flags =
            VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
         *pQueueFamilyProperties[idx] = (VkQueueFamilyProperties){
            .queueFlags = gfx_flags | radv_queue_family_protected_flag(pdev, RADV_QUEUE_GENERAL),
            .queueCount = 1,
            .timestampValidBits = 64,
            .minImageTransferGranularity = (VkExtent3D){1, 1, 1},
         };
         idx++;
      }
   }

   if (radv_compute_queue_enabled(pdev)) {
      VkQueueFlags compute_flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
      if (*pCount > idx) {
         *pQueueFamilyProperties[idx] = (VkQueueFamilyProperties){
            .queueFlags = compute_flags | radv_queue_family_protected_flag(pdev, RADV_QUEUE_COMPUTE),
            .queueCount = pdev->info.ip[AMD_IP_COMPUTE].num_queues,
            .timestampValidBits = 64,
            .minImageTransferGranularity = (VkExtent3D){1, 1, 1},
         };
         idx++;
      }
   }

   if (radv_video_decode_queue_enabled(pdev)) {
      if (*pCount > idx) {
         *pQueueFamilyProperties[idx] = (VkQueueFamilyProperties){
            .queueFlags = VK_QUEUE_VIDEO_DECODE_BIT_KHR | radv_queue_family_protected_flag(pdev, RADV_QUEUE_VIDEO_DEC),
            .queueCount = pdev->info.ip[pdev->vid_decode_ip].num_queues,
            .timestampValidBits = pdev->info.video_caps.queue[pdev->vid_decode_ip].timestamp ? 64 : 0,
            .minImageTransferGranularity = (VkExtent3D){1, 1, 1},
         };
         idx++;
      }
   }

   if (radv_transfer_queue_enabled(pdev)) {
      if (*pCount > idx) {
         *pQueueFamilyProperties[idx] = (VkQueueFamilyProperties){
            .queueFlags = VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT |
                          radv_queue_family_protected_flag(pdev, RADV_QUEUE_TRANSFER),
            .queueCount = pdev->info.ip[AMD_IP_SDMA].num_queues,
            .timestampValidBits = 64,
            .minImageTransferGranularity = (VkExtent3D){1, 1, 1},
         };
         idx++;
      }
   }

   if (radv_video_encode_queue_enabled(pdev)) {
      if (*pCount > idx) {
         *pQueueFamilyProperties[idx] = (VkQueueFamilyProperties){
            .queueFlags = VK_QUEUE_VIDEO_ENCODE_BIT_KHR | radv_queue_family_protected_flag(pdev, RADV_QUEUE_VIDEO_ENC),
            .queueCount = pdev->info.ip[AMD_IP_VCN_ENC].num_queues,
            .timestampValidBits = pdev->info.video_caps.queue[AMD_IP_VCN_ENC].timestamp ? 64 : 0,
            .minImageTransferGranularity = (VkExtent3D){1, 1, 1},
         };
         idx++;
      }
   }

   if (radv_dedicated_sparse_queue_enabled(pdev)) {
      if (*pCount > idx) {
         *pQueueFamilyProperties[idx] = (VkQueueFamilyProperties){
            .queueFlags = VK_QUEUE_SPARSE_BINDING_BIT | radv_queue_family_protected_flag(pdev, RADV_QUEUE_SPARSE),
            .queueCount = 1,
            .timestampValidBits = 0,
            .minImageTransferGranularity = (VkExtent3D){1, 1, 1},
         };
         idx++;
      }
   }

   *pCount = idx;
}

static void
radv_get_global_queue_priorities(struct radv_physical_device *pdev, VkQueueFamilyGlobalPriorityProperties *prop)
{
   prop->priorityCount = 0;

   for (uint32_t p = VK_QUEUE_GLOBAL_PRIORITY_LOW; p <= VK_QUEUE_GLOBAL_PRIORITY_REALTIME; p <<= 1) {
      if (!(pdev->global_priority_mask & p))
         continue;

      prop->priorities[prop->priorityCount++] = p;
      assert(prop->priorityCount < VK_MAX_GLOBAL_PRIORITY_SIZE);
   }
}

VKAPI_ATTR void VKAPI_CALL
radv_GetPhysicalDeviceQueueFamilyProperties2(VkPhysicalDevice physicalDevice, uint32_t *pCount,
                                             VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physicalDevice);
   if (!pQueueFamilyProperties) {
      radv_get_physical_device_queue_family_properties(pdev, pCount, NULL);
      return;
   }
   VkQueueFamilyProperties *properties[] = {
      &pQueueFamilyProperties[0].queueFamilyProperties, &pQueueFamilyProperties[1].queueFamilyProperties,
      &pQueueFamilyProperties[2].queueFamilyProperties, &pQueueFamilyProperties[3].queueFamilyProperties,
      &pQueueFamilyProperties[4].queueFamilyProperties, &pQueueFamilyProperties[5].queueFamilyProperties,
   };
   radv_get_physical_device_queue_family_properties(pdev, pCount, properties);
   assert(*pCount <= 6);

   for (uint32_t i = 0; i < *pCount; i++) {
      vk_foreach_struct (sType, ext, pQueueFamilyProperties[i].pNext) {
         switch (sType) {
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES: {
            VkQueueFamilyGlobalPriorityProperties *prop = (VkQueueFamilyGlobalPriorityProperties *)ext;

            radv_get_global_queue_priorities(pdev, prop);
            break;
         }
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_QUERY_RESULT_STATUS_PROPERTIES_KHR: {
            VkQueueFamilyQueryResultStatusPropertiesKHR *prop = (VkQueueFamilyQueryResultStatusPropertiesKHR *)ext;
            prop->queryResultStatusSupport =
               pQueueFamilyProperties[i].queueFamilyProperties.queueFlags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR;
            break;
         }
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR: {
            VkQueueFamilyVideoPropertiesKHR *prop = (VkQueueFamilyVideoPropertiesKHR *)ext;
            prop->videoCodecOperations = 0;
            if (pQueueFamilyProperties[i].queueFamilyProperties.queueFlags & VK_QUEUE_VIDEO_DECODE_BIT_KHR) {
               if (VIDEO_CODEC_H264DEC && pdev->info.video_caps.dec[AC_VIDEO_CODEC_AVC].supported)
                  prop->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR;
               if (VIDEO_CODEC_H265DEC && pdev->info.video_caps.dec[AC_VIDEO_CODEC_HEVC].supported)
                  prop->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR;
               if (VIDEO_CODEC_AV1DEC && pdev->info.video_caps.dec[AC_VIDEO_CODEC_AV1].supported)
                  prop->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR;
               if (VIDEO_CODEC_VP9DEC && pdev->info.video_caps.dec[AC_VIDEO_CODEC_VP9].supported &&
                   pdev->info.video_caps.dec[AC_VIDEO_CODEC_VP9].vp9.uncompressed_header_offset)
                  prop->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR;
            }
            if (pQueueFamilyProperties[i].queueFamilyProperties.queueFlags & VK_QUEUE_VIDEO_ENCODE_BIT_KHR) {
               if (VIDEO_CODEC_H264ENC && pdev->info.video_caps.enc[AC_VIDEO_CODEC_AVC].supported)
                  prop->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_ENCODE_H264_BIT_KHR;
               if (VIDEO_CODEC_H265ENC && pdev->info.video_caps.enc[AC_VIDEO_CODEC_HEVC].supported)
                  prop->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_ENCODE_H265_BIT_KHR;
               if (VIDEO_CODEC_AV1ENC && pdev->info.video_caps.enc[AC_VIDEO_CODEC_AV1].supported)
                  prop->videoCodecOperations |= VK_VIDEO_CODEC_OPERATION_ENCODE_AV1_BIT_KHR;
            }
            break;
         }
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_OWNERSHIP_TRANSFER_PROPERTIES_KHR: {
            VkQueueFamilyOwnershipTransferPropertiesKHR *prop = (VkQueueFamilyOwnershipTransferPropertiesKHR *)ext;
            prop->optimalImageTransferToQueueFamilies = ~0;
            break;
         }
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_OPTIMAL_IMAGE_TRANSFER_GRANULARITY_PROPERTIES_KHR: {
            VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR *prop =
               (VkQueueFamilyOptimalImageTransferGranularityPropertiesKHR *)ext;
            if (pQueueFamilyProperties[i].queueFamilyProperties.queueFlags & VK_QUEUE_TRANSFER_BIT) {
               prop->optimalImageTransferGranularity = (VkExtent3D){16, 16, 8};
            } else {
               prop->optimalImageTransferGranularity = (VkExtent3D){1, 1, 1};
            }
            break;
         }
         default:
            break;
         }
      }
   }
}

#ifdef _WIN32
struct radeon_winsys_heap_info {
   uint64_t allocated_vram;
   uint64_t vram_usage;
   uint64_t allocated_vram_vis;
   uint64_t vram_vis_usage;
   uint64_t allocated_gtt;
   uint64_t gtt_usage;
};

static void
radv_query_heap_info(struct radv_physical_device *pdev, struct radeon_winsys_heap_info *heap_info)
{
   memset(heap_info, 0, sizeof(*heap_info));
}
#else
static void
radv_create_drm_device_locked(struct radv_physical_device *pdev)
{
   if (pdev->drm_device)
      return;

   UNUSED uint32_t drm_major, drm_minor;
   drmDevicePtr drm_device;
   ac_drm_device *dev;
   int fd = -1;
   int r;

   if (pdev->drm_device_type == RADV_DRM_DEVICE_AMDGPU || pdev->drm_device_type == RADV_DRM_DEVICE_VIRTIO) {
      r = drmGetDeviceFromDevId(pdev->render_devid, 0, &drm_device);
      if (r)
         return;

      const char *path = drm_device->nodes[DRM_NODE_RENDER];

      fd = open(path, O_RDWR | O_CLOEXEC);
      drmFreeDevice(&drm_device);
      if (fd < 0)
         return;
   }

   const bool is_virtio =
      pdev->drm_device_type == RADV_DRM_DEVICE_AMDGPU_VPIPE || pdev->drm_device_type == RADV_DRM_DEVICE_VIRTIO;

   r = ac_drm_device_initialize(fd, is_virtio, &drm_major, &drm_minor, &dev);
   if (fd != -1)
      close(fd);
   if (r)
      return;

   pdev->drm_device = dev;
}

static void
radv_query_heap_info(struct radv_physical_device *pdev, struct radeon_winsys_heap_info *heap_info)
{
   int r;

   memset(heap_info, 0, sizeof(*heap_info));

   simple_mtx_lock(&pdev->drm_device_mtx);
   radv_create_drm_device_locked(pdev);
   simple_mtx_unlock(&pdev->drm_device_mtx);

   if (!pdev->drm_device) {
      fprintf(stderr, "radv: Failed to create the DRM device for querying heap info.\n");
      return;
   }

   r = radv_amdgpu_winsys_query_heap_info(pdev->drm_device, heap_info);
   if (r)
      fprintf(stderr, "radv: Failed to query heap info.\n");
}
#endif

static void
radv_get_memory_budget_properties(VkPhysicalDevice physicalDevice,
                                  VkPhysicalDeviceMemoryBudgetPropertiesEXT *memoryBudget)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physicalDevice);
   VkPhysicalDeviceMemoryProperties *memory_properties = &pdev->memory_properties;
   struct radeon_winsys_heap_info heap_info;

   radv_query_heap_info(pdev, &heap_info);

   /* For all memory heaps, the computation of budget is as follow:
    *	heap_budget = heap_size - global_heap_usage + app_heap_usage
    *
    * The Vulkan spec 1.1.97 says that the budget should include any
    * currently allocated device memory.
    *
    * Note that the application heap usages are not really accurate (eg.
    * in presence of shared buffers).
    */
   if (!pdev->info.has_dedicated_vram) {
      if (pdev->drirc.performance.enable_unified_heap_on_apu) {
         /* When the heaps are unified, only the visible VRAM heap is exposed on APUs. */
         assert(pdev->heaps == RADV_HEAP_VRAM_VIS);
         assert(pdev->memory_properties.memoryHeaps[0].flags == VK_MEMORY_HEAP_DEVICE_LOCAL_BIT);
         const uint8_t vram_vis_heap_idx = 0;

         /* Get the total heap size which is the visible VRAM heap size. */
         uint64_t total_heap_size = pdev->memory_properties.memoryHeaps[vram_vis_heap_idx].size;

         /* Get the different memory usages. */
         uint64_t vram_vis_internal_usage = heap_info.allocated_vram_vis + heap_info.allocated_vram;
         uint64_t gtt_internal_usage = heap_info.allocated_gtt;
         uint64_t total_internal_usage = vram_vis_internal_usage + gtt_internal_usage;
         uint64_t total_system_usage = heap_info.vram_vis_usage + heap_info.gtt_usage;
         uint64_t total_usage = MAX2(total_internal_usage, total_system_usage);

         /* Compute the total free space that can be allocated for this process across all heaps. */
         uint64_t total_free_space = total_heap_size - MIN2(total_heap_size, total_usage);

         memoryBudget->heapBudget[vram_vis_heap_idx] = total_free_space + total_internal_usage;
         memoryBudget->heapUsage[vram_vis_heap_idx] = total_internal_usage;
      } else {
         /* On APUs, the driver exposes fake heaps to the application because usually the carveout
          * is too small for games but the budgets need to be redistributed accordingly.
          */
         assert(pdev->heaps == (RADV_HEAP_GTT | RADV_HEAP_VRAM_VIS));
         assert(pdev->memory_properties.memoryHeaps[0].flags == 0); /* GTT */
         assert(pdev->memory_properties.memoryHeaps[1].flags == VK_MEMORY_HEAP_DEVICE_LOCAL_BIT);
         const uint8_t gtt_heap_idx = 0, vram_vis_heap_idx = 1;

         /* Get the visible VRAM/GTT heap sizes and internal usages. */
         uint64_t gtt_heap_size = pdev->memory_properties.memoryHeaps[gtt_heap_idx].size;
         uint64_t vram_vis_heap_size = pdev->memory_properties.memoryHeaps[vram_vis_heap_idx].size;

         uint64_t vram_vis_internal_usage = heap_info.allocated_vram_vis + heap_info.allocated_vram;
         uint64_t gtt_internal_usage = heap_info.allocated_gtt;

         /* Compute the total heap size, internal and system usage. */
         uint64_t total_heap_size = vram_vis_heap_size + gtt_heap_size;
         uint64_t total_internal_usage = vram_vis_internal_usage + gtt_internal_usage;
         uint64_t total_system_usage = heap_info.vram_vis_usage + heap_info.gtt_usage;

         uint64_t total_usage = MAX2(total_internal_usage, total_system_usage);

         /* Compute the total free space that can be allocated for this process across all heaps. */
         uint64_t total_free_space = total_heap_size - MIN2(total_heap_size, total_usage);

         /* Compute the remaining visible VRAM size for this process. */
         uint64_t vram_vis_free_space = vram_vis_heap_size - MIN2(vram_vis_heap_size, vram_vis_internal_usage);

         /* Distribute the total free space (2/3rd as VRAM and 1/3rd as GTT) to match the heap
          * sizes, and align down to the page size to be conservative.
          */
         vram_vis_free_space =
            ROUND_DOWN_TO(MIN2((total_free_space * 2) / 3, vram_vis_free_space), pdev->info.gart_page_size);
         uint64_t gtt_free_space = total_free_space - vram_vis_free_space;

         memoryBudget->heapBudget[vram_vis_heap_idx] = vram_vis_free_space + vram_vis_internal_usage;
         memoryBudget->heapUsage[vram_vis_heap_idx] = vram_vis_internal_usage;
         memoryBudget->heapBudget[gtt_heap_idx] = gtt_free_space + gtt_internal_usage;
         memoryBudget->heapUsage[gtt_heap_idx] = gtt_internal_usage;
      }
   } else {
      if (pdev->info.all_vram_visible && pdev->drirc.debug.hide_rebar_on_dgpu) {
         /* When resizable BAR is explicitly hidden to workaround game bugs, clamp the VRAM visible
          * system usage to the heap size because AMDGPU reports the same usage for both
          * visible/invisible VRAM, and substract that from the VRAM usage.
          */
         assert(pdev->heaps == (RADV_HEAP_VRAM | RADV_HEAP_GTT | RADV_HEAP_VRAM_VIS));
         const uint8_t vram_heap_idx = 0, gtt_heap_idx = 1, vram_vis_heap_idx = 2;

         /* GTT */
         const uint64_t gtt_internal_usage = heap_info.allocated_gtt;
         const uint64_t gtt_system_usage = heap_info.gtt_usage;
         const uint64_t gtt_total_usage = MAX2(gtt_internal_usage, gtt_system_usage);

         const uint64_t gtt_free_space = pdev->memory_properties.memoryHeaps[gtt_heap_idx].size -
                                         MIN2(pdev->memory_properties.memoryHeaps[gtt_heap_idx].size, gtt_total_usage);

         /* VRAM visible/invisible */
         const uint64_t vram_internal_usage = heap_info.allocated_vram;
         const uint64_t vram_vis_internal_usage = heap_info.allocated_vram_vis;
         uint64_t vram_system_usage = heap_info.vram_usage;
         const uint64_t vram_vis_system_usage =
            MIN2(vram_system_usage, pdev->memory_properties.memoryHeaps[vram_vis_heap_idx].size);

         vram_system_usage -= vram_vis_system_usage;

         const uint64_t vram_total_usage = MAX2(vram_internal_usage, vram_system_usage);
         const uint64_t vram_free_space =
            pdev->memory_properties.memoryHeaps[vram_heap_idx].size -
            MIN2(pdev->memory_properties.memoryHeaps[vram_heap_idx].size, vram_total_usage);

         const uint64_t vram_vis_total_usage = MAX2(vram_vis_internal_usage, vram_vis_system_usage);
         const uint64_t vram_vis_free_space =
            pdev->memory_properties.memoryHeaps[vram_vis_heap_idx].size -
            MIN2(pdev->memory_properties.memoryHeaps[vram_vis_heap_idx].size, vram_vis_total_usage);

         memoryBudget->heapBudget[gtt_heap_idx] = gtt_free_space + gtt_internal_usage;
         memoryBudget->heapUsage[gtt_heap_idx] = gtt_internal_usage;
         memoryBudget->heapBudget[vram_heap_idx] = vram_free_space + vram_internal_usage;
         memoryBudget->heapUsage[vram_heap_idx] = vram_internal_usage;
         memoryBudget->heapBudget[vram_vis_heap_idx] = vram_vis_free_space + vram_vis_internal_usage;
         memoryBudget->heapUsage[vram_vis_heap_idx] = vram_vis_internal_usage;
      } else {
         unsigned mask = pdev->heaps;
         unsigned heap = 0;
         while (mask) {
            uint64_t internal_usage = 0, system_usage = 0;
            unsigned type = 1u << u_bit_scan(&mask);

            switch (type) {
            case RADV_HEAP_VRAM:
               internal_usage = heap_info.allocated_vram;
               system_usage = heap_info.vram_usage;
               break;
            case RADV_HEAP_VRAM_VIS:
               internal_usage = heap_info.allocated_vram_vis;
               if (!(pdev->heaps & RADV_HEAP_VRAM))
                  internal_usage += heap_info.allocated_vram;
               system_usage = heap_info.vram_vis_usage;
               break;
            case RADV_HEAP_GTT:
               internal_usage = heap_info.allocated_gtt;
               system_usage = heap_info.gtt_usage;
               break;
            }

            uint64_t total_usage = MAX2(internal_usage, system_usage);

            uint64_t free_space = pdev->memory_properties.memoryHeaps[heap].size -
                                  MIN2(pdev->memory_properties.memoryHeaps[heap].size, total_usage);

            memoryBudget->heapBudget[heap] = free_space + internal_usage;
            memoryBudget->heapUsage[heap] = internal_usage;
            ++heap;
         }

         /* The synthesized PAL-parity heap is not in pdev->heaps; its allocations count in the GTT
          * heap. Reports a 60 MB budget (size minus 1/16) and no usage, like PAL. */
         if (pdev->xclipse_pal_heap_index >= 0 && heap == (unsigned)pdev->xclipse_pal_heap_index) {
            const uint64_t pal_size = memory_properties->memoryHeaps[heap].size;
            memoryBudget->heapBudget[heap] = pal_size - (pal_size >> 4);
            memoryBudget->heapUsage[heap] = 0;
            ++heap;
         }

         assert(heap == memory_properties->memoryHeapCount);
      }
   }

   /* Honest budget. has_dedicated_vram is true on this APU, so the discrete branch reports
    * heap_size - usage and ignores system memory (budget 7432MB with 3.5GB MemAvailable). Clamp the
    * budget to real available memory. Never clamp the heap size: that hard-crashed the phone. */
   const uint64_t avail = radv_xclipse_mem_available_bytes();
   if (avail) {
      for (uint32_t i = 0; i < memory_properties->memoryHeapCount; i++) {
         /* Never below what this process already holds (negative headroom). */
         const uint64_t floor_b = memoryBudget->heapUsage[i];
         const uint64_t honest = MAX2(avail + floor_b, floor_b);
         memoryBudget->heapBudget[i] = MIN2(memoryBudget->heapBudget[i], honest);
      }
   }

   /* The heapBudget value must be less than or equal to VkMemoryHeap::size for each heap. */
   for (uint32_t i = 0; i < memory_properties->memoryHeapCount; i++) {
      memoryBudget->heapBudget[i] = MIN2(memory_properties->memoryHeaps[i].size, memoryBudget->heapBudget[i]);
   }

   /* The heapBudget and heapUsage values must be zero for array elements
    * greater than or equal to
    * VkPhysicalDeviceMemoryProperties::memoryHeapCount.
    */
   for (uint32_t i = memory_properties->memoryHeapCount; i < VK_MAX_MEMORY_HEAPS; i++) {
      memoryBudget->heapBudget[i] = 0;
      memoryBudget->heapUsage[i] = 0;
   }
}

VKAPI_ATTR void VKAPI_CALL
radv_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice physicalDevice,
                                        VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physicalDevice);

   pMemoryProperties->memoryProperties = pdev->memory_properties;

   VkPhysicalDeviceMemoryBudgetPropertiesEXT *memory_budget =
      vk_find_struct(pMemoryProperties->pNext, PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
   if (memory_budget)
      radv_get_memory_budget_properties(physicalDevice, memory_budget);
}

VKAPI_ATTR void VKAPI_CALL
radv_GetPhysicalDeviceMultisamplePropertiesEXT(VkPhysicalDevice physicalDevice, VkSampleCountFlagBits samples,
                                               VkMultisamplePropertiesEXT *pMultisampleProperties)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physicalDevice);

   /* Note: update nir_shader_compiler_options.max_samples when changing this. */
   VkSampleCountFlagBits supported_samples = VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT;
   if (pdev->info.gfx_level >= GFX10)
      supported_samples |= VK_SAMPLE_COUNT_1_BIT;
   /* Must match sampleLocationSampleCounts, which drops 8x on Xclipse. */
   if (pdev->info.gfx11_shader_core)
      supported_samples &= ~VK_SAMPLE_COUNT_8_BIT;

   if (samples & supported_samples) {
      pMultisampleProperties->maxSampleLocationGridSize = (VkExtent2D){2, 2};
   } else {
      pMultisampleProperties->maxSampleLocationGridSize = (VkExtent2D){0, 0};
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_GetPhysicalDeviceFragmentShadingRatesKHR(VkPhysicalDevice physicalDevice, uint32_t *pFragmentShadingRateCount,
                                              VkPhysicalDeviceFragmentShadingRateKHR *pFragmentShadingRates)
{
   VK_OUTARRAY_MAKE_TYPED(VkPhysicalDeviceFragmentShadingRateKHR, out, pFragmentShadingRates,
                          pFragmentShadingRateCount);

#define append_rate(w, h, s)                                                                                           \
   {                                                                                                                   \
      VkPhysicalDeviceFragmentShadingRateKHR rate = {                                                                  \
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR,                              \
         .sampleCounts = s,                                                                                            \
         .fragmentSize = {.width = w, .height = h},                                                                    \
      };                                                                                                               \
      vk_outarray_append_typed(VkPhysicalDeviceFragmentShadingRateKHR, &out, r) *r = rate;                             \
   }

   for (uint32_t x = 2; x >= 1; x--) {
      for (uint32_t y = 2; y >= 1; y--) {
         VkSampleCountFlagBits samples;

         if (x == 1 && y == 1) {
            samples = ~0;
         } else {
            /* VRS coarse shading with 8x MSAA isn't supported:
             * - on GFX12 because the hw automatically clamps to 1x1
             * - on GFX11-11.7 due to random GPU hangs with VRS 2x2 (verified on NAVI33) and it's
             *   easier to disable it completely for all rates
             * - on GFX10.3 for consistency with newer generations and because this feature is
             *   useless
             */
            samples = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
         }

         append_rate(x, y, samples);
      }
   }
#undef append_rate

   return vk_outarray_status(&out);
}

/* VK_EXT_tooling_info */
VKAPI_ATTR VkResult VKAPI_CALL
radv_GetPhysicalDeviceToolProperties(VkPhysicalDevice physicalDevice, uint32_t *pToolCount,
                                     VkPhysicalDeviceToolProperties *pToolProperties)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physicalDevice);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);
   VK_OUTARRAY_MAKE_TYPED(VkPhysicalDeviceToolProperties, out, pToolProperties, pToolCount);
   bool rgp_enabled, rmv_enabled, rra_enabled;
   uint32_t tool_count = 0;

   /* RGP */
   rgp_enabled = instance->vk.trace_mode & RADV_TRACE_MODE_RGP;
   if (rgp_enabled)
      tool_count++;

   /* RMV */
   rmv_enabled = instance->vk.trace_mode & VK_TRACE_MODE_RMV;
   if (rmv_enabled)
      tool_count++;

   /* RRA */
   rra_enabled = instance->vk.trace_mode & RADV_TRACE_MODE_RRA;
   if (rra_enabled)
      tool_count++;

   if (!pToolProperties) {
      *pToolCount = tool_count;
      return VK_SUCCESS;
   }

   if (rgp_enabled) {
      VkPhysicalDeviceToolProperties tool = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TOOL_PROPERTIES,
         .name = "Radeon GPU Profiler",
         .version = "1.15",
         .description = "A ground-breaking low-level optimization tool that provides detailed "
                        "information on Radeon GPUs.",
         .purposes = VK_TOOL_PURPOSE_PROFILING_BIT | VK_TOOL_PURPOSE_TRACING_BIT |
                     /* VK_EXT_debug_marker is only exposed if SQTT is enabled. */
                     VK_TOOL_PURPOSE_ADDITIONAL_FEATURES_BIT | VK_TOOL_PURPOSE_DEBUG_MARKERS_BIT_EXT,
      };
      vk_outarray_append_typed(VkPhysicalDeviceToolProperties, &out, t) *t = tool;
   }

   if (rmv_enabled) {
      VkPhysicalDeviceToolProperties tool = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TOOL_PROPERTIES,
         .name = "Radeon Memory Visualizer",
         .version = "1.6",
         .description = "A tool to allow you to gain a deep understanding of how your application "
                        "uses memory for graphics resources.",
         .purposes = VK_TOOL_PURPOSE_PROFILING_BIT | VK_TOOL_PURPOSE_TRACING_BIT,
      };
      vk_outarray_append_typed(VkPhysicalDeviceToolProperties, &out, t) *t = tool;
   }

   if (rra_enabled) {
      VkPhysicalDeviceToolProperties tool = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TOOL_PROPERTIES,
         .name = "Radeon Raytracing Analyzer",
         .version = "1.2",
         .description = "A tool to investigate the performance of your ray tracing applications and "
                        "highlight potential bottlenecks.",
         .purposes = VK_TOOL_PURPOSE_PROFILING_BIT | VK_TOOL_PURPOSE_TRACING_BIT,
      };
      vk_outarray_append_typed(VkPhysicalDeviceToolProperties, &out, t) *t = tool;
   }

   return vk_outarray_status(&out);
}

struct matrix_prop {
   VkComponentTypeKHR a_type;
   VkComponentTypeKHR b_type;
   VkComponentTypeKHR c_type;
   VkComponentTypeKHR r_type;
   bool saturate;
};

static void
fill_matrix_prop_khr(struct __vk_outarray *base, struct matrix_prop *prop, void *fill_data)
{
   vk_outarray(VkCooperativeMatrixPropertiesKHR) *out = (void *)base;

   vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, out, p)
   {
      *p = (struct VkCooperativeMatrixPropertiesKHR){.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
                                                     .MSize = 16,
                                                     .NSize = 16,
                                                     .KSize = 16,
                                                     .AType = prop->a_type,
                                                     .BType = prop->b_type,
                                                     .CType = prop->c_type,
                                                     .ResultType = prop->r_type,
                                                     .saturatingAccumulation = prop->saturate,
                                                     .scope = VK_SCOPE_SUBGROUP_KHR};
   }
}

static void
fill_matrix_prop2_ext(struct __vk_outarray *base, struct matrix_prop *prop, void *fill_data)
{
   vk_outarray(VkCooperativeMatrixProperties2EXT) *out = (void *)base;
   bool saturate_flag = *(bool *)fill_data;

   if (prop->saturate && !saturate_flag)
      return;
   if (!prop->saturate && saturate_flag)
      return;

   vk_outarray_append_typed(VkCooperativeMatrixProperties2EXT, out, p)
   {
      *p = (struct VkCooperativeMatrixProperties2EXT){.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_2_EXT,
                                                      .MGranularity = 16,
                                                      .NGranularity = 16,
                                                      .KGranularity = 16,
                                                      .AType = prop->a_type,
                                                      .BType = prop->b_type,
                                                      .CType = prop->c_type,
                                                      .ResultType = prop->r_type};
   }
}

static void
fill_flexible_matrix_prop_nv(struct __vk_outarray *base, struct matrix_prop *prop, void *fill_data)
{
   vk_outarray(VkCooperativeMatrixFlexibleDimensionsPropertiesNV) *out = (void *)base;

   vk_outarray_append_typed(VkCooperativeMatrixFlexibleDimensionsPropertiesNV, out, p)
   {
      *p = (struct VkCooperativeMatrixFlexibleDimensionsPropertiesNV){
         .sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV,
         .MGranularity = 16,
         .NGranularity = 16,
         .KGranularity = 16,
         .AType = prop->a_type,
         .BType = prop->b_type,
         .CType = prop->c_type,
         .ResultType = prop->r_type,
         .saturatingAccumulation = prop->saturate,
         .scope = VK_SCOPE_SUBGROUP_KHR};
   }
}

static void
fill_array_sizes_structs(const struct radv_physical_device *pdev, struct __vk_outarray *base,
                         void (*array_size_cb)(struct __vk_outarray *base, struct matrix_prop *prop, void *fill_data),
                         void *fill_data)
{
   /* The Vulkan spec says:
    * If some types are preferred over other types (e.g. for performance),
    * they should appear earlier in the list enumerated by
    * vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR.
    */
   struct matrix_prop prop;

   if (pdev->info.gfx_level >= GFX11_7) {
      for (unsigned e5m2_a = 0; e5m2_a < 2; e5m2_a++) {
         for (unsigned e5m2_b = 0; e5m2_b < 2; e5m2_b++) {
            prop.saturate = false;
            prop.a_type = e5m2_a ? VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT : VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT;
            prop.b_type = e5m2_b ? VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT : VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT;
            prop.c_type = prop.r_type = VK_COMPONENT_TYPE_FLOAT32_KHR;
            (*array_size_cb)(base, &prop, fill_data);
         }
      }
   }

   for (unsigned asigned = 0; asigned < 2; asigned++) {
      for (unsigned bsigned = 0; bsigned < 2; bsigned++) {
         for (unsigned csigned = 0; csigned < 2; csigned++) {
            for (unsigned saturate = 0; saturate < 2; saturate++) {
               if (!csigned && saturate)
                  continue; /* The HW only supports signed acc. */

               prop.saturate = saturate;
               prop.a_type = asigned ? VK_COMPONENT_TYPE_SINT8_KHR : VK_COMPONENT_TYPE_UINT8_KHR;
               prop.b_type = bsigned ? VK_COMPONENT_TYPE_SINT8_KHR : VK_COMPONENT_TYPE_UINT8_KHR;
               prop.c_type = prop.r_type = csigned ? VK_COMPONENT_TYPE_SINT32_KHR : VK_COMPONENT_TYPE_UINT32_KHR;

               (*array_size_cb)(base, &prop, fill_data);
            }
         }
      }
   }

   for (unsigned fp32 = 0; fp32 < 2; fp32++) {
      for (unsigned bfloat = 0; bfloat < 2; bfloat++) {
         prop.saturate = false;
         prop.a_type = prop.b_type = bfloat ? VK_COMPONENT_TYPE_BFLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT16_KHR;
         prop.c_type = prop.r_type = fp32 ? VK_COMPONENT_TYPE_FLOAT32_KHR : prop.a_type;

         if (!radv_bfloat16_enabled(pdev) && bfloat)
            continue;

         (*array_size_cb)(base, &prop, fill_data);
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(VkPhysicalDevice physicalDevice, uint32_t *pPropertyCount,
                                                     VkCooperativeMatrixPropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixPropertiesKHR, out, pProperties, pPropertyCount);
   fill_array_sizes_structs(pdev, &out.base, fill_matrix_prop_khr, NULL);
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_GetPhysicalDeviceCooperativeMatrixProperties2EXT(VkPhysicalDevice physicalDevice,
                                                      const VkPhysicalDeviceCooperativeMatrixInfo2EXT *info,
                                                      uint32_t *pPropertyCount,
                                                      VkCooperativeMatrixProperties2EXT *pProperties)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixProperties2EXT, out, pProperties, pPropertyCount);
   bool saturate_flag = !!(info->flags & VK_COOPERATIVE_MATRIX_SATURATING_ACCUMULATION_BIT_EXT);
   if (info->scope == VK_SCOPE_SUBGROUP_KHR)
      fill_array_sizes_structs(pdev, &out.base, fill_matrix_prop2_ext, (void *)&saturate_flag);
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_GetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV(
   VkPhysicalDevice physicalDevice, uint32_t *pPropertyCount,
   VkCooperativeMatrixFlexibleDimensionsPropertiesNV *pProperties)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixFlexibleDimensionsPropertiesNV, out, pProperties, pPropertyCount);
   fill_array_sizes_structs(pdev, &out.base, fill_flexible_matrix_prop_nv, NULL);
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL
radv_GetPhysicalDeviceDescriptorSizeEXT(VkPhysicalDevice physicalDevice, VkDescriptorType descriptorType)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physicalDevice);

   switch (descriptorType) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return pdev->vk.properties.samplerDescriptorSize;
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return pdev->vk.properties.imageDescriptorSize;
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      return RADV_STORAGE_IMAGE_DESC_SIZE;
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      return pdev->vk.properties.bufferDescriptorSize;
   default:
      return 0;
   }
}
