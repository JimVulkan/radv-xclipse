/*
 * Copyright 2026 JimVulkan
 * SPDX-License-Identifier: MIT
 */

/*
 * radv_logcat.h -- verbose Xclipse bring-up trace (logcat tag RADV_XCLIPSE), printed at
 * debug.radv_xclipse_log level 2. See ac_xclipse_log.h.
 */
#ifndef RADV_LOGCAT_H
#define RADV_LOGCAT_H

#ifdef __cplusplus
extern "C" {
#endif

void radv_log_msg(const char *fmt, ...);
int ac_xclipse_log_level(void);
extern int ac_xclipse_log_cur;
extern unsigned ac_xclipse_log_poll;

/* ac_xclipse_log_level() without the call in the usual case: logging off and no property poll due
 * (the same 1 call in 4096 polls). The out-of-line call per draw was 1% of draw recording on the
 * 550 (simpleperf). */
static inline int
radv_log_level_fast(void)
{
   if (__builtin_expect(ac_xclipse_log_cur == 0, 1) && (ac_xclipse_log_poll & 0xfff)) {
      ac_xclipse_log_poll++;
      return 0;
   }
   return ac_xclipse_log_level();
}

#ifdef __cplusplus
}
#endif

/* The level is tested before the arguments are evaluated: the per-draw trace has ~30 of them, and
 * evaluating and passing them cost 2% of draw recording with logging off (simpleperf, 920). */
#define RADV_LOG_(fmt, ...)                                                                           do {                                                                                                  if (__builtin_expect(radv_log_level_fast() >= 2, 0))                                                 radv_log_msg(fmt, ##__VA_ARGS__);                                                            } while (0)
#define RADV_LOGI(fmt, ...) RADV_LOG_(fmt, ##__VA_ARGS__)
#define RADV_LOGE(fmt, ...) RADV_LOG_(fmt, ##__VA_ARGS__)
#define RADV_LOGW(fmt, ...) RADV_LOG_(fmt, ##__VA_ARGS__)
#define RADV_LOGD(fmt, ...) RADV_LOG_(fmt, ##__VA_ARGS__)

#endif /* RADV_LOGCAT_H */
