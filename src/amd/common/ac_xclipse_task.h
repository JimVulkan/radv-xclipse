/* SPDX-License-Identifier: MIT */
#ifndef AC_XCLIPSE_TASK_H
#define AC_XCLIPSE_TASK_H

/* Private emulated task ring SGPR. The low bits encode the modular bias;
 * bit 31 requests a 0/1 instance count for the split consumer only. The
 * largest legal workgroup index (2^22 - 1) plus this and the low bias
 * cannot overflow the unsigned add in task_ring_entry_index. */
#define AC_XCLIPSE_TASK_SPLIT (1u << 31)

/* A strip has length L, unit U and span S=floor(1023/U). For k>=2
 * tiles, volume >= (k-1)*S*U + U >= k*512: S*U >= 512 and
 * (S+1)*U >= 1024. If k=1 the whole grid fits (axis chosen from
 * the largest fitting prefix). Hence <= 2^22 / 512 tiles. */
#define AC_X940_TASK_CAPACITY 1023u
#define AC_X940_TASK_TILES 8192u
#define AC_X940_TILE_BYTES 48u
#define AC_X940_TILE_ACTIVE 44u

#endif
