/*
 * Copyright 2026 JimVulkan
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef RADV_BVH_HP64_H
#define RADV_BVH_HP64_H

#include "bvh_helpers.h"

/* Encoding and decoding of radv_bvh_hp64_node, see bvh_defines.h for the layout. */

#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38
#endif

#define RADV_HP64_INVALID_TYPE  2
#define RADV_HP64_MAX_MANTISSA  0x1ffff
#define RADV_HP64_SIGN          0x20000

/* Exponents below this one don't increase the precision, to keep 2^(16 - exponent) a normal float. */
#define RADV_HP64_MIN_EXPONENT  (-100)

uint32_t
radv_hp64_child_type(uint32_t dword0, uint32_t dword1, uint32_t child)
{
   return child == 0 ? dword0 >> 29 : (dword1 >> (child * 3 - 3)) & 7;
}

uint32_t
radv_hp64_node_size(uint32_t type)
{
   return type == radv_bvh_node_instance || type == radv_bvh_node_hp64_wide ? 128 : 64;
}

float
radv_hp64_exp2(int32_t e)
{
   return uintBitsToFloat(uint32_t(e + 127) << 23);
}

int32_t
radv_hp64_exponent(float max_abs)
{
   int32_t e = max(int32_t(floatBitsToUint(max_abs) >> 23) - 127, RADV_HP64_MIN_EXPONENT);
   /* Coordinates are rounded away from the inside of the box, which can carry into the next bit. */
   if (ceil(max_abs * radv_hp64_exp2(16 - e)) > float(RADV_HP64_MAX_MANTISSA))
      e++;
   return min(e, 127);
}

uint32_t
radv_hp64_pack_coord(float scaled)
{
   int32_t m = clamp(int32_t(scaled), -RADV_HP64_MAX_MANTISSA, RADV_HP64_MAX_MANTISSA);
   return m < 0 ? uint32_t(-m) | RADV_HP64_SIGN : uint32_t(m);
}

float
radv_hp64_unpack_coord(uint32_t bits, float scale)
{
   float m = float(bits & RADV_HP64_MAX_MANTISSA) * scale;
   return (bits & RADV_HP64_SIGN) != 0 ? -m : m;
}

/* The 108 bits of a child box */
uvec4
radv_hp64_pack_box(uvec3 lo, uvec3 hi)
{
   return uvec4(lo.x | (lo.y << 18), (lo.y >> 14) | (lo.z << 4) | (hi.x << 22), (hi.x >> 10) | (hi.y << 8) | (hi.z << 26),
                hi.z >> 6);
}

uvec4
radv_hp64_shift_left(uvec4 bits, uint32_t shift)
{
   return (bits << shift) | uvec4(0, bits.xyz >> (32 - shift));
}

uvec4
radv_hp64_shift_right(uvec4 bits, uint32_t next, uint32_t shift)
{
   return (bits >> shift) | uvec4(bits.yzw << (32 - shift), next << (32 - shift));
}

/* children_offset is the offset of the first child. aabbs[i] is only read for i < child_count. */
void
radv_encode_hp64(REF(radv_bvh_hp64_node) dst, uint32_t children_offset, uint32_t types[4], uint32_t flags,
                 vk_aabb aabbs[4], uint32_t child_count)
{
   vec3 max_abs = vec3(0.0);
   for (uint32_t i = 0; i < 4; i++) {
      if (i < child_count)
         max_abs = max(max_abs, max(abs(aabbs[i].min), abs(aabbs[i].max)));
   }
   max_abs = min(max_abs, vec3(FLT_MAX));

   ivec3 e = ivec3(radv_hp64_exponent(max_abs.x), radv_hp64_exponent(max_abs.y), radv_hp64_exponent(max_abs.z));
   vec3 scale = vec3(radv_hp64_exp2(16 - e.x), radv_hp64_exp2(16 - e.y), radv_hp64_exp2(16 - e.z));

   uvec4 boxes[4];
   for (uint32_t i = 0; i < 4; i++) {
      uvec3 lo = uvec3(RADV_HP64_MAX_MANTISSA);
      uvec3 hi = uvec3(RADV_HP64_MAX_MANTISSA | RADV_HP64_SIGN);
      if (i < child_count) {
         vec3 child_min = floor(clamp(aabbs[i].min, vec3(-FLT_MAX), vec3(FLT_MAX)) * scale);
         vec3 child_max = ceil(clamp(aabbs[i].max, vec3(-FLT_MAX), vec3(FLT_MAX)) * scale);
         lo = uvec3(radv_hp64_pack_coord(child_min.x), radv_hp64_pack_coord(child_min.y),
                    radv_hp64_pack_coord(child_min.z));
         hi = uvec3(radv_hp64_pack_coord(child_max.x), radv_hp64_pack_coord(child_max.y),
                    radv_hp64_pack_coord(child_max.z));
      } else {
         types[i] = RADV_HP64_INVALID_TYPE;
      }
      boxes[i] = radv_hp64_pack_box(lo, hi);
   }

   uvec3 biased = uvec3(e + 127);

   /* The boxes start at the bits 80, 188, 296 and 404. */
   uvec4 box0 = radv_hp64_shift_left(boxes[0], 16);
   uvec4 box1 = radv_hp64_shift_left(boxes[1], 28);
   uvec4 box2 = radv_hp64_shift_left(boxes[2], 8);
   uvec4 box3 = radv_hp64_shift_left(boxes[3], 20);

   DEREF(dst).dwords[0] = (children_offset >> 6) | (types[0] << 29);
   DEREF(dst).dwords[1] =
      types[1] | (types[2] << 3) | (types[3] << 6) | ((flags & 0x7fff) << 9) | (biased.x << 24);
   DEREF(dst).dwords[2] = biased.y | (biased.z << 8) | box0.x;
   DEREF(dst).dwords[3] = box0.y;
   DEREF(dst).dwords[4] = box0.z;
   DEREF(dst).dwords[5] = box0.w | box1.x;
   DEREF(dst).dwords[6] = box1.y;
   DEREF(dst).dwords[7] = box1.z;
   DEREF(dst).dwords[8] = box1.w;
   DEREF(dst).dwords[9] = (boxes[1].w >> 4) | box2.x;
   DEREF(dst).dwords[10] = box2.y;
   DEREF(dst).dwords[11] = box2.z;
   DEREF(dst).dwords[12] = box2.w | box3.x;
   DEREF(dst).dwords[13] = box3.y;
   DEREF(dst).dwords[14] = box3.z;
   DEREF(dst).dwords[15] = box3.w;
}

vk_aabb
radv_decode_hp64_child(radv_bvh_hp64_node node, uint32_t child)
{
   uvec4 box;
   if (child == 0)
      box = radv_hp64_shift_right(uvec4(node.dwords[2], node.dwords[3], node.dwords[4], node.dwords[5]), 0, 16);
   else if (child == 1)
      box = radv_hp64_shift_right(uvec4(node.dwords[5], node.dwords[6], node.dwords[7], node.dwords[8]), node.dwords[9],
                                  28);
   else if (child == 2)
      box = radv_hp64_shift_right(uvec4(node.dwords[9], node.dwords[10], node.dwords[11], node.dwords[12]), 0, 8);
   else
      box = radv_hp64_shift_right(uvec4(node.dwords[12], node.dwords[13], node.dwords[14], node.dwords[15]), 0, 20);

   vec3 scale = vec3(radv_hp64_exp2(int32_t(node.dwords[1] >> 24) - 127 - 16),
                     radv_hp64_exp2(int32_t(node.dwords[2] & 0xff) - 127 - 16),
                     radv_hp64_exp2(int32_t((node.dwords[2] >> 8) & 0xff) - 127 - 16));

   vk_aabb aabb;
   aabb.min.x = radv_hp64_unpack_coord(box.x, scale.x);
   aabb.min.y = radv_hp64_unpack_coord((box.x >> 18) | (box.y << 14), scale.y);
   aabb.min.z = radv_hp64_unpack_coord(box.y >> 4, scale.z);
   aabb.max.x = radv_hp64_unpack_coord((box.y >> 22) | (box.z << 10), scale.x);
   aabb.max.y = radv_hp64_unpack_coord(box.z >> 8, scale.y);
   aabb.max.z = radv_hp64_unpack_coord((box.z >> 26) | (box.w << 6), scale.z);
   return aabb;
}

#endif
