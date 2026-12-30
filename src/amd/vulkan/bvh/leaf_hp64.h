/*
 * Copyright 2026 JimVulkan
 *
 * SPDX-License-Identifier: MIT
 */

/* leaf.comp for acceleration structures with HP64 box nodes. RADV_HP64_HALVES is 2 with RADV_BUILD_FLAG_HP64_WIDE. */

#include "bvh_defines.h"
#define VK_USED_BUILD_FLAGS VK_LEAF_BUILD_FLAGS
#include "bvh_helpers.h"
#include "bvh_hp64.h"
#include "instance_bounds.h"

#define RADV_HP64_BOX_TYPE (RADV_HP64_HALVES == 2 ? radv_bvh_node_hp64_wide : radv_bvh_node_hp64)

void
add_box_children(inout vk_aabb aabb, VOID_REF node_addr, mat3x4 transform)
{
   for (uint32_t h = 0; h < RADV_HP64_HALVES; ++h) {
      radv_bvh_hp64_node node = DEREF(REF(radv_bvh_hp64_node)OFFSET(node_addr, h * 64));
      for (uint32_t i = 0; i < 4; ++i) {
         if (radv_hp64_child_type(node.dwords[0], node.dwords[1], i) == RADV_HP64_INVALID_TYPE)
            break;
         update_instance_aabb(aabb, radv_decode_hp64_child(node, i), transform);
      }
   }
}

vk_aabb
calculate_fine_instance_node_bounds(VOID_REF bvh, mat3x4 transform)
{
   bvh = OFFSET(bvh, DEREF(REF(radv_accel_struct_header)(bvh)).bvh_offset);

   vk_aabb aabb = vk_aabb(vec3(INFINITY), vec3(-INFINITY));
   for (uint32_t h = 0; h < RADV_HP64_HALVES; ++h) {
      radv_bvh_hp64_node root = DEREF(REF(radv_bvh_hp64_node)OFFSET(bvh, h * 64));
      if (h == 0 && radv_hp64_child_type(root.dwords[0], root.dwords[1], 0) == RADV_HP64_INVALID_TYPE)
         return vk_aabb(vec3(NAN), vec3(NAN));

      uint32_t child_offset = (root.dwords[0] & 0x1fffffff) * 64;
      for (uint32_t i = 0; i < 4; ++i) {
         uint32_t type = radv_hp64_child_type(root.dwords[0], root.dwords[1], i);
         if (type == RADV_HP64_INVALID_TYPE)
            break;

         if (type == RADV_HP64_BOX_TYPE)
            add_box_children(aabb, OFFSET(bvh, child_offset), transform);
         else
            update_instance_aabb(aabb, radv_decode_hp64_child(root, i), transform);

         child_offset += radv_hp64_node_size(type);
      }
   }

   return aabb;
}

#define CALCULATE_FINE_INSTANCE_NODE_BOUNDS calculate_fine_instance_node_bounds

#include "leaf.h"
