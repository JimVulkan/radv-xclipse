/*
 * Copyright © 2024 Valve Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#ifndef RADV_BVH_INSTANCE_BOUNDS_H
#define RADV_BVH_INSTANCE_BOUNDS_H

mat3 abs(mat3 in_mat) {
    return mat3(abs(in_mat[0]), abs(in_mat[1]), abs(in_mat[2]));
}

void
update_instance_aabb(inout vk_aabb instance_aabb, vk_aabb blas_aabb, mat3x4 transform)
{
    /* https://zeux.io/2010/10/17/aabb-from-obb-with-component-wise-abs */
    vec3 blas_aabb_center = (blas_aabb.max + blas_aabb.min) / 2.0;
    vec3 blas_aabb_extent = (blas_aabb.max - blas_aabb.min) / 2.0;

    blas_aabb_center = vec4(blas_aabb_center, 1.0f) * transform;
    blas_aabb_extent = blas_aabb_extent * abs(mat3(transform));

    instance_aabb.min = min(instance_aabb.min, blas_aabb_center - blas_aabb_extent);
    instance_aabb.max = max(instance_aabb.max, blas_aabb_center + blas_aabb_extent);
}

#endif
