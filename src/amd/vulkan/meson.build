# Copyright © 2017 Intel Corporation
# SPDX-License-Identifier: MIT

radv_tracepoints = custom_target(
  'radv_tracepoints.[ch]',
  input: ['radv_tracepoints.py', vk_api_xml],
  output: ['radv_tracepoints.c', 'radv_entrypoint_tracepoints.c', 'radv_tracepoints_perfetto.h', 'radv_tracepoints.h'],
  command: [
    prog_python, '@INPUT0@',
    '--import-path', mesa_python_path,
    '--src','@OUTPUT0@',
    '--entrypoints-src', '@OUTPUT1@',
    '--perfetto-hdr', '@OUTPUT2@',
    '--hdr', '@OUTPUT3@',
    '--xml', '@INPUT1@',
  ],
  depend_files: u_trace_py,
)

idep_radv_tracepoints = declare_dependency(
  sources: radv_tracepoints,
)

radv_entrypoints_gen_command = [
  prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
  '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@',
  '--beta', with_vulkan_beta.to_string()
]

radv_entrypoints_gen_command += [
  # RADV entrypooints
  '--prefix', 'radv',

  # Tracing layer entrypoints
  '--device-prefix', 'sqtt',
  '--device-prefix', 'rra',
  '--device-prefix', 'rmv',
  '--device-prefix', 'ctx_roll',
  '--device-prefix', 'utrace',

  # Command buffer annotation layer entrypoints
  '--device-prefix', 'annotate',
]

radv_entrypoints = custom_target(
  'radv_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['radv_entrypoints.h', 'radv_entrypoints.c'],
  command : radv_entrypoints_gen_command,
  depend_files : vk_entrypoints_gen_depend_files,
)

radv_drirc = custom_target(
  'radv_drirc',
  input  : [files('radv_drirc_gen.py'), drirc_gen, '00-radv-defaults.conf', '01-radv-performance.conf'],
  output : ['radv_drirc.c', 'radv_drirc.h'],
  command : [
    prog_python, '@INPUT0@',
    '--import-path', join_paths(dir_source_root, 'src/util'),
    '--drirc-src', '@OUTPUT0@',
    '--drirc-hdr', '@OUTPUT1@',
    '--validate', '@INPUT2@', '@INPUT3@',
  ],
)

libradv_files = files(
  'bvh/bvh_defines.h',
  'layers/radv_app_workarounds.c',
  'layers/radv_ctx_roll_layer.c',
  'layers/radv_rmv_layer.c',
  'layers/radv_rra_layer.c',
  'layers/radv_sqtt_layer.c',
  'layers/radv_utrace_layer.c',
  'meta/radv_meta.c',
  'meta/radv_meta.h',
  'meta/radv_meta_astc_decode.c',
  'meta/radv_meta_bc_decode.c',
  'meta/radv_meta_blit.c',
  'meta/radv_meta_blit2d.c',
  'meta/radv_meta_buffer.c',
  'meta/radv_meta_bufimage.c',
  'meta/radv_meta_clear.c',
  'meta/radv_meta_clear_hiz.c',
  'meta/radv_meta_copy.c',
  'meta/radv_meta_copy_indirect_cs.c',
  'meta/radv_meta_copy_indirect_fs.c',
  'meta/radv_meta_copy_vrs_htile.c',
  'meta/radv_meta_dcc_retile.c',
  'meta/radv_meta_decompress.c',
  'meta/radv_meta_etc_decode.c',
  'meta/radv_meta_fast_clear.c',
  'meta/radv_meta_fmask_copy.c',
  'meta/radv_meta_fmask_expand.c',
  'meta/radv_meta_resolve.c',
  'meta/radv_meta_resolve_cs.c',
  'meta/radv_meta_resolve_fs.c',
  'nir/radv_meta_nir.c',
  'nir/radv_meta_nir.h',
  'nir/radv_nir.h',
  'nir/radv_nir_export_multiview.c',
  'nir/radv_nir_lower_abi.c',
  'nir/radv_nir_lower_call_abi.c',
  'nir/radv_nir_lower_cooperative_matrix.c',
  'nir/radv_nir_lower_descriptors.c',
  'nir/radv_nir_lower_xclipse_filter.c',
  'nir/radv_nir_scattered_reads.c',
  'nir/radv_nir_opt_xclipse_runtime_unroll.c',
  'nir/radv_nir_lower_fs_barycentric.c',
  'nir/radv_nir_lower_fs_intrinsics.c',
  'nir/radv_nir_lower_hit_attrib_derefs.c',
  'nir/radv_nir_lower_immediate_samplers.c',
  'nir/radv_nir_lower_intrinsics_early.c',
  'nir/radv_nir_lower_io.c',
  'nir/radv_nir_lower_opt_fs_frag_pos.c',
  'nir/radv_nir_lower_primitive_shading_rate.c',
  'nir/radv_nir_lower_printf.c',
  'nir/radv_nir_lower_ray_queries.c',
  'nir/radv_nir_lower_passthrough_gs.c',
  'nir/radv_nir_lower_viewport_mask.c',
  'nir/radv_nir_lower_viewport_swizzle.c',
  'nir/radv_nir_lower_vs_inputs.c',
  'nir/radv_nir_opt_fs_builtins.c',
  'nir/radv_nir_opt_tid_function.c',
  'nir/radv_nir_remap_color_attachment.c',
  'nir/radv_nir_rt_common.c',
  'nir/radv_nir_rt_stage_common.c',
  'nir/radv_nir_rt_stage_cps.c',
  'nir/radv_nir_rt_stage_functions.c',
  'nir/radv_nir_rt_stage_monolithic.c',
  'nir/radv_nir_rt_traversal_shader.c',
  'nir/radv_nir_trim_fs_exports.c',
  'tools/radv_debug_hang.c',
  'tools/radv_debug_hang.h',
  'tools/radv_debug_nir.c',
  'tools/radv_debug_nir.h',
  'tools/radv_debug.c',
  'tools/radv_debug.h',
  'tools/radv_rmv.c',
  'tools/radv_rmv.h',
  'tools/radv_rra_gfx10_3.c',
  'tools/radv_rra_gfx12.c',
  'tools/radv_rra.c',
  'tools/radv_rra.h',
  'tools/radv_spm.c',
  'tools/radv_spm.h',
  'tools/radv_sqtt.c',
  'tools/radv_sqtt.h',
  'radv_acceleration_structure.c',
  'radv_android.c',
  'radv_android.h',
  'radv_anti_lag.c',
  'radv_buffer.c',
  'radv_buffer.h',
  'radv_buffer_view.c',
  'radv_buffer_view.h',
  'radv_cmd_buffer.c',
  'radv_cmd_buffer.h',
  'radv_cp_dma.c',
  'radv_cp_dma.h',
  'radv_cp_reg_shadowing.c',
  'radv_cp_reg_shadowing.h',
  'radv_cs.c',
  'radv_cs.h',
  'radv_device.c',
  'radv_device.h',
  'radv_device_memory.c',
  'radv_device_memory.h',
  'radv_descriptors.c',
  'radv_descriptors.h',
  'radv_descriptor_pool.c',
  'radv_descriptor_pool.h',
  'radv_descriptor_set.c',
  'radv_descriptor_set.h',
  'radv_descriptor_update_template.c',
  'radv_descriptor_update_template.h',
  'radv_dgc.c',
  'radv_dgc.h',
  'radv_event.c',
  'radv_event.h',
  'radv_formats.c',
  'radv_formats.h',
  'radv_host_image_copy.c',
  'radv_image.c',
  'radv_image.h',
  'radv_image_view.c',
  'radv_image_view.h',
  'radv_instance.c',
  'radv_instance.h',
  'radv_perfcounter.c',
  'radv_physical_device.c',
  'radv_pipeline.c',
  'radv_pipeline.h',
  'radv_pipeline_binary.c',
  'radv_pipeline_binary.h',
  'radv_pipeline_cache.c',
  'radv_pipeline_cache.h',
  'radv_pipeline_compute.c',
  'radv_pipeline_compute.h',
  'radv_pipeline_graphics.c',
  'radv_pipeline_layout.c',
  'radv_pipeline_layout.h',
  'radv_pipeline_rt.c',
  'radv_pipeline_rt.h',
  'radv_queue.c',
  'radv_xclipse_prof.c',
  'radv_xclipse_prof.h',
  'radv_xclipse_fg.c',
  'radv_xclipse_fg.h',
  'radv_xclipse_swap.c',
  'radv_xclipse_swap.h',
  'radv_xclipse_memstat.c',
  'radv_xclipse_memstat.h',
  'xclipse_fg/xclipse_frame_generation.h',
  'radv_queue.h',
  'radv_radeon_winsys.h',
  'radv_sampler.c',
  'radv_sampler.h',
  'radv_sdma.c',
  'radv_sdma.h',
  'radv_shader.c',
  'radv_shader.h',
  'radv_shader_args.c',
  'radv_shader_args.h',
  'radv_shader_info.c',
  'radv_shader_info.h',
  'radv_shader_object.c',
  'radv_shader_object.h',
  'radv_query.c',
  'radv_query.h',
  'radv_video.c',
  'radv_video.h',
  'radv_video_enc.c',
  'radv_wsi.c',
  'radv_wsi.h',
)

if not with_platform_windows
  libradv_files += files(
    'winsys/amdgpu/radv_amdgpu_bo.c',
    'winsys/amdgpu/radv_amdgpu_bo.h',
    'winsys/amdgpu/radv_amdgpu_cs.c',
    'winsys/amdgpu/radv_amdgpu_cs.h',
    'winsys/amdgpu/radv_amdgpu_winsys.c',
    'winsys/amdgpu/radv_amdgpu_winsys.h',
    'winsys/amdgpu/radv_amdgpu_winsys_public.h',
  )
endif

if amd_with_llvm
  libradv_files += files(
    'radv_llvm_helper.cpp',
    'radv_llvm_helper.h',
    'radv_nir_to_llvm.c',
    'radv_nir_to_llvm.h',
  )
endif

subdir('bvh')

subdir('layers')

# GPU decoders for the BC formats the texture unit may lack (BC4/BC5/BC6H/BC7).
# One variant per decoded-plane format; see radv_meta_bc_decode.c.
radv_bc_decoder_spv = []
foreach v : [['unorm8', 'BC_OUT_UNORM8'], ['snorm8', 'BC_OUT_SNORM8'], ['f16', 'BC_OUT_F16'],
             ['u32x4', 'BC_OUT_U32X4'], ['eac', 'BC_OUT_EAC'], ['bc3', 'BC_OUT_BC3'],
             ['eacbuf', 'BC_OUT_EACBUF'], ['bc3buf', 'BC_OUT_BC3BUF'],
             ['eacr', 'BC_OUT_EAC_R'], ['eacrbuf', 'BC_OUT_EACRBUF'], ['rg11b10', 'BC_OUT_RG11B10'],
             ['astc7', 'BC_OUT_ASTC7'], ['astc7buf', 'BC_OUT_ASTC7BUF']]
  radv_bc_decoder_spv += custom_target(
    'bc_decoder_@0@_spv.h'.format(v[0]),
    input : bc_decoder_glsl_file,
    output : 'bc_decoder_@0@_spv.h'.format(v[0]),
    command : [
      prog_glslang, '-V', '-S', 'comp', '-x', '-D@0@'.format(v[1]), '-DBC_BLOCK_CACHE',
      '-o', '@OUTPUT@', '@INPUT@', glslang_quiet, glslang_depfile,
    ],
    depfile : 'bc_decoder_@0@_spv.h.d'.format(v[0]),
  )
endforeach
libradv_files += radv_bc_decoder_spv

# Software fp64 library (Xclipse 920 has no working f64 ALU); see radv_lower_soft_fp64.
libradv_files += custom_target(
  'float64_spv.h',
  input : [glsl2spirv, float64_glsl_file],
  output : 'float64_spv.h',
  command : [
    prog_python, '@INPUT@', '@OUTPUT@',
    prog_glslang,
    '--vn', 'float64_spv_source',
    '--glsl-version', '450',
    '-Olib',
    glslang_depfile,
  ],
  depfile : 'float64_spv.h.d',
)

radv_deps = []
radv_flags = cc.get_supported_arguments(['-Wimplicit-fallthrough', '-Wshadow'])

if with_amdgpu_virtio
  radv_flags += '-DHAVE_AMDGPU_VIRTIO'
endif

if with_platform_x11
  radv_deps += dep_xcb_dri3
endif

if with_platform_wayland
  radv_deps += dep_wayland_client
endif

if with_xlib_lease
  radv_deps += [dep_xlib_xrandr]
endif

if with_platform_android
  radv_deps += dep_android
endif

radv_build_id = get_option('radv-build-id')
if radv_build_id != ''
  radv_flags += '-DRADV_BUILD_ID_OVERRIDE="' + radv_build_id + '"'
endif

radv_u_trace = get_option('radv-u_trace')
if radv_u_trace
  radv_flags += '-DRADV_U_TRACE=1'
endif

# the frame generator's NPU model (radv_xclipse_fg.c), embedded so apps need no file access
radv_xclipse_fg_model = custom_target(
  'radv_xclipse_fg_model.h',
  input : [files_xxd, 'xclipse_fg/fg32x5q_256_npu.nnc'],
  output : 'radv_xclipse_fg_model.h',
  command : [prog_python, '@INPUT0@', '-b', '@INPUT1@', '@OUTPUT@', '-n', 'fgx_model'],
)

libvulkan_radeon = shared_library(
  'vulkan_radeon',
  [libradv_files, radv_entrypoints, radv_drirc, sha1_h, bvh_spv, radv_annotate_layer,
   radv_xclipse_fg_model],
  vs_module_defs : vulkan_api_def,
  include_directories : [
    inc_include, inc_src, inc_amd, inc_amd_common, inc_amd_common_llvm,
    inc_util, inc_virtio_gpu
  ],
  link_with : [
    libamd_common, libamd_common_llvm, libamdgpu_addrlib,
  ],
  dependencies : [
    dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
    dep_valgrind, radv_deps, idep_aco,
    idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
    idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig,
    idep_radv_tracepoints,
  ],
  c_args : [no_override_init_args, radv_flags, c_msvc_compat_args],
  cpp_args : [radv_flags, cpp_msvc_compat_args],
  link_args : [
    ld_args_build_id, ld_args_bsymbolic, ld_args_gc_sections, vulkan_icd_link_args,
  ],
  link_depends : vulkan_icd_link_depends,
  gnu_symbol_visibility : 'hidden',
  name_prefix : host_machine.system() == 'windows' ? '' : [],
  install : true,
)

if with_symbols_check
  test(
    'radv symbols check',
    symbols_check,
    args : [
      '--lib', libvulkan_radeon,
      '--symbols-file', vulkan_icd_symbols,
      '--ignore-symbol', 'ac_init_shared_llvm_once',
      symbols_check_args,
    ],
    suite : ['amd'],
  )
endif

icd_file_name = libname_prefix + 'vulkan_radeon.' + libname_suffix

icd_command = [
  prog_python, '@INPUT0@',
  '--api-version', '1.4', '--xml', '@INPUT1@',
  '--sizeof-pointer', sizeof_pointer,
  '--icd-lib-path', vulkan_icd_lib_path,
  '--icd-filename', icd_file_name,
  '--out', '@OUTPUT@',
]
if with_platform_windows
  icd_command += '--use-backslash'
endif

radeon_icd = custom_target(
  'radeon_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'radeon_icd.' + vulkan_manifest_suffix,
  command : icd_command,
  build_by_default : true,
  install_dir : with_vulkan_icd_dir,
  install_tag : 'runtime',
  install : true,
)

_dev_icdname = 'radeon_devenv_icd.@0@.json'.format(host_machine.cpu())
_dev_icd = custom_target(
  'radeon_devenv_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : _dev_icdname,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.4', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', meson.current_build_dir(),
    '--icd-filename', icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
)

devenv.append('VK_DRIVER_FILES', _dev_icd.full_path())

if with_tests
  test(
    'radv_xclipse_scratch',
    executable('radv_xclipse_scratch', 'tests/xclipse_scratch.c', include_directories : include_directories('.')),
    suite : ['amd'],
  )
endif

if with_radv_tests
  test(
    'radv_tests',
    executable(
      'radv_tests',
      files(
        'nir/radv_nir_lower_hit_attrib_derefs.c',
        'tests/radv_nir_lower_hit_attrib_derefs_tests.cpp',
        'tests/helpers.cpp',
        'tests/helpers.h',
        'tests/drirc.cpp',
        'tests/misc.cpp',
      ),
      cpp_args : [cpp_msvc_compat_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [
        inc_include,
        inc_src,
        inc_amd,
        inc_amd_common,
        inc_compiler,
        inc_util,
        include_directories('.'),
      ],
      link_with  : [ libamd_common, libvulkan_radeon, libamdgpu_noop_drm_shim ],
      dependencies : [dep_llvm, dep_thread, idep_gtest, idep_nir, idep_mesautil, idep_vulkan_util_headers],
    ),
    suite : ['compiler', 'nir'],
    protocol : 'gtest',
    env : [
      'LD_PRELOAD=@0@'.format(libamdgpu_noop_drm_shim.full_path()),
      'AMDGPU_GPU_ID=navi21',
    ],
  )
endif
