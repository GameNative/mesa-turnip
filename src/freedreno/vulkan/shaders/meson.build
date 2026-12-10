# Copyright © 2026 GameNative
# SPDX-License-Identifier: MIT

# source file, output name
tu_meta_shaders = [
  ['copy_memory_indirect.comp', 'copy_memory_indirect'],
]

tu_meta_spv = []
foreach s : tu_meta_shaders
  command = [
    prog_glslang, '-V', '--target-env', 'spirv1.5', '-x', '-o', '@OUTPUT@', '@INPUT@'
  ]
  command += glslang_quiet
  command += vk_glsl_shader_preamble

  tu_meta_spv += custom_target(
    s[1] + '.spv.h',
    input : s[0],
    output : s[1] + '.spv.h',
    command : command,
  )
endforeach
