/*
 * Copyright © 2026 GameNative
 * SPDX-License-Identifier: MIT
 */

#ifndef TU_DEVICE_GENERATED_COMMANDS_H
#define TU_DEVICE_GENERATED_COMMANDS_H

#include "tu_common.h"

#include "vk_device_generated_commands.h"

/* Layout of the preprocess buffer.
 *
 * The first 64 bytes are a header. Sequence i then owns a slot at
 * 64 + i * slot_size:
 *
 *   [0, stride)              copy of the sequence's indirect record
 *   [A, A + 256)             push constant image (A = align(stride, 16))
 *   [A + 256, A + 320)       compute driver params (dispatch layouts only)
 *
 * The push constant image and the driver params are read by the GPU with
 * 16-byte aligned loads, which is why A is aligned.
 */
#define TU_DGC_HEADER_SIZE 64
#define TU_DGC_PUSH_CONSTS_SIZE MAX_PUSH_CONSTANTS_SIZE
#define TU_DGC_DRIVER_PARAMS_SIZE 64

struct tu_indirect_command_layout {
   struct vk_indirect_command_layout vk;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(tu_indirect_command_layout, vk.base,
                               VkIndirectCommandsLayoutEXT,
                               VK_OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT)

static inline bool
tu_dgc_is_dispatch(const struct vk_indirect_command_layout *layout)
{
   return layout->dgc_info & BITFIELD_BIT(MESA_VK_DGC_DISPATCH);
}

static inline uint32_t
tu_dgc_push_consts_offset(const struct vk_indirect_command_layout *layout)
{
   return align(layout->stride, 16);
}

static inline uint32_t
tu_dgc_driver_params_offset(const struct vk_indirect_command_layout *layout)
{
   return tu_dgc_push_consts_offset(layout) + TU_DGC_PUSH_CONSTS_SIZE;
}

static inline uint32_t
tu_dgc_slot_size(const struct vk_indirect_command_layout *layout)
{
   return tu_dgc_driver_params_offset(layout) +
          (tu_dgc_is_dispatch(layout) ? TU_DGC_DRIVER_PARAMS_SIZE : 0);
}

static inline uint64_t
tu_dgc_slot_iova(const struct vk_indirect_command_layout *layout,
                 uint64_t preprocess_iova, uint32_t seq)
{
   return preprocess_iova + TU_DGC_HEADER_SIZE +
          (uint64_t) seq * tu_dgc_slot_size(layout);
}

#endif /* TU_DEVICE_GENERATED_COMMANDS_H */
