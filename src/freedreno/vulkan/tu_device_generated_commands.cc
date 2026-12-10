/*
 * Copyright © 2026 GameNative
 * SPDX-License-Identifier: MIT
 */

#include "tu_device_generated_commands.h"

#include "tu_device.h"

VKAPI_ATTR VkResult VKAPI_CALL
tu_CreateIndirectCommandsLayoutEXT(
   VkDevice _device,
   const VkIndirectCommandsLayoutCreateInfoEXT *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkIndirectCommandsLayoutEXT *pIndirectCommandsLayout)
{
   VK_FROM_HANDLE(tu_device, device, _device);

   for (uint32_t i = 0; i < pCreateInfo->tokenCount; i++) {
      switch (pCreateInfo->pTokens[i].type) {
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT:
         break;
      default:
         return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      }
   }

   struct tu_indirect_command_layout *layout =
      (struct tu_indirect_command_layout *) vk_indirect_command_layout_create(
         &device->vk, pCreateInfo, pAllocator,
         sizeof(struct tu_indirect_command_layout));
   if (!layout)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   *pIndirectCommandsLayout = tu_indirect_command_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
tu_DestroyIndirectCommandsLayoutEXT(
   VkDevice _device,
   VkIndirectCommandsLayoutEXT indirectCommandsLayout,
   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   VK_FROM_HANDLE(tu_indirect_command_layout, layout, indirectCommandsLayout);

   if (!layout)
      return;

   vk_indirect_command_layout_destroy(&device->vk, pAllocator, &layout->vk);
}

VKAPI_ATTR void VKAPI_CALL
tu_GetGeneratedCommandsMemoryRequirementsEXT(
   VkDevice _device,
   const VkGeneratedCommandsMemoryRequirementsInfoEXT *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   VK_FROM_HANDLE(tu_indirect_command_layout, tu_layout,
                  pInfo->indirectCommandsLayout);
   const struct vk_indirect_command_layout *layout = &tu_layout->vk;

   /* Sized with 16 bytes of slack per sequence over tu_dgc_slot_size(). */
   uint64_t seq_size = align(layout->stride + 271, 16) +
                       (tu_dgc_is_dispatch(layout) ? TU_DGC_DRIVER_PARAMS_SIZE : 0);
   assert(seq_size >= tu_dgc_slot_size(layout));

   pMemoryRequirements->memoryRequirements.size =
      (uint64_t) pInfo->maxSequenceCount * seq_size + TU_DGC_HEADER_SIZE;
   pMemoryRequirements->memoryRequirements.alignment = 64;
   pMemoryRequirements->memoryRequirements.memoryTypeBits =
      BITFIELD_MASK(device->physical_device->memory.type_count);
}
