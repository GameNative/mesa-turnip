/*
 * Copyright © 2026 GameNative
 * SPDX-License-Identifier: MIT
 */

#include "common/freedreno_gpu_event.h"

#include "tu_cmd_buffer.h"
#include "tu_cs.h"
#include "tu_device.h"

#include "vk_meta.h"

static const uint32_t copy_memory_indirect_spv[] = {
#include "shaders/copy_memory_indirect.spv.h"
};

static VkResult
tu_get_copy_memory_indirect_pipeline(struct tu_device *device,
                                     VkPipeline *pipeline,
                                     VkPipelineLayout *layout)
{
   static const char key[] = "tu-copy-memory-indirect";

   const VkPushConstantRange pc_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .offset = 0,
      .size = sizeof(VkDeviceAddress),
   };

   VkResult result =
      vk_meta_get_pipeline_layout(&device->vk, &device->meta, NULL, &pc_range,
                                  key, sizeof(key) - 1, layout);
   if (result != VK_SUCCESS)
      return result;

   VkPipeline cached = vk_meta_lookup_pipeline(&device->meta, key,
                                               sizeof(key) - 1);
   if (cached != VK_NULL_HANDLE) {
      *pipeline = cached;
      return VK_SUCCESS;
   }

   const VkShaderModuleCreateInfo module_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(copy_memory_indirect_spv),
      .pCode = copy_memory_indirect_spv,
   };

   const VkComputePipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &module_info,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      },
      .layout = *layout,
   };

   return vk_meta_create_compute_pipeline(&device->vk, &device->meta,
                                          &pipeline_info, key, sizeof(key) - 1,
                                          pipeline);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdCopyMemoryIndirectKHR(VkCommandBuffer commandBuffer,
                            const VkCopyMemoryIndirectInfoKHR *pInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (pInfo->copyCount == 0)
      return;

   VkPipeline pipeline;
   VkPipelineLayout layout;
   VkResult result =
      tu_get_copy_memory_indirect_pipeline(cmd->device, &pipeline, &layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct tu_saved_compute_state state;
   tu_save_compute_state(cmd, &state);

   tu_CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   /* One workgroup per copy. The copies are independent, so they are not
    * ordered against each other, as the extension allows.
    */
   for (uint32_t i = 0; i < pInfo->copyCount; i++) {
      VkDeviceAddress command_address =
         pInfo->copyAddressRange.address +
         (VkDeviceAddress) i * pInfo->copyAddressRange.stride;

      const VkPushConstantsInfoKHR pc_info = {
         .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
         .layout = layout,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .offset = 0,
         .size = sizeof(command_address),
         .pValues = &command_address,
      };
      tu_CmdPushConstants2KHR(commandBuffer, &pc_info);

      tu_dispatch_unaligned(commandBuffer, 64, 1, 1);
   }

   /* Make the copied data visible through UCHE before returning to the
    * application's commands.
    */
   tu_emit_event_write<CHIP>(cmd, &cmd->cs, FD_CACHE_CLEAN);
   tu_emit_event_write<CHIP>(cmd, &cmd->cs, FD_CACHE_INVALIDATE);
   tu_cs_emit_pkt7(&cmd->cs, CP_WAIT_FOR_IDLE, 0);

   tu_restore_compute_state(cmd, &state);
}
TU_GENX(tu_CmdCopyMemoryIndirectKHR);
