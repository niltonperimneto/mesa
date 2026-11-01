/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_wsi.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_dispatch_trampolines.h"
#include "kk_entrypoints.h"
#include "kk_image.h"
#include "kk_instance.h"
#include "wsi_common.h"
#include "util/os_time.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

static PFN_vkVoidFunction
kk_instance_get_proc_addr_unchecked(const struct vk_instance *instance,
                                    const char *name)
{
   PFN_vkVoidFunction func;

   if (instance == NULL || name == NULL)
      return NULL;

   func = vk_instance_dispatch_table_get(&instance->dispatch_table, name);
   if (func != NULL)
      return func;

   func = vk_physical_device_dispatch_table_get(&kk_physical_device_trampolines,
                                                name);
   if (func != NULL)
      return func;

   func = vk_device_dispatch_table_get(&kk_device_trampolines, name);
   if (func != NULL)
      return func;

   return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
kk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
   return kk_instance_get_proc_addr_unchecked(pdev->vk.instance, pName);
}

static VkResult
kk_bind_drawable_to_vkimage(VkImage vk_image, void *drawable)
{
   VK_FROM_HANDLE(kk_image, image, vk_image);
   mtl_texture *texture = mtl_drawable_get_texture(drawable);

   /* This should only be called for swapchain binding. */
   assert(image->plane_count == 1);
   struct kk_image_plane *plane = &image->planes[0];
   if (plane->mtl_handle)
      mtl_release(plane->mtl_handle);
   if (plane->mtl_handle_array)
      mtl_release(plane->mtl_handle_array);
   plane->mtl_handle = mtl_retain(texture);
   plane->mtl_handle_array = NULL;
   plane->addr = mtl_texture_get_gpu_resource_id(texture);

   return VK_SUCCESS;
}

static void
kk_wsi_cmd_blit_image(VkCommandBuffer vk_cmd, const VkBlitImageInfo2 *blit_info,
                      bool opaque_alpha)
{
   VK_FROM_HANDLE(kk_image, src, blit_info->srcImage);

   /* The blit samples the source through a view the meta path creates for
    * itself, and that view is where the alpha gets dropped. The value is a
    * property of the swapchain, so it never changes for a given image. */
   src->wsi_opaque_alpha = opaque_alpha;

   kk_CmdBlitImage2(vk_cmd, blit_info);
}

static void
kk_encode_drawable_present(VkCommandBuffer vk_cmd, void *drawable)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, vk_cmd);
   mtl_retain(drawable);
   cmd->drawable = drawable;
}

static struct vk_queue *kk_get_blit_queue(VkDevice device);

static void *
kk_get_mtl4_command_queue(VkDevice device)
{
   struct vk_queue *vk_queue = kk_get_blit_queue(device);
   if (!vk_queue)
      return NULL;

   return container_of(vk_queue, struct kk_queue, vk)->mtl_handle;
}

static struct vk_queue *
kk_get_blit_queue(VkDevice device)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   if (!dev->has_queue)
      return NULL;

   /* WSI gets its own queue so waitForDrawable never stalls the app. */
   simple_mtx_lock(&dev->blit_queue_mutex);
   if (!dev->blit_queue_initialized) {
      /* Both WSI callbacks must select the same queue, even after failure. */
      dev->blit_queue_initialized = true;
      const VkDeviceQueueCreateInfo queue_info = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = 0,
         .queueCount = 1,
      };
      VkResult result = kk_queue_init(dev, &dev->blit_queue, &queue_info, 0);
      if (result == VK_SUCCESS)
         dev->has_blit_queue = true;
      else
         mesa_logw("kk: failed to create the WSI queue");
   }
   struct vk_queue *queue =
      dev->has_blit_queue ? &dev->blit_queue.vk : &dev->queue.vk;
   simple_mtx_unlock(&dev->blit_queue_mutex);

   return queue;
}

VkResult
kk_init_wsi(struct kk_physical_device *pdev)
{
   struct wsi_device_options wsi_options = {.sw_device = false};
   struct wsi_device *wsi = &pdev->wsi_device;
   VkResult result =
      wsi_device_init(wsi, kk_physical_device_to_handle(pdev), kk_wsi_proc_addr,
                      &pdev->vk.instance->alloc,
                      0u,   // Not relevant for metal wsi
                      NULL, // Not relevant for metal
                      &wsi_options);
   if (result != VK_SUCCESS)
      return result;

   wsi->metal.bind_drawable_to_vkimage = kk_bind_drawable_to_vkimage;
   wsi->metal.encode_drawable_present = kk_encode_drawable_present;
   wsi->metal.cmd_blit_image = kk_wsi_cmd_blit_image;
   wsi->metal.get_mtl4_command_queue = kk_get_mtl4_command_queue;
   wsi->get_blit_queue = kk_get_blit_queue;

   pdev->vk.wsi_device = wsi;

   return result;
}

void
kk_finish_wsi(struct kk_physical_device *pdev)
{
   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi_device, &pdev->vk.instance->alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_QueuePresentKHR(VkQueue _queue, const VkPresentInfoKHR *info)
{
   VK_FROM_HANDLE(vk_queue, vk_queue, _queue);
   struct kk_queue *queue = container_of(vk_queue, struct kk_queue, vk);
   struct kk_device *dev = kk_queue_device(queue);
   int64_t start = dev->present_log_path ? os_time_get_nano() : 0;
   VkResult result = wsi_common_queue_present(dev->vk.physical->wsi_device,
                                              &queue->vk, info);
   if (dev->present_log_path) {
      int64_t end = os_time_get_nano();
      if (!dev->present_log) {
         dev->present_log = fopen(dev->present_log_path, "a");
         if (!dev->present_log) {
            fprintf(stderr, "KK cannot open presentation log\n");
            dev->present_log_path = NULL;
         } else {
            setvbuf(dev->present_log, NULL, _IOLBF, 0);
         }
      }
      if (dev->present_log)
         fprintf(dev->present_log, "%lld,%lld,%d,%u\n",
                 (long long)start, (long long)end, result,
                 info->swapchainCount);
   }
   if (dev->capture_trigger)
      mtl_bounded_capture_present(dev, dev->mtl_handle, dev->capture_trigger,
         dev->capture_directory, dev->capture_frames,
         result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR);
   return result;
}
