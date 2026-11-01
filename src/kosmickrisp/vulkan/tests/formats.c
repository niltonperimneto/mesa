/* SPDX-License-Identifier: MIT */

#include "../kk_buffer_view.h"
#include "../kk_image.h"
#include "../kk_physical_device.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition)                                                       \
   do {                                                                        \
      if (!(condition)) {                                                      \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

int
main(void)
{
   const VkFormat rgb[] = {
      VK_FORMAT_R8G8B8_UNORM,     VK_FORMAT_R8G8B8_SNORM,
      VK_FORMAT_R8G8B8_UINT,      VK_FORMAT_R8G8B8_SINT,
      VK_FORMAT_R16G16B16_UNORM,  VK_FORMAT_R16G16B16_SNORM,
      VK_FORMAT_R16G16B16_UINT,   VK_FORMAT_R16G16B16_SINT,
      VK_FORMAT_R16G16B16_SFLOAT, VK_FORMAT_R32G32B32_UINT,
      VK_FORMAT_R32G32B32_SINT,   VK_FORMAT_R32G32B32_SFLOAT,
   };
   for (uint32_t family = 7; family <= 11; family++) {
      for (unsigned enabled = 0; enabled <= 1; enabled++) {
         struct kk_physical_device pdev = {0};
         pdev.info.gpu_apple_family = family;
         pdev.info.native_rgb_texel_buffer = enabled;
         for (unsigned i = 0; i < ARRAY_SIZE(rgb); i++) {
            VkFormatFeatureFlags2 features =
               kk_get_buffer_format_features(&pdev, rgb[i]);
            CHECK(!!(features & VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT) ==
                  (family >= 11 && enabled));
            CHECK(!(features & VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT));
            CHECK(kk_get_image_format_features(
                     &pdev, rgb[i], VK_IMAGE_TILING_OPTIMAL, 0) == 0);
            CHECK(kk_get_image_format_features(&pdev, rgb[i],
                                               VK_IMAGE_TILING_LINEAR, 0) == 0);
         }
         CHECK(kk_get_buffer_format_features(&pdev, VK_FORMAT_R8G8B8A8_UNORM) &
               VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT);
         CHECK(kk_get_image_format_features(&pdev, VK_FORMAT_R8G8B8A8_UNORM,
                                            VK_IMAGE_TILING_OPTIMAL, 0) &
               VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT);
      }
   }
   return 0;
}
