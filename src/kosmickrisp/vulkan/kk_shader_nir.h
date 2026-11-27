/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_SHADER_NIR_H
#define KK_SHADER_NIR_H

#include "util/blob.h"
#include "nir.h"
#include <stdlib.h>
#include <vulkan/vulkan_core.h>

struct kk_shader_nir {
   void *data;
   size_t size;
};

bool kk_shader_nir_store(struct kk_shader_nir *recipe, const nir_shader *nir);
nir_shader *kk_shader_nir_load(const struct kk_shader_nir *recipe,
                               const nir_shader_compiler_options *options);
void kk_shader_nir_write(struct blob *blob, const struct kk_shader_nir *recipe);
VkResult kk_shader_nir_read(struct blob_reader *blob,
                            struct kk_shader_nir *recipe);

static inline void
kk_shader_nir_finish(struct kk_shader_nir *recipe)
{
   free(recipe->data);
   *recipe = (struct kk_shader_nir){0};
}

#endif
