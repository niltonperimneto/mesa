/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader_nir.h"
#include "nir_serialize.h"

bool
kk_shader_nir_store(struct kk_shader_nir *recipe, const nir_shader *nir)
{
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, false);
   if (blob.out_of_memory) {
      blob_finish(&blob);
      return false;
   }
   blob_finish_get_buffer(&blob, &recipe->data, &recipe->size);
   return true;
}

nir_shader *
kk_shader_nir_load(const struct kk_shader_nir *recipe,
                   const nir_shader_compiler_options *options)
{
   if (!recipe->data || recipe->size == 0)
      return NULL;
   struct blob_reader blob;
   blob_reader_init(&blob, recipe->data, recipe->size);
   nir_shader *nir = nir_deserialize(NULL, options, &blob);
   if (!nir || blob.overrun || blob.current != blob.end) {
      ralloc_free(nir);
      return NULL;
   }
   return nir;
}

void
kk_shader_nir_write(struct blob *blob, const struct kk_shader_nir *recipe)
{
   blob_write_uint64(blob, recipe->size);
   blob_write_bytes(blob, recipe->data, recipe->size);
}

VkResult
kk_shader_nir_read(struct blob_reader *blob, struct kk_shader_nir *recipe)
{
   uint64_t size = blob_read_uint64(blob);
   if (blob->overrun || size == 0 || size > (size_t)(blob->end - blob->current))
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
   recipe->data = malloc(size);
   if (!recipe->data)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   recipe->size = size;
   blob_copy_bytes(blob, recipe->data, size);
   return VK_SUCCESS;
}
