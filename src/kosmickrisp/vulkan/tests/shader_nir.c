/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader_nir.h"
#include "nir_builder.h"

#include <stdio.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static const nir_shader_compiler_options options = {0};

int
main(void)
{
   glsl_type_singleton_init_or_ref();

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &options,
                                                  "shader_nir");
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .base = VARYING_SLOT_POS, .write_mask = 15,
                    .io_semantics = {.location = VARYING_SLOT_POS});
   nir_shader_gather_info(b.shader, b.impl);

   struct kk_shader_nir recipe = {0}, same = {0};
   CHECK(kk_shader_nir_store(&recipe, b.shader));
   CHECK(kk_shader_nir_store(&same, b.shader));
   CHECK(recipe.size == same.size &&
         !memcmp(recipe.data, same.data, recipe.size));
   ralloc_free(b.shader);

   struct blob binary;
   blob_init(&binary);
   kk_shader_nir_write(&binary, &recipe);

   struct blob_reader reader;
   blob_reader_init(&reader, binary.data, binary.size);
   struct kk_shader_nir cached = {0};
   CHECK(kk_shader_nir_read(&reader, &cached) == VK_SUCCESS);
   CHECK(reader.current == reader.end);

   nir_shader *nir = kk_shader_nir_load(&cached, &options);
   CHECK(nir && nir->info.stage == MESA_SHADER_VERTEX);
   CHECK(nir->info.outputs_written == VARYING_BIT_POS);
   ralloc_free(nir);
   CHECK(!memcmp(recipe.data, cached.data, recipe.size));

   for (unsigned i = 0; i < binary.size; ++i) {
      struct kk_shader_nir truncated = {0};
      blob_reader_init(&reader, binary.data, i);
      CHECK(kk_shader_nir_read(&reader, &truncated) ==
            VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      CHECK(!truncated.data);
   }

   struct kk_shader_nir empty = {0};
   CHECK(!kk_shader_nir_load(&empty, &options));

   kk_shader_nir_finish(&cached);
   kk_shader_nir_finish(&same);
   kk_shader_nir_finish(&recipe);
   blob_finish(&binary);

   glsl_type_singleton_decref();
   puts("shader NIR serialization passed");
   return 0;
}
