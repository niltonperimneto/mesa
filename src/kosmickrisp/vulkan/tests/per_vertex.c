/* SPDX-License-Identifier: MIT */

#include "../kk_debug.h"
#include "../kk_nir_lower_per_vertex.h"
#include "nir_builder.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition)                                                       \
   do {                                                                        \
      if (!(condition)) {                                                      \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static const nir_shader_compiler_options options = {0};

static nir_builder
vertex_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &options,
                                                  "per-vertex producer");
   nir_store_output(&b, nir_imm_vec4(&b, 1, 2, 3, 4), nir_imm_int(&b, 0),
                    .base = 0, .src_type = nir_type_float32, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_VAR0,
                    .io_semantics.num_slots = 1);
   b.shader->info.io_lowered = true;
   return b;
}

static void
test_per_vertex(bool heap)
{
   nir_builder vs = vertex_shader();
   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &options, "per-vertex consumer");
   nir_def *value = nir_load_per_vertex_input(
      &fs, 4, 32, nir_imm_int(&fs, 2), nir_imm_int(&fs, 0), .base = 0,
      .dest_type = nir_type_float32, .io_semantics.location = VARYING_SLOT_VAR0,
      .io_semantics.num_slots = 1);
   nir_store_output(&fs, value, nir_imm_int(&fs, 0), .base = 0,
                    .src_type = nir_type_float32, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   fs.shader->info.io_lowered = true;
   struct kk_per_vertex_map map;
   kk_mesa_debug_flags = heap ? KK_DEBUG_FORCE_PER_VERTEX_BUFFER : 0;
   CHECK(
      kk_nir_lower_fs_per_vertex_inputs(fs.shader, vs.shader, false, 1, &map));
   CHECK(map.active && map.buffer == heap);
   CHECK(map.locations == BITFIELD64_BIT(VARYING_SLOT_VAR0));
   if (heap) {
      CHECK(map.buffer_slot != 0);
   } else {
      CHECK(map.slot[VARYING_SLOT_VAR0][0] != map.slot[VARYING_SLOT_VAR0][1]);
      CHECK(map.slot[VARYING_SLOT_VAR0][1] != map.slot[VARYING_SLOT_VAR0][2]);
   }
   CHECK(kk_nir_lower_vs_per_vertex_outputs(vs.shader, &map));
   nir_validate_shader(fs.shader, "lowered per-vertex consumer");
   nir_validate_shader(vs.shader, "lowered per-vertex producer");
   nir_foreach_block(block, fs.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            CHECK(op != nir_intrinsic_load_per_vertex_input);
            CHECK(op != nir_intrinsic_load_input_vertex);
         }
      }
   }
   kk_mesa_debug_flags = 0;
   ralloc_free(fs.shader);
   ralloc_free(vs.shader);
}

static void
test_barycentric(bool centroid)
{
   nir_builder vs = vertex_shader();
   nir_builder fs = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &options, "barycentric consumer");
   nir_def *bary = centroid ? nir_load_barycentric_coord_centroid(
                                 &fs, 32, .interp_mode = INTERP_MODE_SMOOTH)
                            : nir_load_barycentric_coord_pixel(
                                 &fs, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_store_output(&fs, bary, nir_imm_int(&fs, 0), .base = 0,
                    .src_type = nir_type_float32, .write_mask = 0x7,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);
   fs.shader->info.io_lowered = true;
   CHECK(kk_nir_barycentric_usage(fs.shader) ==
         (centroid ? KK_BARYCENTRIC_EXACT : KK_BARYCENTRIC_PIXEL));
   struct kk_per_vertex_map map;
   CHECK(kk_nir_lower_fs_per_vertex_inputs(fs.shader, vs.shader, centroid, 4,
                                           &map) == centroid);
   CHECK(map.active == centroid);
   if (centroid) {
      CHECK(kk_nir_lower_vs_per_vertex_outputs(vs.shader, &map));
      nir_validate_shader(fs.shader, "lowered barycentric consumer");
      nir_validate_shader(vs.shader, "lowered barycentric producer");
   }
   ralloc_free(fs.shader);
   ralloc_free(vs.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_per_vertex(false);
   test_per_vertex(true);
   test_barycentric(false);
   test_barycentric(true);
   glsl_type_singleton_decref();
   return 0;
}
