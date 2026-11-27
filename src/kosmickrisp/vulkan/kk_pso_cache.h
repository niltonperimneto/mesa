/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_PSO_CACHE_H
#define KK_PSO_CACHE_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "compiler/shader_enums.h"

#include "util/mesa-blake3.h"
#include "util/rwlock.h"
#include "util/u_thread.h"

struct hash_table;
struct kk_cmd_buffer;
struct kk_device;
struct kk_shader;
struct vk_dynamic_graphics_state;

struct kk_pso_blend {
   uint8_t enable;
   uint8_t src_rgb;
   uint8_t dst_rgb;
   uint8_t op_rgb;
   uint8_t src_alpha;
   uint8_t dst_alpha;
   uint8_t op_alpha;
   uint8_t write_mask;
};

struct kk_pso_key {
   blake3_hash rast;
   blake3_hash fs;
   blake3_hash vi_prolog;
   uint32_t rt_formats[MAX_DRAW_BUFFERS];
   uint32_t sample_count;
   uint32_t topology_class;
   uint32_t amplification;
   uint32_t alpha_to_coverage;
   uint32_t alpha_to_one;
   struct kk_pso_blend blend[MAX_DRAW_BUFFERS];
};

static_assert(sizeof(struct kk_pso_key) == 212,
              "kk_pso_key must not contain implicit padding");

struct kk_pso_cache {
   mtx_t lock;
   struct u_rwlock index_lock;
   struct hash_table *table;
};

struct kk_pso_request {
   bool lookup_only;
   bool native_primitive_id;
   mtl_function_descriptor *const *vs_linked;
   uint32_t vs_linked_count;
};

struct kk_pso_result {
   mtl_render_pipeline_state *pso;
   VkResult status;
};

void kk_pso_key_init(struct kk_pso_key *key);

bool kk_pso_cache_init(struct kk_pso_cache *cache);
void kk_pso_cache_finish(struct kk_pso_cache *cache);

struct kk_pso_result
kk_pso_cache_get(struct kk_device *dev, const struct kk_pso_key *key,
                 mtl_function_descriptor *vs, mtl_function_descriptor *fs,
                 const struct kk_pso_request *request);

mtl_render_pipeline_state *
kk_pso_cache_acquire(struct kk_device *dev, const struct kk_pso_key *key,
                     mtl_function_descriptor *vs, mtl_function_descriptor *fs,
                     const struct kk_pso_request *request);

struct kk_link_state {
   struct kk_shader *shaders[MESA_SHADER_STAGES];
   const struct vk_dynamic_graphics_state *dyn;
   enum mesa_prim tess_prim;
   uint32_t view_mask;
   uint32_t color_att_count;
   VkFormat color_formats[KK_MAX_RTS];
   VkFormat depth_format;
   bool lookup_only;
   bool *vi_prolog_pending;
};

struct kk_pso_result
kk_link_pipeline(struct kk_device *dev, const struct kk_link_state *ls);

mtl_render_pipeline_state *
kk_cmd_link_pipeline(struct kk_cmd_buffer *cmd);

#endif /* KK_PSO_CACHE_H */
