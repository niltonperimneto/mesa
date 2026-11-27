/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_PSO_CACHE_H
#define KK_PSO_CACHE_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "util/mesa-blake3.h"
#include "util/rwlock.h"
#include "util/u_thread.h"

struct hash_table;
struct kk_device;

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

#endif /* KK_PSO_CACHE_H */
