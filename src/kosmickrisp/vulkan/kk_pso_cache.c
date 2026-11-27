/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

#include "kk_pso_cache.h"

#include "kk_debug.h"
#include "kk_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_compiler.h"
#include "kosmickrisp/bridge/mtl_format.h"

#include "util/hash_table.h"
#include "util/log.h"
#include "util/u_atomic.h"

#define KK_PSO_MAX_ATTEMPTS 2u

enum kk_pso_entry_state {
   KK_PSO_COMPILING = 0,
   KK_PSO_READY,
   KK_PSO_FAILED,
};

struct kk_pso_entry {
   struct kk_pso_key key;
   mtl_render_pipeline_state *pso;
   cnd_t ready;
   VkResult result;
   enum kk_pso_entry_state state;
   uint8_t failures;
};

static uint32_t
kk_pso_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct kk_pso_key));
}

static bool
kk_pso_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct kk_pso_key)) == 0;
}

void
kk_pso_key_init(struct kk_pso_key *key)
{
   memset(key, 0, sizeof(*key));
   for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
      key->rt_formats[i] = MTL_PIXEL_FORMAT_INVALID;
      key->blend[i] = (struct kk_pso_blend){
         .src_rgb = MTL_BLEND_FACTOR_ONE,
         .dst_rgb = MTL_BLEND_FACTOR_ZERO,
         .op_rgb = MTL_BLEND_OPERATION_ADD,
         .src_alpha = MTL_BLEND_FACTOR_ONE,
         .dst_alpha = MTL_BLEND_FACTOR_ZERO,
         .op_alpha = MTL_BLEND_OPERATION_ADD,
         .write_mask = MTL_COLOR_WRITE_MASK_RED | MTL_COLOR_WRITE_MASK_GREEN |
                       MTL_COLOR_WRITE_MASK_BLUE | MTL_COLOR_WRITE_MASK_ALPHA,
      };
   }
}

static mtl_render_pipeline_descriptor *
kk_pso_descriptor(mtl_function_descriptor *vs, mtl_function_descriptor *fs,
                  const struct kk_pso_key *key,
                  const struct kk_pso_request *request)
{
   mtl_render_pipeline_descriptor *desc = mtl_new_render_pipeline_descriptor();
   mtl_render_pipeline_descriptor_set_vertex_shader(desc, vs);
   if (fs)
      mtl_render_pipeline_descriptor_set_fragment_shader(desc, fs);

   if (request && request->vs_linked_count > 0) {
      mtl_render_pipeline_descriptor_set_vertex_linked_functions(
         desc, (mtl_function_descriptor **)request->vs_linked,
         request->vs_linked_count);
   }

   mtl_render_pipeline_descriptor_set_input_primitive_topology(
      desc, key->topology_class);

   for (uint8_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
      if (key->rt_formats[i] == MTL_PIXEL_FORMAT_INVALID)
         continue;

      if (key->rt_formats[i] == MTL_PIXEL_FORMAT_UNSPECIALIZED) {
         mtl_render_pipeline_descriptor_set_color_attachment_unspecialized(
            desc, i);
         continue;
      }

      const struct kk_pso_blend *blend = &key->blend[i];
      mtl_render_pipeline_descriptor_set_color_attachment_format(
         desc, i, key->rt_formats[i]);
      mtl_render_pipeline_descriptor_set_color_attachment_blend(
         desc, i, blend->enable, blend->src_rgb, blend->dst_rgb, blend->op_rgb,
         blend->src_alpha, blend->dst_alpha, blend->op_alpha,
         blend->write_mask);
   }

   if (key->amplification) {
      mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
         desc, key->amplification);
   }

   if (key->sample_count) {
      mtl_render_pipeline_descriptor_set_raster_sample_count(desc,
                                                             key->sample_count);
   }

   mtl_render_pipeline_descriptor_set_multisample_alpha(
      desc, key->alpha_to_coverage, key->alpha_to_one);

   return desc;
}

static bool
kk_pso_key_specializable(const struct kk_pso_key *key)
{
   for (unsigned i = 0; i < MAX_DRAW_BUFFERS; ++i) {
      if (key->rt_formats[i] != MTL_PIXEL_FORMAT_INVALID &&
          key->rt_formats[i] != MTL_PIXEL_FORMAT_UNSPECIALIZED)
         return true;
   }
   return false;
}

static void
kk_pso_base_key(const struct kk_pso_key *key, struct kk_pso_key *base)
{
   *base = *key;
   for (unsigned i = 0; i < MAX_DRAW_BUFFERS; ++i) {
      base->rt_formats[i] = MTL_PIXEL_FORMAT_UNSPECIALIZED;
      memset(&base->blend[i], 0, sizeof(base->blend[i]));
   }
}

static mtl_render_pipeline_state *
kk_new_render_pipeline(struct kk_device *dev, mtl_function_descriptor *vs,
                       mtl_function_descriptor *fs,
                       const struct kk_pso_key *key,
                       const struct kk_pso_request *request)
{
   mtl_render_pipeline_descriptor *desc =
      kk_pso_descriptor(vs, fs, key, request);
   mtl_render_pipeline_state *pso =
      mtl_new_render_pipeline(dev->mtl_compiler_handle, desc);
   mtl_release(desc);
   return pso;
}

static mtl_render_pipeline_state *
kk_specialize_render_pipeline(struct kk_device *dev,
                              mtl_function_descriptor *vs,
                              mtl_function_descriptor *fs,
                              const struct kk_pso_key *key,
                              const struct kk_pso_request *request,
                              mtl_render_pipeline_state *base)
{
   mtl_render_pipeline_descriptor *desc =
      kk_pso_descriptor(vs, fs, key, request);
   mtl_render_pipeline_state *pso =
      mtl_specialize_render_pipeline(dev->mtl_compiler_handle, desc, base);
   mtl_release(desc);
   return pso;
}

bool
kk_pso_cache_init(struct kk_pso_cache *cache)
{
   if (mtx_init(&cache->lock, mtx_plain) != thrd_success)
      return false;
   if (u_rwlock_init(&cache->index_lock)) {
      mtx_destroy(&cache->lock);
      return false;
   }
   cache->table =
      _mesa_hash_table_create(NULL, kk_pso_key_hash, kk_pso_key_equal);
   if (!cache->table) {
      u_rwlock_destroy(&cache->index_lock);
      mtx_destroy(&cache->lock);
      return false;
   }
   return true;
}

void
kk_pso_cache_finish(struct kk_pso_cache *cache)
{
   if (cache->table) {
      hash_table_foreach(cache->table, he) {
         struct kk_pso_entry *entry = he->data;
         if (entry->pso)
            mtl_release(entry->pso);
         cnd_destroy(&entry->ready);
      }
      _mesa_hash_table_destroy(cache->table, NULL);
      cache->table = NULL;
   }
   u_rwlock_destroy(&cache->index_lock);
   mtx_destroy(&cache->lock);
}

static bool
kk_entry_retryable(enum kk_pso_entry_state state, unsigned failures)
{
   return state == KK_PSO_FAILED && failures < KK_PSO_MAX_ATTEMPTS;
}

static VkResult
kk_entry_status(enum kk_pso_entry_state state, unsigned failures,
                VkResult result, bool lookup_only)
{
   if (state == KK_PSO_READY)
      return VK_SUCCESS;
   if (state == KK_PSO_FAILED &&
       (!lookup_only || !kk_entry_retryable(state, failures)))
      return result;
   return VK_NOT_READY;
}

static struct kk_pso_entry *
kk_pso_entry_insert_locked(struct kk_pso_cache *cache, uint32_t hash,
                           const struct kk_pso_key *key,
                           mtl_render_pipeline_state *pso)
{
   struct kk_pso_entry *entry = ralloc(cache->table, struct kk_pso_entry);
   if (!entry)
      return NULL;
   if (cnd_init(&entry->ready) != thrd_success) {
      ralloc_free(entry);
      return NULL;
   }
   entry->key = *key;
   entry->pso = pso;
   entry->result = VK_SUCCESS;
   entry->state = pso ? KK_PSO_READY : KK_PSO_COMPILING;
   entry->failures = 0;

   if (!_mesa_hash_table_insert_pre_hashed(cache->table, hash, &entry->key,
                                           entry)) {
      cnd_destroy(&entry->ready);
      ralloc_free(entry);
      return NULL;
   }
   return entry;
}

static struct kk_pso_result
kk_pso_entry_get(struct kk_device *dev, struct kk_pso_entry *entry, bool wait,
                 bool *compile)
{
   struct kk_pso_cache *cache = &dev->pso_cache;
   mtl_render_pipeline_state *pso = p_atomic_read(&entry->pso);
   VkResult status = VK_SUCCESS;

   if (!pso) {
      mtx_lock(&cache->lock);
      bool waited = entry->state == KK_PSO_COMPILING;
      if (waited && !wait) {
         mtx_unlock(&cache->lock);
         return (struct kk_pso_result){ .status = VK_NOT_READY };
      }
      while (entry->state == KK_PSO_COMPILING)
         cnd_wait(&entry->ready, &cache->lock);

      if (compile && !waited &&
          kk_entry_retryable(entry->state, entry->failures)) {
         entry->state = KK_PSO_COMPILING;
         mtx_unlock(&cache->lock);
         *compile = true;
         return (struct kk_pso_result){ .status = VK_SUCCESS };
      }

      pso = entry->pso;
      status = kk_entry_status(entry->state, entry->failures, entry->result,
                               !wait);
      mtx_unlock(&cache->lock);
   }

   if (pso && KK_DEBUG(PSO))
      mesa_logi("PSO cache hit");

   return (struct kk_pso_result){ pso, status };
}

static mtl_render_pipeline_state *
kk_pso_build(struct kk_device *dev, const struct kk_pso_key *key,
             mtl_function_descriptor *vs, mtl_function_descriptor *fs,
             const struct kk_pso_request *request, bool lookup_only,
             bool specialize)
{
   if (!specialize || !kk_pso_key_specializable(key)) {
      return lookup_only ? NULL
                         : kk_new_render_pipeline(dev, vs, fs, key, request);
   }

   struct kk_pso_key base_key;
   kk_pso_base_key(key, &base_key);
   struct kk_pso_request base_req = {
      .lookup_only = lookup_only,
      .vs_linked = request ? request->vs_linked : NULL,
      .vs_linked_count = request ? request->vs_linked_count : 0,
   };
   struct kk_pso_result base =
      kk_pso_cache_get(dev, &base_key, vs, fs, &base_req);
   if (base.pso) {
      mtl_render_pipeline_state *pso =
         kk_specialize_render_pipeline(dev, vs, fs, key, request, base.pso);
      if (pso)
         return pso;
   }
   if (lookup_only)
      return NULL;
   return kk_new_render_pipeline(dev, vs, fs, key, request);
}

static struct kk_pso_result
kk_pso_entry_compile(struct kk_device *dev, struct kk_pso_entry *entry,
                     const struct kk_pso_key *key,
                     mtl_function_descriptor *vs, mtl_function_descriptor *fs,
                     const struct kk_pso_request *request, bool specialize)
{
   struct kk_pso_cache *cache = &dev->pso_cache;
   mtl_render_pipeline_state *pso =
      kk_pso_build(dev, key, vs, fs, request, false, specialize);
   VkResult status = pso ? VK_SUCCESS : VK_ERROR_UNKNOWN;

   mtx_lock(&cache->lock);
   if (pso) {
      p_atomic_set(&entry->pso, pso);
      entry->state = KK_PSO_READY;
   } else {
      entry->failures++;
      entry->result = status;
      entry->state = KK_PSO_FAILED;
   }
   cnd_broadcast(&entry->ready);
   mtx_unlock(&cache->lock);

   return (struct kk_pso_result){ pso, status };
}

static struct kk_pso_result
kk_pso_found(struct kk_device *dev, struct kk_pso_entry *entry,
             const struct kk_pso_key *key, mtl_function_descriptor *vs,
             mtl_function_descriptor *fs, const struct kk_pso_request *request,
             bool lookup_only, bool specialize)
{
   bool compile = false;
   struct kk_pso_result result =
      kk_pso_entry_get(dev, entry, !lookup_only, lookup_only ? NULL : &compile);
   if (compile)
      return kk_pso_entry_compile(dev, entry, key, vs, fs, request, specialize);
   return result;
}

struct kk_pso_result
kk_pso_cache_get(struct kk_device *dev, const struct kk_pso_key *key,
                 mtl_function_descriptor *vs, mtl_function_descriptor *fs,
                 const struct kk_pso_request *request)
{
   struct kk_pso_cache *cache = &dev->pso_cache;
   uint32_t hash = kk_pso_key_hash(key);
   bool lookup_only = request && request->lookup_only;
   bool specialize = !(request && request->native_primitive_id);

   u_rwlock_rdlock(&cache->index_lock);
   struct hash_entry *he =
      _mesa_hash_table_search_pre_hashed(cache->table, hash, key);
   struct kk_pso_entry *found = he ? he->data : NULL;
   u_rwlock_rdunlock(&cache->index_lock);
   if (found)
      return kk_pso_found(dev, found, key, vs, fs, request, lookup_only,
                          specialize);

   if (lookup_only) {
      mtl_render_pipeline_state *pso =
         kk_pso_build(dev, key, vs, fs, request, true, specialize);
      if (!pso)
         return (struct kk_pso_result){ .status = VK_NOT_READY };

      u_rwlock_wrlock(&cache->index_lock);
      he = _mesa_hash_table_search_pre_hashed(cache->table, hash, key);
      found = he ? he->data : NULL;
      struct kk_pso_entry *entry =
         found ? NULL : kk_pso_entry_insert_locked(cache, hash, key, pso);
      u_rwlock_wrunlock(&cache->index_lock);
      if (found) {
         mtl_release(pso);
         return kk_pso_found(dev, found, key, vs, fs, request, true,
                             specialize);
      }
      if (!entry) {
         mtl_release(pso);
         return (struct kk_pso_result){ .status = VK_ERROR_OUT_OF_HOST_MEMORY };
      }
      return (struct kk_pso_result){ pso, VK_SUCCESS };
   }

   u_rwlock_wrlock(&cache->index_lock);
   he = _mesa_hash_table_search_pre_hashed(cache->table, hash, key);
   found = he ? he->data : NULL;
   struct kk_pso_entry *entry =
      found ? NULL : kk_pso_entry_insert_locked(cache, hash, key, NULL);
   u_rwlock_wrunlock(&cache->index_lock);
   if (found)
      return kk_pso_found(dev, found, key, vs, fs, request, false, specialize);
   if (!entry)
      return (struct kk_pso_result){ .status = VK_ERROR_OUT_OF_HOST_MEMORY };

   if (KK_DEBUG(PSO))
      mesa_logi("PSO compile");
   return kk_pso_entry_compile(dev, entry, key, vs, fs, request, specialize);
}

mtl_render_pipeline_state *
kk_pso_cache_acquire(struct kk_device *dev, const struct kk_pso_key *key,
                     mtl_function_descriptor *vs, mtl_function_descriptor *fs,
                     const struct kk_pso_request *request)
{
   struct kk_pso_result result = kk_pso_cache_get(dev, key, vs, fs, request);
   return result.pso ? mtl_retain(result.pso) : NULL;
}
