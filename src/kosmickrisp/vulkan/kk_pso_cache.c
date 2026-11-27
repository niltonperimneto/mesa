/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

#include "kk_pso_cache.h"

#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_device.h"
#include "kk_format.h"
#include "kk_shader.h"
#include "kk_vi_prolog.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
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

static nir_alu_type
kk_format_base_type(enum pipe_format format)
{
   if (util_format_is_pure_sint(format))
      return nir_type_int;
   if (util_format_is_pure_uint(format))
      return nir_type_uint;
   return nir_type_float;
}

static enum mtl_primitive_topology_class
kk_link_topology_class(const struct kk_link_state *ls)
{
   struct kk_shader *gs = ls->shaders[MESA_SHADER_GEOMETRY];
   struct kk_shader *tes = ls->shaders[MESA_SHADER_TESS_EVAL];
   VkPrimitiveTopology topology = ls->dyn->ia.primitive_topology;

   enum mesa_prim prim = MESA_PRIM_COUNT;
   if (gs)
      prim = u_reduced_prim(gs->info.gs.mode);
   else if (tes)
      prim = ls->tess_prim;

   if (prim == MESA_PRIM_POINTS)
      topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   else if (prim == MESA_PRIM_LINES)
      topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
   else if (prim != MESA_PRIM_COUNT)
      topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

   return vk_primitive_topology_to_mtl_primitive_topology_class(topology);
}

static bool
kk_fs_link_key_needed(const struct kk_shader *fs,
                      const struct kk_fs_link_key *key)
{
   if (key->shader_blend || key->remove_depth || key->missing_inputs ||
       key->num_cull_distances || key->primitive_id_slot || key->sample_mask)
      return true;

   u_foreach_bit(rt, fs->info.fs.color_outputs) {
      VkFormat format = key->rt_formats[rt];
      if (format != VK_FORMAT_UNDEFINED &&
          kk_format_base_type(vk_format_to_pipe_format(format)) !=
             fs->info.fs.output_base_type[rt])
         return true;
   }

   return false;
}

static void
kk_copy_blend(struct vk_color_blend_attachment_state *dst,
              const struct vk_color_blend_attachment_state *src)
{
   memset(dst, 0, sizeof(*dst));
   dst->blend_enable = src->blend_enable;
   dst->src_color_blend_factor = src->src_color_blend_factor;
   dst->dst_color_blend_factor = src->dst_color_blend_factor;
   dst->src_alpha_blend_factor = src->src_alpha_blend_factor;
   dst->dst_alpha_blend_factor = src->dst_alpha_blend_factor;
   dst->write_mask = src->write_mask;
   dst->color_blend_op = src->color_blend_op;
   dst->alpha_blend_op = src->alpha_blend_op;
   dst->src_premultiplied = src->src_premultiplied;
   dst->dst_premultiplied = src->dst_premultiplied;
   dst->blend_overlap = src->blend_overlap;
   dst->clamp_results = src->clamp_results;
}

static void
kk_fs_key_blend(const struct kk_shader *fs, uint32_t rt,
                const struct vk_color_blend_attachment_state *src,
                bool write_enabled,
                struct vk_color_blend_attachment_state *dst)
{
   memset(dst, 0, sizeof(*dst));
   if (!(fs->info.fs.color_outputs & BITFIELD_BIT(rt)))
      return;
   uint8_t write_mask = write_enabled ? src->write_mask : 0;
   if (write_mask && src->blend_enable)
      kk_copy_blend(dst, src);
   dst->write_mask = write_mask;
}

static void
kk_build_fs_link_key(const struct kk_link_state *ls, const struct kk_shader *vs,
                     const struct kk_shader *fs, bool force_shader_blend,
                     struct kk_fs_link_key *key)
{
   const struct vk_dynamic_graphics_state *dyn = ls->dyn;

   memset(key, 0, sizeof(*key));

   bool shader_blend = force_shader_blend || fs->info.fs.dual_source_blend ||
                       (dyn->cb.logic_op_enable && fs->info.fs.color_outputs);
   for (uint32_t i = 0u; i < ls->color_att_count; ++i) {
      uint8_t rt = dyn->cal.color_map[i];
      if (rt == MESA_VK_ATTACHMENT_UNUSED || rt >= MAX_DRAW_BUFFERS)
         continue;

      VkFormat vk_format = ls->color_formats[i];
      if (vk_format == VK_FORMAT_UNDEFINED)
         continue;

      enum pipe_format format = vk_format_to_pipe_format(vk_format);
      key->rt_formats[rt] = vk_format;
      kk_fs_key_blend(fs, rt, &dyn->cb.attachments[i],
                      dyn->cb.color_write_enables & BITFIELD_BIT(i),
                      &key->blend[rt]);

      if (!(fs->info.fs.color_outputs & BITFIELD_BIT(rt)))
         continue;

      if (!kk_get_va_format(format)->is_native)
         shader_blend = true;

      if (key->blend[rt].blend_enable &&
          key->blend[rt].color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
         shader_blend = true;
         key->advanced_blend_mask |= BITFIELD_BIT(rt);
      }
   }

   if (shader_blend) {
      key->shader_blend = true;
      key->logic_op_enable = dyn->cb.logic_op_enable;
      key->logic_op = dyn->cb.logic_op_enable ? dyn->cb.logic_op : 0;
   } else {
      for (uint32_t rt = 0u; rt < MAX_DRAW_BUFFERS; ++rt)
         memset(&key->blend[rt], 0, sizeof(key->blend[rt]));
   }

   key->remove_depth = fs->info.fs.writes_depth &&
                       ls->depth_format == VK_FORMAT_UNDEFINED;
   key->missing_inputs =
      fs->info.fs.inputs_read & ~vs->info.rast_outputs_written;
   key->num_cull_distances = vs->info.rast_num_cull_distances;
   if (fs->info.fs.reads_primitive_id)
      key->primitive_id_slot = vs->info.rast_primitive_id_slot;

   if (shader_blend) {
      key->alpha_to_coverage = dyn->ms.alpha_to_coverage_enable;
      key->alpha_to_one = dyn->ms.alpha_to_one_enable;
   }

   if (!fs->info.fs.ms_static) {
      uint32_t all_samples = BITFIELD_MASK(dyn->ms.rasterization_samples);
      key->sample_mask = dyn->ms.rasterization_samples &&
                         (dyn->ms.sample_mask & all_samples) != all_samples;
   }
}

static VkFormat
kk_fs_key_format_class(VkFormat format)
{
   if (format == VK_FORMAT_UNDEFINED)
      return format;
   enum pipe_format pipe = vk_format_to_pipe_format(format);
   if (util_format_is_pure_sint(pipe))
      return VK_FORMAT_R32G32B32A32_SINT;
   if (util_format_is_pure_uint(pipe))
      return VK_FORMAT_R32G32B32A32_UINT;
   if (util_format_is_float(pipe) || util_format_is_unorm(pipe))
      return VK_FORMAT_R32G32B32A32_SFLOAT;
   return format;
}

static void
kk_normalize_fs_link_key(const struct kk_shader *fs, struct kk_fs_link_key *key)
{
   if (key->shader_blend)
      return;
   for (unsigned rt = 0; rt < MAX_DRAW_BUFFERS; ++rt) {
      key->rt_formats[rt] = fs->info.fs.color_outputs & BITFIELD_BIT(rt)
                               ? kk_fs_key_format_class(key->rt_formats[rt])
                               : VK_FORMAT_UNDEFINED;
   }
}

static void
kk_build_pso_blend(const struct kk_link_state *ls,
                   const struct kk_fs_variant *variant, struct kk_pso_key *key)
{
   const struct vk_dynamic_graphics_state *dyn = ls->dyn;

   for (uint32_t i = 0u; i < ls->color_att_count; ++i) {
      uint8_t rt = dyn->cal.color_map[i];
      if (rt == MESA_VK_ATTACHMENT_UNUSED || rt >= MAX_DRAW_BUFFERS)
         continue;

      VkFormat vk_format = ls->color_formats[i];
      if (vk_format == VK_FORMAT_UNDEFINED)
         continue;

      key->rt_formats[rt] = vk_format_to_mtl_pixel_format(vk_format);
      if (variant->shader_blend)
         continue;

      const struct vk_color_blend_attachment_state *att =
         &dyn->cb.attachments[i];
      uint8_t write_mask = att->write_mask;
      if (!(dyn->cb.color_write_enables & BITFIELD_BIT(i)))
         write_mask = 0;

      struct kk_pso_blend *blend = &key->blend[rt];
      blend->write_mask =
         vk_color_write_mask_to_mtl_color_write_mask(write_mask);

      enum pipe_format format = vk_format_to_pipe_format(vk_format);
      if (!write_mask || !att->blend_enable ||
          util_format_is_pure_integer(format))
         continue;

      blend->enable = true;
      blend->src_rgb =
         vk_blend_factor_to_mtl_blend_factor(att->src_color_blend_factor);
      blend->dst_rgb =
         vk_blend_factor_to_mtl_blend_factor(att->dst_color_blend_factor);
      blend->op_rgb = vk_blend_op_to_mtl_blend_operation(att->color_blend_op);
      blend->src_alpha =
         vk_blend_factor_to_mtl_blend_factor(att->src_alpha_blend_factor);
      blend->dst_alpha =
         vk_blend_factor_to_mtl_blend_factor(att->dst_alpha_blend_factor);
      blend->op_alpha = vk_blend_op_to_mtl_blend_operation(att->alpha_blend_op);
   }
}

static struct kk_shader *
kk_link_rast_shader(const struct kk_link_state *ls)
{
   struct kk_shader *vs = ls->shaders[MESA_SHADER_VERTEX];
   if (!vs)
      return NULL;

   struct kk_shader *gs = ls->shaders[MESA_SHADER_GEOMETRY];
   if (gs && gs->info.shader_object)
      return gs;
   if (!vs->info.shader_object)
      return vs;

   struct kk_shader *tes = ls->shaders[MESA_SHADER_TESS_EVAL];
   if (gs)
      return gs;
   if (tes)
      return tes->info.so_hw ? tes : NULL;
   return vs->info.so_hw ? vs : NULL;
}

static struct kk_shader *
kk_link_fs(struct kk_device *dev, const struct kk_link_state *ls)
{
   struct kk_shader *fs = ls->shaders[MESA_SHADER_FRAGMENT];
   if (fs == NULL || !fs->info.partial)
      fs = kk_device_get_empty_fs(dev);
   return fs;
}

static struct kk_pso_result
kk_link(struct kk_device *dev, const struct kk_link_state *ls,
        struct kk_shader *vs, struct kk_shader *fs, bool force_shader_blend)
{
   struct kk_fs_link_key fs_key;
   kk_build_fs_link_key(ls, vs, fs, force_shader_blend, &fs_key);

   const struct kk_fs_variant *variant = &fs->fast;
   struct kk_pso_request request = {
      .lookup_only = ls->lookup_only,
   };
   if (kk_fs_link_key_needed(fs, &fs_key)) {
      kk_normalize_fs_link_key(fs, &fs_key);
      VkResult status =
         kk_shader_get_fs_variant(dev, fs, &fs_key, &variant, &request);
      if (status != VK_SUCCESS)
         return (struct kk_pso_result){ .status = status };
   }

   enum mtl_primitive_topology_class topology_class = kk_link_topology_class(ls);
   bool points = topology_class == MTL_PRIMITIVE_TOPOLOGY_CLASS_POINT;
   if (ls->lookup_only && !kk_shader_rast_ready(vs, points))
      return (struct kk_pso_result){ .status = VK_NOT_READY };

   const struct kk_fs_variant *rast = kk_shader_get_rast(dev, vs, points);
   if (!rast)
      return (struct kk_pso_result){ .status = VK_ERROR_UNKNOWN };

   struct kk_pso_key pso_key;
   kk_pso_key_init(&pso_key);
   memcpy(pso_key.rast, rast->hash, sizeof(pso_key.rast));
   memcpy(pso_key.fs, variant->hash, sizeof(pso_key.fs));
   pso_key.topology_class = topology_class;
   kk_build_pso_blend(ls, variant, &pso_key);
   pso_key.amplification = util_bitcount(ls->view_mask);
   pso_key.sample_count = ls->dyn->ms.rasterization_samples;
   pso_key.alpha_to_coverage =
      !variant->shader_blend && ls->dyn->ms.alpha_to_coverage_enable;
   pso_key.alpha_to_one =
      !variant->shader_blend && ls->dyn->ms.alpha_to_one_enable;

   if (ls->vi_prolog_pending)
      *ls->vi_prolog_pending = false;

   if (vs->vi_prologs) {
      struct kk_vi_prolog_key vi_key;
      kk_vi_prolog_key_init(&vi_key, &vs->info, ls->dyn->vi);
      return kk_vi_prolog_link_pipeline(
         dev, vs, &vi_key, &pso_key, rast->fn, variant->fn, ls->lookup_only,
         variant->native_primitive_id, ls->vi_prolog_pending);
   }

   request.native_primitive_id = variant->native_primitive_id;
   return kk_pso_cache_get(dev, &pso_key, rast->fn, variant->fn, &request);
}

struct kk_pso_result
kk_link_pipeline(struct kk_device *dev, const struct kk_link_state *ls)
{
   struct kk_shader *vs = kk_link_rast_shader(ls);
   if (vs == NULL)
      return (struct kk_pso_result){ .status = VK_ERROR_UNKNOWN };

   struct kk_shader *fs = kk_link_fs(dev, ls);
   if (fs == NULL)
      return (struct kk_pso_result){ .status = VK_ERROR_UNKNOWN };

   struct kk_pso_result result = kk_link(dev, ls, vs, fs, false);
   if (!result.pso && result.status != VK_ERROR_OUT_OF_HOST_MEMORY)
      result = kk_link(dev, ls, vs, fs, true);
   return result;
}

mtl_render_pipeline_state *
kk_cmd_link_pipeline(struct kk_cmd_buffer *cmd)
{
   const struct kk_rendering_state *render = &cmd->state.gfx.render;
   struct kk_link_state ls = {
      .dyn = &cmd->vk.dynamic_graphics_state,
      .tess_prim = cmd->state.gfx.tess.prim,
      .view_mask = render->view_mask,
      .color_att_count = render->color_att_count,
      .depth_format = render->depth_att.vk_format,
      .vi_prolog_pending = &cmd->state.gfx.vi_prolog_pending,
   };
   memcpy(ls.shaders, cmd->state.shaders, sizeof(ls.shaders));
   for (uint32_t i = 0; i < render->color_att_count; ++i)
      ls.color_formats[i] = render->color_att[i].vk_format;

   return kk_link_pipeline(kk_cmd_buffer_device(cmd), &ls).pso;
}
