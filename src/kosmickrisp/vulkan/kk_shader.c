/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"

#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_descriptor_set_layout.h"
#include "kk_device.h"
#include "kk_format.h"
#include "kk_nir_lower_vbo.h"
#include "kk_physical_device.h"
#include "kk_pso_cache.h"
#include "kk_sampler.h"
#include "kk_shader_nir.h"
#include "kk_vi_prolog.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/ns_process_info.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "nir_builder.h"
#include "nir_lower_blend.h"
#include "nir_serialize.h"

#include "util/blob.h"
#include "util/disk_cache.h"
#include "util/hash_table.h"
#include "util/u_atomic.h"

#include "poly/nir/poly_nir.h"

#include "vk_blend.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"

static const nir_shader_compiler_options *
kk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   UNUSED const struct vk_pipeline_robustness_state *rs)
{
   return &kk_nir_options;
}

static const struct vk_pipeline_robustness_state rs_all_supported = {
   .uniform_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
   .storage_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
   .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
};

static struct spirv_to_nir_options
kk_get_spirv_options(struct vk_physical_device *vk_pdev,
                     UNUSED mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs)
{
   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;
   return (struct spirv_to_nir_options){
      .environment = NIR_SPIRV_VULKAN,
      .ssbo_addr_format = kk_buffer_addr_format(rs->storage_buffers),
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .ubo_addr_format = kk_buffer_addr_format(rs->uniform_buffers),
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = KK_MIN_SSBO_ALIGNMENT,
      .min_ubo_alignment = KK_MIN_UBO_ALIGNMENT,
   };
}

static void
kk_preprocess_nir(UNUSED struct vk_physical_device *vk_pdev, nir_shader *nir,
                  UNUSED const struct vk_pipeline_robustness_state *rs)
{
   /* Gather info before preprocess_nir but after some general lowering, so
    * inputs_read and system_values_read are accurately set.
    */
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   msl_preprocess_nir(nir);

   /* Cannot be part of msl_preprocess_nir since clc does not expose
    * has_base_workgroup_id */
   nir_lower_compute_system_values_options csv_options = {
      .has_base_global_invocation_id = 0,
      .has_base_workgroup_id = true,
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);
}

static bool
has_static_depth_stencil_state(const struct vk_graphics_pipeline_state *state)
{
   if (!state->ds)
      return false;

   return !(
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_OP) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK));
}

static const struct vk_multiview_state kk_unknown_mv;
static const struct vk_render_pass_state kk_unknown_rp;
static const struct vk_graphics_pipeline_state kk_unknown_state = {
   .dynamic = {[0 ... BITSET_WORDS(MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX) -
               1] = ~0u},
   .mv = &kk_unknown_mv,
   .rp = &kk_unknown_rp,
};

static const struct vk_multisample_state *
kk_static_ms(const struct vk_graphics_pipeline_state *state)
{
   if (!state || !state->ms ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_SAMPLE_MASK) ||
       BITSET_TEST(state->dynamic,
                   MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) ||
       BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_MS_ALPHA_TO_ONE_ENABLE))
      return NULL;

   return state->ms;
}

static bool
kk_state_needs_link(const struct vk_graphics_pipeline_state *state)
{
   return !state->ia || !state->rp ||
          !vk_render_pass_state_has_attachment_info(state->rp) ||
          !state->cb ||
          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_LOGIC_OP_ENABLE) ||
          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_LOGIC_OP) ||
          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_BLEND_ENABLES) ||
          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS) ||
          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_WRITE_MASKS) ||
          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES) ||
          BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_CB_BLEND_ADVANCED) ||
          state->ms != kk_static_ms(state);
}

static bool
kk_vi_is_static(const struct vk_graphics_pipeline_state *state)
{
   return !KK_DEBUG(DYNAMIC_VI) && state && state->vi &&
          !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_VI);
}

static bool
kk_topology_is_unknown(const struct vk_graphics_pipeline_state *state,
                       bool partition)
{
   return partition &&
          (!state->ia ||
           BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY));
}

static bool
kk_topology_is_point(const struct vk_graphics_pipeline_state *state,
                     bool partition)
{
   if (kk_topology_is_unknown(state, partition))
      return true;

   return state->ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
}

static bool
kk_is_possible_both_depth_clip_clamp(
   const struct vk_graphics_pipeline_state *state, bool enabled);

struct kk_vs_key {
   bool is_points;
   bool unknown_topology;
   bool dynamic_vi;
   bool emulate_viewport_z;
   uint32_t view_mask;
   struct vk_vertex_input_state vi;
};

static void
kk_populate_vs_key(struct kk_vs_key *key,
                   const struct vk_graphics_pipeline_state *state,
                   bool partition)
{
   memset(key, 0, sizeof(*key));
   key->is_points = kk_topology_is_point(state, partition);
   key->unknown_topology = kk_topology_is_unknown(state, partition);
   key->dynamic_vi = !kk_vi_is_static(state);
   if (!key->dynamic_vi)
      key->vi = *state->vi;
   key->view_mask = state->mv ? state->mv->view_mask : 0u;
   key->emulate_viewport_z = kk_is_possible_both_depth_clip_clamp(state, false);
}

struct kk_fs_key {
   VkFormat color_formats[MESA_VK_MAX_COLOR_ATTACHMENTS];
   struct vk_color_blend_state color_blend;
   struct vk_depth_stencil_state ds;
   uint32_t rasterization_samples;
   uint16_t static_sample_mask;
   bool sample_shading_enable;
   bool alpha_to_coverage;
   bool alpha_to_one;
   bool emulate_depth_clamp;
   bool has_depth;
   bool has_stencil;
   bool dynamic_input_attachment_map;
   uint8_t depth_input_att;
   uint8_t stencil_input_att;
};

static void
kk_populate_fs_key(struct kk_fs_key *key,
                   const struct vk_graphics_pipeline_state *state,
                   bool partition)
{
   memset(key, 0, sizeof(*key));

   /* Required since we [de]serialize blend, and render target swizzle for
    * non-native formats */
   if (!partition && state->rp)
      memcpy(key->color_formats, state->rp->color_attachment_formats,
             sizeof(key->color_formats));

   /* Blend state gets [de]serialized, so we need to hash it */
   if (state->cb && !partition)
      key->color_blend = *(state->cb);

   const struct vk_multisample_state *ms =
      partition ? NULL : kk_static_ms(state);
   if (ms) {
      key->rasterization_samples = ms->rasterization_samples;
      key->static_sample_mask = ms->sample_mask;
      key->alpha_to_coverage = ms->alpha_to_coverage_enable;
      key->alpha_to_one = ms->alpha_to_one_enable;
   }
   if (state->ms)
      key->sample_shading_enable = state->ms->sample_shading_enable;

   key->emulate_depth_clamp =
      partition || kk_is_possible_both_depth_clip_clamp(state, true);

   if (!partition) {
      if (has_static_depth_stencil_state(state))
         key->ds = *(state->ds);

      /* Depth writes are removed unless there's an actual attachment */
      if (state->rp) {
         key->has_depth =
            state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED;
         key->has_stencil =
            state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;
      }

      /* Values that modify if a forced depth is present or not */
      key->depth_input_att =
         state->ial ? state->ial->depth_att : MESA_VK_ATTACHMENT_NO_INDEX;
      key->stencil_input_att =
         state->ial ? state->ial->stencil_att : MESA_VK_ATTACHMENT_NO_INDEX;
      key->dynamic_input_attachment_map =
         BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);
   }
}

enum kk_feature_key {
   KK_FEAT_CUSTOM_BORDER = BITFIELD_BIT(0),
   KK_FEAT_NULL_DESCRIPTOR = BITFIELD_BIT(1),
   KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED = BITFIELD_BIT(2),
};

static enum kk_feature_key
kk_make_feature_key(const struct vk_features *feats,
                    const struct kk_physical_device *pdev)
{
   enum kk_feature_key key = 0;
   if (feats->customBorderColors)
      key |= KK_FEAT_CUSTOM_BORDER;
   if (feats->nullDescriptor)
      key |= KK_FEAT_NULL_DESCRIPTOR;
   /* Emulated in shader on M5 and below */
   if (feats->minLod && pdev->info.gpu_apple_family < 11)
      key |= KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED;
   return key;
}

static void
kk_hash_graphics_state(struct vk_physical_device *device,
                       const struct vk_graphics_pipeline_state *state,
                       const struct vk_features *enabled_features,
                       VkShaderStageFlags stages, blake3_hash blake3_out)
{
   struct kk_physical_device *pdev =
      container_of(device, struct kk_physical_device, vk);

   if (state == NULL && stages != VK_SHADER_STAGE_COMPUTE_BIT)
      state = &kk_unknown_state;

   bool partition =
      state && (!(stages & VK_SHADER_STAGE_VERTEX_BIT) ||
                !(stages & VK_SHADER_STAGE_FRAGMENT_BIT) ||
                KK_DEBUG(PARTITION) || kk_state_needs_link(state));

   struct mesa_blake3 blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, &partition, sizeof(partition));

   if (stages & VK_SHADER_STAGE_VERTEX_BIT) {
      struct kk_vs_key key;
      kk_populate_vs_key(&key, state, partition);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));
   } else if (stages & (VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                        VK_SHADER_STAGE_GEOMETRY_BIT)) {
      bool emulate_viewport_z =
         kk_is_possible_both_depth_clip_clamp(state, false);
      _mesa_blake3_update(&blake3_ctx, &emulate_viewport_z,
                          sizeof(emulate_viewport_z));
   }

   if (stages & VK_SHADER_STAGE_FRAGMENT_BIT) {
      struct kk_fs_key key;
      kk_populate_fs_key(&key, state, partition);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));

      uint32_t view_mask = state->mv ? state->mv->view_mask : 0u;
      _mesa_blake3_update(&blake3_ctx, &view_mask, sizeof(view_mask));
   }

   enum kk_feature_key feature_key =
      kk_make_feature_key(enabled_features, pdev);
   _mesa_blake3_update(&blake3_ctx, &feature_key, sizeof(feature_key));

   _mesa_blake3_final(&blake3_ctx, blake3_out);
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

struct lower_ycbcr_state {
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *const *set_layouts;
};

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *_state, uint32_t set, uint32_t binding,
                        uint32_t array_index)
{
   const struct lower_ycbcr_state *state = _state;
   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct kk_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   if (bind_layout->immutable_samplers == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->array_size - 1);

   const struct kk_sampler *sampler =
      bind_layout->immutable_samplers[array_index];

   return sampler && sampler->vk.ycbcr_conversion
             ? &sampler->vk.ycbcr_conversion->state
             : NULL;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static bool
kk_nir_swizzle_fragment_output(nir_builder *b, nir_intrinsic_instr *intrin,
                               void *data)
{
   if (intrin->intrinsic != nir_intrinsic_store_output &&
       intrin->intrinsic != nir_intrinsic_load_output)
      return false;

   unsigned slot = nir_intrinsic_io_semantics(intrin).location;
   if (slot < FRAG_RESULT_DATA0)
      return false;

   const struct vk_graphics_pipeline_state *state =
      (const struct vk_graphics_pipeline_state *)data;
   VkFormat vk_format =
      state->rp->color_attachment_formats[slot - FRAG_RESULT_DATA0];
   if (vk_format == VK_FORMAT_UNDEFINED)
      return false;

   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   const struct kk_va_format *supported_format = kk_get_va_format(format);

   /* Check if we have to apply any swizzle */
   if (!supported_format->is_native) {
      unsigned channel_unswizzle[] = {
         supported_format->unswizzle.red, supported_format->unswizzle.green,
         supported_format->unswizzle.blue, supported_format->unswizzle.alpha};

      if (intrin->intrinsic == nir_intrinsic_store_output) {
         unsigned channel_swizzle[4] = {0u};
         for (uint32_t i = 0u; i < 4; ++i)
            channel_swizzle[channel_unswizzle[i]] = i;

         b->cursor = nir_before_instr(&intrin->instr);
         nir_def *to_replace = intrin->src[0].ssa;
         nir_def *swizzled = nir_swizzle(b, to_replace, channel_swizzle,
                                         to_replace->num_components);
         nir_src_rewrite(&intrin->src[0], swizzled);
      } else {
         b->cursor = nir_after_instr(&intrin->instr);
         nir_def *to_replace = &intrin->def;
         nir_def *swizzled = nir_swizzle(b, to_replace, channel_unswizzle,
                                         to_replace->num_components);
         nir_def_rewrite_uses_after(to_replace, swizzled);
      }
      return true;
   }

   return false;
}

static bool
kk_is_possible_both_depth_clip_clamp(
   const struct vk_graphics_pipeline_state *state, bool enabled)
{
   bool dyn_clamp =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE);
   bool dyn_clip =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE);

   /* If rasterization state is null, clamp must be dynamic, and clip must be
    * inverted from clamp if not also dynamic. Thus, they cannot match unless
    * both are dynamic. */
   if (!state->rs)
      return dyn_clamp && dyn_clip;

   /* If clip is static and inverted from clamp, they can never be the same */
   if (!dyn_clip &&
       state->rs->depth_clip_enable == VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP)
      return false;

   /* Need to account for:
    * - Both are dynamic
    * - Both are static and match the desired value
    * - One is dynamic and the other is static and matches the desired value
    */
   bool static_clamp_match = state->rs->depth_clamp_enable == enabled;
   bool static_clip_match =
      vk_rasterization_state_depth_clip_enable(state->rs) == enabled;
   return (dyn_clamp || static_clamp_match) && (dyn_clip || static_clip_match);
}

static void
kk_lower_vs_vbo(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
                const struct vk_pipeline_robustness_state *rs,
                const struct kk_shader_info *info)
{
   assert(!(nir->info.inputs_read & BITFIELD64_MASK(VERT_ATTRIB_GENERIC0)) &&
          "Fixed-function attributes not used in Vulkan");
   NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_in);
   /* the shader_out portion of this is load-bearing even for tess eval */
   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   if (info->vs.dynamic_vi) {
      NIR_PASS(_, nir, kk_nir_lower_vbo_prolog, info->vs.vi_int_slots,
               info->vs.vi_uint_slots);
      return;
   }

   bool robustness2 =
      rs->vertex_inputs ==
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;

   struct kk_attribute attributes[KK_MAX_ATTRIBS] = {};
   uint64_t attribs_read = nir->info.inputs_read >> VERT_ATTRIB_GENERIC0;
   u_foreach_bit(i, state->vi->attributes_valid) {
      const struct vk_vertex_attribute_state *attr = &state->vi->attributes[i];
      assert(state->vi->bindings_valid & BITFIELD_BIT(attr->binding));
      const struct vk_vertex_binding_state *binding =
         &state->vi->bindings[attr->binding];

      /* nir_assign_io_var_locations compacts vertex inputs, eliminating
       * unused inputs. We need to do the same here to match the locations.
       */
      unsigned slot = util_bitcount64(attribs_read & BITFIELD_MASK(i));
      attributes[slot].divisor = binding->divisor;
      attributes[slot].binding = attr->binding;
      attributes[slot].format = vk_format_to_pipe_format(attr->format);
      attributes[slot].buf = attr->binding;
      attributes[slot].instanced =
         binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   }
   NIR_PASS(_, nir, kk_nir_lower_vbo, attributes, robustness2);
}

/* Lowering for the stage which ends up as the vertex stage on hardware */
static void
kk_lower_hw_vs(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
               bool is_point)
{
   if (is_point)
      NIR_PASS(_, nir, msl_ensure_vertex_point_size_output);
   else
      nir_shader_intrinsics_pass(nir, msl_nir_vs_remove_point_size_write,
                                 nir_metadata_control_flow, NULL);

   NIR_PASS(_, nir, msl_ensure_vertex_position_output);
   NIR_PASS(_, nir, nir_lower_clip_halfz_dynamic);

   /* In any situation where both clip and clamp can be disabled, we need to
    * add viewport Z transform emulation to the shader */
   if (kk_is_possible_both_depth_clip_clamp(state, false))
      NIR_PASS(_, nir, msl_nir_lower_vs_disabled_depth_clamp_clip);

   NIR_PASS(_, nir, msl_nir_vs_io_types);
}

static inline uint8_t
kk_get_logical_color_att_index(const struct vk_graphics_pipeline_state *state,
                               uint8_t i)
{
   return (state->cal) ? state->cal->color_map[i] : i;
}

static void
kk_lower_fs_blend(nir_shader *nir,
                  const struct vk_graphics_pipeline_state *state)
{
   nir_lower_blend_options opts = {
      .scalar_blend_const = false,
      .logicop_enable = state->cb->logic_op_enable,
      .logicop_func = vk_logic_op_to_pipe(state->cb->logic_op),
   };

   static_assert(ARRAY_SIZE(opts.rt) == 8, "max RTs out of sync");
   for (unsigned i = 0; i < ARRAY_SIZE(opts.rt); ++i) {
      opts.rt[i].format = PIPE_FORMAT_NONE;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(opts.rt); ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
         continue;
      }

      nir_lower_blend_rt *rt = &opts.rt[logical_index];

      const struct vk_color_blend_attachment_state *att =
         &state->cb->attachments[i];
      rt->format =
         vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
      rt->colormask = att->write_mask;

      if (!att->blend_enable) {
         rt->rgb.src_factor = rt->alpha.src_factor = PIPE_BLENDFACTOR_ONE;
         rt->rgb.dst_factor = rt->alpha.dst_factor = PIPE_BLENDFACTOR_ZERO;
         rt->rgb.func = rt->alpha.func = PIPE_BLEND_ADD;
      } else if (att->color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
         rt->advanced_blend = true;
         rt->blend_mode = vk_advanced_blend_op_to_pipe(att->color_blend_op);
         rt->src_premultiplied = att->src_premultiplied;
         rt->dst_premultiplied = att->dst_premultiplied;
         rt->overlap = vk_blend_overlap_to_pipe(att->blend_overlap);

         /* Unused by runtime and not supported */
         assert(!att->clamp_results);
      } else {
         rt->rgb.src_factor =
            vk_blend_factor_to_pipe(att->src_color_blend_factor);
         rt->rgb.dst_factor =
            vk_blend_factor_to_pipe(att->dst_color_blend_factor);
         rt->rgb.func = vk_blend_op_to_pipe(att->color_blend_op);

         rt->alpha.src_factor =
            vk_blend_factor_to_pipe(att->src_alpha_blend_factor);
         rt->alpha.dst_factor =
            vk_blend_factor_to_pipe(att->dst_alpha_blend_factor);
         rt->alpha.func = vk_blend_op_to_pipe(att->alpha_blend_op);
      }
   }
   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_lower_blend, &opts);
   NIR_PASS(_, nir, nir_lower_undef_to_zero, NULL);
}

static bool
lower_subpass_dim(nir_builder *b, nir_tex_instr *tex, UNUSED void *_data)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   else if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
   else
      return false;

   return true;
}

static void
kk_lower_fs(struct kk_device *dev, nir_shader *nir,
            const struct vk_graphics_pipeline_state *state, bool partition)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   const struct vk_multisample_state *ms =
      partition ? NULL : kk_static_ms(state);

   nir->info.fs.uses_sample_shading |=
      state->ms && state->ms->sample_shading_enable;

   /* Must be lowered before blending */
   if (ms) {
      NIR_PASS(_, nir, msl_nir_lower_multisample_alpha,
               ms->alpha_to_coverage_enable, ms->alpha_to_one_enable);
   }

   /* msl_nir_lower_sample_shading needs to go before blending since
    * nir_lower_blend will always set uses_sample_shading to true if there's any
    * output read. I believe we do not need to lower it always, that is why it
    * goes here but need to double check. */
   if (nir->info.fs.uses_sample_shading)
      NIR_PASS(_, nir, msl_nir_lower_sample_shading);

   if (state->cb && !partition)
      kk_lower_fs_blend(nir, state);

   if (!partition) {
      enum pipe_format rts[MAX_DRAW_BUFFERS] = {PIPE_FORMAT_NONE};
      const struct vk_render_pass_state *rp = state->rp;
      for (uint32_t i = 0u; i < rp->color_attachment_count; ++i) {
         uint8_t logical_index = kk_get_logical_color_att_index(state, i);
         if (logical_index != MESA_VK_ATTACHMENT_UNUSED) {
            rts[logical_index] =
               vk_format_to_pipe_format(rp->color_attachment_formats[i]);
         }
      }

      NIR_PASS(_, nir, msl_nir_fs_force_output_signedness, rts);
   }

   if ((!partition &&
        state->rp->depth_attachment_format == VK_FORMAT_UNDEFINED) ||
       nir->info.fs.early_fragment_tests) {
      NIR_PASS(_, nir, msl_nir_fs_remove_depth_write);
   }

   /* In any situation where both clip and clamp can be enabled, we need to
    * add clamp emulation to the shader */
   if (partition || kk_is_possible_both_depth_clip_clamp(state, true))
      NIR_PASS(_, nir, msl_nir_lower_fs_combined_depth_clamp_clip);

   /* Input attachments are treated as 2D textures. Fixes sampler dimension */
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_subpass_dim, nir_metadata_all,
            NULL);

   /* Swizzle non-native formats' outputs */
   if (!partition)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               kk_nir_swizzle_fragment_output, nir_metadata_control_flow,
               (void *)state);

   NIR_PASS(_, nir, msl_nir_fs_io_types);

   if (ms && ms->rasterization_samples && ms->sample_mask != UINT16_MAX) {

      /* KK_WORKAROUND_7 */
      if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(7))) {
         if (!nir->info.fs.early_fragment_tests) {
            nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
            nir_builder b = nir_builder_at(nir_after_impl(entrypoint));

            nir_def *sample_id = nir_load_sample_id(&b);
            nir_def *sample_bit = nir_ishl(&b, nir_imm_int(&b, 1), sample_id);
            nir_def *sample_mask_bit =
               nir_iand(&b, nir_load_sample_mask_in(&b), sample_bit);
            nir_discard_if(&b, nir_ieq_imm(&b, sample_mask_bit, 0u));
         }
      }
      NIR_PASS(_, nir, msl_lower_static_sample_mask, ms->sample_mask);
   }
   /* Check https://github.com/KhronosGroup/Vulkan-Portability/issues/54 for
    * explanation on why we need this. */
   else if (nir->info.fs.needs_full_quad_helper_invocations ||
            nir->info.fs.needs_coarse_quad_helper_invocations) {
      struct kk_physical_device *pdev = kk_device_physical(dev);

      /* Metal by default merges triangles which results in incorrect edges, see
       * mentioned issue above. The issue is that if we disable them through
       * writing to the sample mask, then derivatives are broken for multisample
       * rendering in M1 and M2 with macOS 26. This bug is fixed in macOS 27.
       *
       * This is why we are choosing the lesser evil which is incorrect edges
       * for multisampled rendering. Since CTS does not have tests for the edge
       * case with multisample, we get a clean run. This does not mean we are
       * Vulkan conformant with macOS26 for M1 and M2.
       */
      bool ms_bug_present = !ns_is_os_version_at_least(27, 0, 0) &&
                            (pdev->info.gpu_apple_family == 7 ||
                             pdev->info.gpu_apple_family == 8) &&
                            ms && ms->rasterization_samples > 1;
      if (!ms_bug_present)
         NIR_PASS(_, nir, msl_disable_triangle_merge);
   }

   /* KK_WORKAROUND_5 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(5)))
      NIR_PASS(_, nir, msl_nir_fake_guard_for_discards);
   /* KK_WORKAROUND_4 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(4))) {
      NIR_PASS(_, nir, nir_lower_helper_writes, true);
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
   }
}

static bool
kk_fs_reads_ds_input_attachment(const nir_shader *nir, uint32_t depth_att,
                                uint32_t stencil_att, bool indices_known)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_image_deref_depth_input_attachment_load:
            case nir_intrinsic_image_deref_stencil_input_attachment_load:
               return true;
            case nir_intrinsic_image_deref_input_attachment_load: {
               if (!indices_known || !nir_src_is_const(intr->src[3]))
                  return true;
               const uint32_t idx =
                  nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[3]);
               if (idx == depth_att || idx == stencil_att)
                  return true;
               break;
            }
            default:
               break;
            }
         }
      }
   }

   return false;
}

static bool
kk_fs_needs_forced_depth_write(const nir_shader *nir,
                               const struct vk_graphics_pipeline_state *state,
                               bool partition)
{
   if (partition) {
      return kk_fs_reads_ds_input_attachment(
         nir, NIR_VARIABLE_NO_INDEX, NIR_VARIABLE_NO_INDEX, false);
   }

   const struct vk_input_attachment_location_state *ial =
      state ? state->ial : NULL;
   if (ial == NULL || state->rp == NULL)
      return false;

   const bool has_depth_ia =
      state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED &&
      ial->depth_att != MESA_VK_ATTACHMENT_NO_INDEX;
   const bool has_stencil_ia =
      state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED &&
      ial->stencil_att != MESA_VK_ATTACHMENT_NO_INDEX;

   if (!has_depth_ia && !has_stencil_ia)
      return false;

   if (has_static_depth_stencil_state(state)) {
      const struct vk_depth_stencil_state *ds = state->ds;

      const bool writes_depth =
         has_depth_ia && ds->depth.test_enable && ds->depth.write_enable;
      const bool writes_stencil =
         has_stencil_ia && ds->stencil.test_enable &&
         ds->stencil.write_enable &&
         (ds->stencil.front.write_mask | ds->stencil.back.write_mask);

      if (!writes_depth && !writes_stencil)
         return false;
   }

   const uint32_t depth_att =
      has_depth_ia ? ial->depth_att : NIR_VARIABLE_NO_INDEX;
   const uint32_t stencil_att =
      has_stencil_ia ? ial->stencil_att : NIR_VARIABLE_NO_INDEX;

   const bool indices_known =
      !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);

   return kk_fs_reads_ds_input_attachment(nir, depth_att, stencil_att,
                                          indices_known);
}

static void
kk_lower_nir(struct kk_device *dev, nir_shader *nir, bool emulated_stage,
             bool partition, const struct vk_pipeline_robustness_state *rs,
             uint32_t set_layout_count,
             struct vk_descriptor_set_layout *const *set_layouts,
             const struct vk_graphics_pipeline_state *state,
             enum kk_feature_key features, bool *tex_input_attachment_out)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   if (nir->info.io_lowered)
      return;

   if (nir->info.stage == MESA_SHADER_GEOMETRY ||
       (!emulated_stage && (nir->info.stage == MESA_SHADER_VERTEX ||
                            nir->info.stage == MESA_SHADER_TESS_EVAL))) {
      nir_foreach_variable_with_modes(var, nir, nir_var_shader_out) {
         var->data.interpolation = INTERP_MODE_NONE;
         var->data.centroid = false;
         var->data.sample = false;
      }
      nir_validate_shader(nir, "KK independent producer interpolation");
   }

   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;

   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   /* Massage IO related variables to please Metal */
   const uint32_t view_mask = state && state->mv ? state->mv->view_mask : 0u;
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, kk_nir_lower_vs_multiview, view_mask);

      /* kk_nir_lower_vs_multiview may create a temporary array to assign the
       * correct view index. Since we don't handle derefs, we need to get rid of
       * them. */
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 0,
               glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, kk_nir_lower_fs_multiview, view_mask);

      /* Run before nir_lower_input_attachments() below, which rewrites the
       * subpass loads it looks for. */
      if (kk_fs_needs_forced_depth_write(nir, state, partition))
         NIR_PASS(_, nir, msl_ensure_depth_write);

      bool static_ia_map =
         !partition && state && state->ial &&
         !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP) &&
         !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_COLOR_ATTACHMENT_MAP);
      bool tex_ia = msl_nir_lower_input_attachments(
         nir, static_ia_map ? state->ial : NULL,
         static_ia_map ? state->cal : NULL);
      if (tex_input_attachment_out)
         *tex_input_attachment_out = tex_ia;
   }

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr_conversion,
            &ycbcr_state);

   /* Common msl texture lowering needs to happen after ycbcr lowering and
    * before descriptor lowering. */
   NIR_PASS(_, nir, msl_lower_textures, pdev->info.gpu_apple_family < 10);

   /* Lower push constants before lower_descriptors */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   NIR_PASS(_, nir, nir_lower_memory_model);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            kk_buffer_addr_format(rs->storage_buffers));
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            kk_buffer_addr_format(rs->uniform_buffers));

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            shared_var_info);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);

   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
      /* QMD::SHARED_MEMORY_SIZE requires an alignment of 256B so it's safe to
       * align everything up to 16B so we can write whole vec4s.
       */
      nir->info.shared_size = align(nir->info.shared_size, 16);
      NIR_PASS(_, nir, nir_zero_initialize_shared_memory, nir->info.shared_size,
               16);

      /* We need to call lower_compute_system_values again because
       * nir_zero_initialize_shared_memory generates load_invocation_id which
       * has to be lowered to load_invocation_index.
       */
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   }

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~nir_var_function_temp);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value,
            NULL);
   nir->info.io_lowered = true;

   /* Required before kk_nir_lower_vbo so load_input intrinsics' parents are
    * load_const, otherwise the pass will complain */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   /* These passes operate on lowered IO. */
   if ((nir->info.stage == MESA_SHADER_VERTEX ||
        nir->info.stage == MESA_SHADER_TESS_EVAL) &&
       !emulated_stage) {
      bool is_point = nir->info.stage == MESA_SHADER_TESS_EVAL
                         ? nir->info.tess.point_mode
                         : kk_topology_is_point(state, partition);
      kk_lower_hw_vs(nir, state, is_point);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      kk_lower_fs(dev, nir, state, partition);
   }

   if (features & KK_FEAT_CUSTOM_BORDER)
      NIR_PASS(_, nir, kk_nir_lower_custom_border);

   if (features & KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED)
      NIR_PASS(_, nir, kk_nir_lower_image_view_min_lod);

   /* Descriptor lowering needs to happen after lowering blend since we will
    * generate a nir_intrinsic_load_blend_const_color_rgba which gets lowered by
    * the lower descriptor pass
    */
   NIR_PASS(_, nir, kk_nir_lower_descriptors, rs, set_layout_count,
            set_layouts);

   /* KK_WORKAROUND_16 - must be called after kk_nir_lower_descriptors(), which
    * lowers all image intrinsics to be bindless */
   if (rs->images ==
          VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2 &&
       !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(16)))
      NIR_PASS(_, nir, msl_lower_robustness2_images);

   /* KK_WORKAROUND_18 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(18)))
      NIR_PASS(_, nir, kk_nir_add_device_barrier_workaround);

   NIR_PASS(_, nir, kk_nir_lower_textures);

   if (features & KK_FEAT_NULL_DESCRIPTOR)
      NIR_PASS(_, nir, kk_nir_lower_null_images);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
}

struct kk_fs_variant_entry {
   struct kk_fs_link_key key;
   struct kk_fs_variant variant;
   VkResult result;
   bool compiling;
   cnd_t ready;
};

static const struct vk_shader_ops kk_shader_ops;

static void
kk_shader_destroy(struct vk_device *vk_dev, struct kk_shader *shader,
                  const VkAllocationCallbacks *pAllocator)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);

   struct kk_pipeline_handles *pipe = &shader->pipeline;

   if (shader->info.stage == MESA_SHADER_COMPUTE) {
      if (pipe->cs)
         mtl_release(pipe->cs);
      pipe->cs = NULL;
   } else if (shader->info.stage == MESA_SHADER_VERTEX) {
      /* Pre-render compute pipelines. */
      for (uint32_t i = 0u; i < pipe->gfx.pre_render_count; ++i) {
         mtl_release(pipe->gfx.pre_render[i]);
         pipe->gfx.pre_render[i] = NULL;
      }
      pipe->gfx.pre_render_count = 0u;

      /* Graphics pipeline. */
      if (pipe->gfx.render)
         mtl_release(pipe->gfx.render);
      if (pipe->gfx.ds_handle)
         mtl_release(pipe->gfx.ds_handle);
      pipe->gfx.render = NULL;
      pipe->gfx.ds_handle = NULL;

      /* Serialization data. */
      u_foreach_bit(i, shader->info.vs.additional_stages_bits) {
         struct msl_compile_data *data = &shader->msl_data[i];
         ralloc_free((void *)data->entrypoint_name);
         ralloc_free((void *)data->code);
      }
   }

   kk_vi_prologs_destroy(shader);

   if (shader->fast.fn)
      mtl_release(shader->fast.fn);
   if (shader->fast.lib)
      mtl_release(shader->fast.lib);
   if (shader->fast_points.fn)
      mtl_release(shader->fast_points.fn);
   if (shader->fast_points.lib)
      mtl_release(shader->fast_points.lib);
   if (shader->so_cs)
      mtl_release(shader->so_cs);

   if (shader->variants) {
      hash_table_foreach(shader->variants, he) {
         struct kk_fs_variant_entry *entry = he->data;
         if (entry->variant.fn)
            mtl_release(entry->variant.fn);
         if (entry->variant.lib)
            mtl_release(entry->variant.lib);
         cnd_destroy(&entry->ready);
      }
      _mesa_hash_table_destroy(shader->variants, NULL);
   }
   mtx_destroy(&shader->variants_lock);
   kk_shader_nir_finish(&shader->fs_nir);
   kk_shader_nir_finish(&shader->rast_point_nir);

   struct msl_compile_data *data = &shader->msl_data[shader->info.stage];
   ralloc_free((void *)data->entrypoint_name);
   ralloc_free((void *)data->code);

   ralloc_free((void *)shader->gs_main.entrypoint_name);
   ralloc_free((void *)shader->gs_main.code);
   ralloc_free((void *)shader->msl_points.entrypoint_name);
   ralloc_free((void *)shader->msl_points.code);
   ralloc_free((void *)shader->msl_emu.entrypoint_name);
   ralloc_free((void *)shader->msl_emu.code);

   vk_shader_free(&dev->vk, pAllocator, &shader->vk);
}

static bool
gather_vs_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   BITSET_WORD *attribs_read = data;
   BITSET_SET(attribs_read, (io.location - VERT_ATTRIB_GENERIC0));
   return false;
}

struct vs_input_types {
   uint32_t attribs_read;
   uint32_t int_slots;
   uint32_t uint_slots;
};

static bool
gather_vs_input_types(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   struct vs_input_types *types = data;
   unsigned attrib =
      nir_intrinsic_io_semantics(intr).location - VERT_ATTRIB_GENERIC0;
   /* Slots are compacted the way kk_lower_vs_vbo numbers them */
   unsigned slot = util_bitcount(types->attribs_read & BITFIELD_MASK(attrib));
   switch (nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr))) {
   case nir_type_int:
      types->int_slots |= BITFIELD_BIT(slot);
      break;
   case nir_type_uint:
      types->uint_slots |= BITFIELD_BIT(slot);
      break;
   default:
      break;
   }
   return false;
}

static bool
fs_uses_flat_varying(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block_safe(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_input)
                  return true;
            }
         }
      }
   }
   return false;
}

static bool
gather_fs_io(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct kk_shader_info *info = data;

   if (intr->intrinsic == nir_intrinsic_load_primitive_id) {
      info->fs.reads_primitive_id = true;
      return false;
   }

   if (intr->intrinsic == nir_intrinsic_load_input ||
       intr->intrinsic == nir_intrinsic_load_interpolated_input) {
      unsigned idx = nir_src_as_uint(
         intr->src[intr->intrinsic == nir_intrinsic_load_interpolated_input
                      ? 1u
                      : 0u]);
      nir_io_semantics io = nir_intrinsic_io_semantics(intr);
      unsigned loc = io.location + idx;
      if (loc >= VARYING_SLOT_VAR0 && loc <= VARYING_SLOT_VAR31)
         info->fs.inputs_read |= BITFIELD64_BIT(loc);
      return false;
   }

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   if (io.dual_source_blend_index ||
       io.location == FRAG_RESULT_DUAL_SRC_BLEND)
      info->fs.dual_source_blend = true;

   if (io.location == FRAG_RESULT_DEPTH) {
      info->fs.writes_depth = true;
   } else if (io.location == FRAG_RESULT_STENCIL) {
      info->fs.writes_stencil = true;
   } else if (io.location >= FRAG_RESULT_DATA0 &&
              io.location < FRAG_RESULT_DATA0 + MAX_DRAW_BUFFERS) {
      unsigned rt = io.location - FRAG_RESULT_DATA0;
      info->fs.color_outputs |= BITFIELD_BIT(rt);
      info->fs.output_base_type[rt] =
         nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));
   }
   return false;
}

static void
gather_shader_info(struct kk_shader *shader, nir_shader *nir,
                   const struct vk_graphics_pipeline_state *state)
{
   shader->info.stage = nir->info.stage;
   shader->info.uses_per_draw_data = msl_gather_uses_per_draw_data(nir);
   shader->info.num_cull_distances = nir->info.cull_distance_array_size;
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_shader_intrinsics_pass(nir, gather_vs_inputs, nir_metadata_all,
                                 &shader->info.vs.attribs_read);
      shader->info.vs.dynamic_vi = !kk_vi_is_static(state);
      bool emulated = nir->info.next_stage == MESA_SHADER_TESS_CTRL ||
                      nir->info.next_stage == MESA_SHADER_GEOMETRY;
      /* Only a VS that rasterizes gets its prologs linked per layout at draw
       * time. A VS emulated as compute is compiled up front, so it gets the
       * prologs that read the layout from the root table in its own source.
       * With no attributes there is nothing to fetch. */
      shader->info.vs.vi_prolog = shader->info.vs.dynamic_vi &&
                                  shader->info.vs.attribs_read && !emulated;
      if (shader->info.vs.dynamic_vi) {
         struct vs_input_types types = {
            .attribs_read = shader->info.vs.attribs_read,
         };
         nir_shader_intrinsics_pass(nir, gather_vs_input_types,
                                    nir_metadata_all, &types);
         shader->info.vs.vi_int_slots = types.int_slots;
         shader->info.vs.vi_uint_slots = types.uint_slots & ~types.int_slots;
      }
      shader->info.outputs_written = nir->info.outputs_written;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Some meta shaders like vk-meta-resolve will have depth_layout as NONE
       * which is not a valid Metal layout */
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      shader->info.fs.ms_static =
         !shader->info.partial && kk_static_ms(state) != NULL;
      nir_shader_intrinsics_pass(nir, gather_fs_io, nir_metadata_all,
                                 &shader->info);
      shader->info.fs.uses_flat_varyings =
         fs_uses_flat_varying(nir) || shader->info.fs.reads_primitive_id;
   } else if (nir->info.stage == MESA_SHADER_COMPUTE) {
      shader->info.cs.local_size.x = nir->info.workgroup_size[0];
      shader->info.cs.local_size.y = nir->info.workgroup_size[1];
      shader->info.cs.local_size.z = nir->info.workgroup_size[2];
   }
}

static void
modify_nir_info(nir_shader *nir)
{
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* Vertex attribute fetch is done in shader through argument buffers. */
      nir->info.inputs_read = 0u;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Some meta shaders like vk-meta-resolve will have depth_layout as NONE
       * which is not a valid Metal layout */
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;

      /* These values are part of the declaration and go with IO. We only
       * require the instrunctions to understand interpolation mode. */
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);
   }
}

static bool
lower_vertex_id_zero_base(struct nir_builder *b, nir_intrinsic_instr *intrin,
                          void *data)
{
   if (intrin->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def_rewrite_uses(&intrin->def, id);

   return true;
}

static bool
kk_nir_lower_vertex_id_zero_base(struct nir_shader *nir)
{
   bool progress = nir_shader_intrinsics_pass(nir, lower_vertex_id_zero_base,
                                              nir_metadata_control_flow, NULL);

   if (progress) {
      BITSET_SET(nir->info.system_values_read,
                 SYSTEM_VALUE_GLOBAL_INVOCATION_ID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   }
   return progress;
}

/* Consumes nir */
static void
kk_compile_msl(struct kk_physical_device *pdev, nir_shader *nir,
               const struct vk_graphics_pipeline_state *state, bool partition,
               const char *vi_prolog, struct msl_compile_data *data,
               uint64_t *outputs_written, const bool apply_wa19)
{
   NIR_PASS(_, nir, kk_nir_lower_poly);

   if (partition && (nir->info.stage == MESA_SHADER_VERTEX ||
                     nir->info.stage == MESA_SHADER_FRAGMENT))
      NIR_PASS(_, nir, msl_nir_widen_generic_varyings);

   msl_optimize_nir(nir);
   modify_nir_info(nir);

   if (outputs_written)
      *outputs_written = nir->info.outputs_written;

   struct nir_to_msl_options translate_options = {
      .mem_ctx = NULL,
      .disabled_workarounds = pdev->settings.disabled_workarounds,
      .vi_prolog = vi_prolog,
      .separate_io = partition,
   };

   if (!apply_wa19)
      translate_options.disabled_workarounds |= BITFIELD64_BIT(19);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
         /* If the attachment is unused, default to 4 to avoid issues with alpha
          * to coverage with unused attachments. */
         translate_options.rts_component_count[i] = 4;
      }
      for (uint32_t i = 0u;
           state && state->rp && i < state->rp->color_attachment_count; ++i) {
         uint8_t logical_index = kk_get_logical_color_att_index(state, i);
         if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
            continue;
         }
         enum pipe_format format =
            vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
         if (format != PIPE_FORMAT_NONE) {
            translate_options.rts_component_count[logical_index] =
               util_format_get_nr_components(format);
         }
      }
   }

   data->code = nir_to_msl(nir, &translate_options);
   const char *entrypoint_name = nir_shader_get_entrypoint(nir)->function->name;

   /* We need to steal so it doesn't get destroyed with the nir. Needs to happen
    * after nir_to_msl since that's where we rename the entrypoint.
    */
   ralloc_steal(NULL, (void *)entrypoint_name);
   data->entrypoint_name = (char *)entrypoint_name;

   if (KK_DEBUG(MSL))
      mesa_logi("%s\n", data->code);

   ralloc_free(nir);
}

static VkResult
kk_compile_shader(struct kk_device *dev, nir_shader *nir,
                  struct kk_shader *prev_stage, bool partition,
                  const struct vk_pipeline_robustness_state *robustness,
                  const struct vk_graphics_pipeline_state *state,
                  const VkAllocationCallbacks *pAllocator,
                  struct kk_shader **shader_out, bool apply_wa19,
                  bool force_wa19)
{
   assert(nir->info.io_lowered && "nir must have lowered io");
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct kk_shader *shader;
   VkResult result = VK_SUCCESS;

   mesa_shader_stage stage = nir->info.stage;
   mesa_shader_stage next_stage = nir->info.next_stage;
   shader = vk_shader_zalloc(&dev->vk, &kk_shader_ops, stage, pAllocator,
                             sizeof(*shader));
   if (shader == NULL) {
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   mtx_init(&shader->variants_lock, mtx_plain);
   shader->info.partial = partition;
   gather_shader_info(shader, nir, state);
   shader->info.rast_num_cull_distances = shader->info.num_cull_distances;

   if (partition && stage == MESA_SHADER_FRAGMENT) {
      if (!kk_shader_nir_store(&shader->fs_nir, nir)) {
         ralloc_free(nir);
         kk_shader_destroy(&dev->vk, shader, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   unsigned num_cull_distances =
      prev_stage ? prev_stage->info.num_cull_distances : 0;
   /* A GS lowers clip and cull distances on its rasterization VS instead; the
    * stage feeding it has none after linking */
   if (stage != MESA_SHADER_GEOMETRY)
      msl_nir_lower_clip_cull_distance(nir, num_cull_distances);

   /* When using poly to emulate tessellation or GS, the VS and TCS are turned
    * to compute shaders that will be dispatched before the draw call. The TES
    * becomes a VS, or a compute shader when a GS follows. A GS becomes a
    * compute pass plus a VS that rasterizes its output. */
   if (stage == MESA_SHADER_VERTEX) {
      /* VBO lowering needs to go here otherwise, the linking step removes all
       * inputs since we read vertex attributes from UBOs. */
      shader->info.vs.vi_robust2 =
         robustness->vertex_inputs ==
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
      kk_lower_vs_vbo(nir, state, robustness, &shader->info);
      if (next_stage == MESA_SHADER_TESS_CTRL ||
          next_stage == MESA_SHADER_GEOMETRY) {
         /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
          * 32-bit, which we support. Lower vertex outputs to scalar. */
         NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL,
                  NULL);

         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         NIR_PASS(_, nir, kk_nir_lower_vertex_id_zero_base);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
         NIR_PASS(_, nir, poly_nir_lower_sw_vs);
      } else
         /* Metal's instance_id contains base_instance. When the emulation path
          * is taken, since we launch compute, they correctly get translated.
          * For the non-emulated path we need to subtract base_instance... */
         NIR_PASS(_, nir, msl_nir_lower_instance_id);
   } else if (stage == MESA_SHADER_TESS_CTRL) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower TCS inputs & outputs to scalar. */
      NIR_PASS(_, nir, nir_lower_io_to_scalar,
               nir_var_shader_in | nir_var_shader_out, NULL, NULL);

      NIR_PASS(_, nir, poly_nir_lower_tcs, false);

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      shader->info.tess.tcs_output_patch_size = nir->info.tess.tcs_vertices_out;
      shader->info.tess.tcs_per_vertex_outputs =
         poly_tcs_per_vertex_outputs(nir);
      shader->info.tess.tcs_nr_patch_outputs =
         util_last_bit(nir->info.patch_outputs_written);
      shader->info.tess.tcs_output_stride = poly_tcs_output_stride(nir);
   } else if (stage == MESA_SHADER_TESS_EVAL) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower TES inputs to scalar, and outputs too
       * when a GS reads them from memory. */
      nir_variable_mode modes = nir_var_shader_in;
      if (next_stage == MESA_SHADER_GEOMETRY)
         modes |= nir_var_shader_out;
      NIR_PASS(_, nir, nir_lower_io_to_scalar, modes, NULL, NULL);

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      bool to_hw_vs = next_stage != MESA_SHADER_GEOMETRY;
      /* This destroys info so it needs to happen after the gather */
      NIR_PASS(_, nir, poly_nir_lower_tes, to_hw_vs);
      if (!to_hw_vs) {
         shader->info.outputs_written = nir->info.outputs_written;
         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
      }
   } else if (stage == MESA_SHADER_GEOMETRY) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower GS inputs to scalar. */
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in, NULL, NULL);

      nir_shader *count = NULL, *rast = NULL, *pre_gs = NULL;
      /* Keeps work that only feeds side effects out of the rasterization VS,
       * where the GPU watchdog resets long vertex work */
      NIR_PASS(_, nir, poly_nir_lower_gs_with_side_effects, &count, &rast,
               &pre_gs, &shader->info.gs, true);

      /* Only transform feedback and pipeline statistics need these, and KK
       * exposes neither */
      ralloc_free(count);
      ralloc_free(pre_gs);

      /* poly selects the rasterized vertex through shader_temp variables,
       * localize them so msl_optimize_nir turns them into SSA */
      NIR_PASS(_, rast, nir_lower_global_vars_to_local);

      kk_lower_hw_vs(rast, state, shader->info.gs.mode == MESA_PRIM_POINTS);
      msl_nir_lower_clip_cull_distance(rast, 0);
      /* Descriptors were lowered with the GS, this lowers the system values
       * the hardware vertex lowering added */
      NIR_PASS(_, rast, kk_nir_lower_descriptors, robustness, 0, NULL);
      kk_compile_msl(pdev, rast, state, partition, NULL,
                     &shader->msl_data[MESA_SHADER_GEOMETRY],
                     &shader->info.rast_outputs_written, false);

      nir->info.stage = MESA_SHADER_COMPUTE;
      memset(&nir->info.cs, 0, sizeof(nir->info.cs));
      nir->xfb_info = NULL;
   }

   /* The geometry stage's own slot holds its rasterization VS */
   bool rast = nir->info.stage == MESA_SHADER_VERTEX;
   if (rast && stage == MESA_SHADER_VERTEX &&
       kk_topology_is_unknown(state, partition)) {
      shader->info.rast_point_variant = true;
      if (!kk_shader_nir_store(&shader->rast_point_nir, nir)) {
         ralloc_free(nir);
         kk_shader_destroy(&dev->vk, shader, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      nir_shader_intrinsics_pass(nir, msl_nir_vs_remove_point_size_write,
                                 nir_metadata_control_flow, NULL);
   }

   /* KK_WORKAROUND_19: GS main and the stage feeding GS are dispatched
    * through the buggy Metal entry point. */
   apply_wa19 &= stage == MESA_SHADER_GEOMETRY ||
                 next_stage == MESA_SHADER_GEOMETRY || force_wa19;
   /* A VS emulated as compute calls prologs that read the layout from the
    * root table, defined in its own source. */
   char *vi_prolog = NULL;
   if (shader->info.stage == MESA_SHADER_VERTEX && shader->info.vs.dynamic_vi &&
       shader->info.vs.attribs_read && !shader->info.vs.vi_prolog)
      vi_prolog = kk_vi_prolog_source(NULL, &shader->info, NULL, false);
   kk_compile_msl(pdev, nir,
                  partition && stage == MESA_SHADER_FRAGMENT ? NULL : state,
                  partition, vi_prolog,
                  stage == MESA_SHADER_GEOMETRY ? &shader->gs_main
                                                : &shader->msl_data[stage],
                  rast ? &shader->info.rast_outputs_written : NULL, apply_wa19);
   ralloc_free(vi_prolog);

   *shader_out = shader;

   return result;
}

static const struct vk_pipeline_robustness_state rs_none = {
   .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
};

VkResult
kk_compile_nir_shader(struct kk_device *dev, nir_shader *nir,
                      const VkAllocationCallbacks *alloc,
                      struct kk_shader **shader_out)
{
   const struct kk_physical_device *pdev = kk_device_physical(dev);

   assert(nir->info.stage == MESA_SHADER_COMPUTE);
   if (nir->options == NULL)
      nir->options = kk_get_nir_options((struct vk_physical_device *)&pdev->vk,
                                        nir->info.stage, &rs_none);

   struct kk_shader *shader = NULL;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   VkResult result = kk_compile_shader(dev, nir, NULL, false, &rs_none, NULL,
                                       alloc, &shader, false, false);
   if (result != VK_SUCCESS)
      return result;

   *shader_out = shader;

   return VK_SUCCESS;
}

static void
nir_opts(nir_shader *nir, void *data)
{
   bool progress;

   do {
      progress = false;

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);

      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_licm, NULL);

      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &(nir_opt_peephole_select_options){
                  .limit = 8,
                  .expensive_alu_ok = true,
                  .discard_ok = true,
               });

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);

      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static nir_shader *
get_empty_nir(struct kk_device *dev, mesa_shader_stage stage,
              const struct vk_graphics_pipeline_state *state,
              enum kk_feature_key features, bool partition)
{
   nir_shader *nir = nir_shader_create(
      NULL, stage,
      kk_get_nir_options(&kk_device_physical(dev)->vk, stage, NULL));

   nir_function *function = nir_function_create(nir, "main_entrypoint");
   function->is_entrypoint = true;
   nir_function_impl_create(function);

   const struct vk_pipeline_robustness_state no_robustness = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED,
      .null_uniform_buffer_descriptor = false,
      .null_storage_buffer_descriptor = false,
   };
   kk_lower_nir(dev, nir, false, partition, &no_robustness, 0u, NULL, state,
                features, NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return nir;
}

static VkResult
kk_compile_compute_pipeline(struct kk_device *device,
                            const struct msl_compile_data *data,
                            uint32_t local_size_threads,
                            mtl_compute_pipeline_state **pipe)
{
   struct kk_physical_device *pdev = kk_device_physical(device);

   mtl_library *library = mtl_new_library(
      device->mtl_compiler_handle, data->code, pdev->info.msl_version,
      MTL_MATH_MODE_FAST, MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST);
   if (library == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   mtl_function_descriptor *function =
      mtl_new_library_function_descriptor(library, data->entrypoint_name);
   mtl_compute_pipeline_state *pipeline = mtl_new_compute_pipeline_state(
      device->mtl_compiler_handle, function, local_size_threads);
   mtl_release(function);
   mtl_release(library);

   if (pipeline == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   *pipe = pipeline;

   return VK_SUCCESS;
}

static mtl_depth_stencil_state *
kk_compile_ds_state(struct kk_device *device, struct kk_shader_info *info)
{
   mtl_stencil_descriptor *front = NULL;
   mtl_stencil_descriptor *back = NULL;
   mtl_depth_stencil_descriptor *descriptor =
      mtl_new_depth_stencil_descriptor();
   mtl_depth_stencil_descriptor_set_depth_write_enabled(
      descriptor, info->vs.has_depth_write);
   mtl_depth_stencil_descriptor_set_depth_compare_function(
      descriptor, info->vs.depth_compare_op);

   if (info->vs.has_stencil_test) {
      back = mtl_new_stencil_descriptor();
      mtl_stencil_descriptor_set_depth_failure_operation(
         back, info->vs.stencil_back.depth_fail);
      mtl_stencil_descriptor_set_stencil_failure_operation(
         back, info->vs.stencil_back.fail);
      mtl_stencil_descriptor_set_depth_stencil_pass_operation(
         back, info->vs.stencil_back.pass);
      mtl_stencil_descriptor_set_stencil_compare_function(
         back, info->vs.stencil_back.compare);
      mtl_stencil_descriptor_set_read_mask(back,
                                           info->vs.stencil_back.compare_mask);
      mtl_stencil_descriptor_set_write_mask(back,
                                            info->vs.stencil_back.write_mask);
      mtl_depth_stencil_descriptor_set_back_face_stencil(descriptor, back);

      front = mtl_new_stencil_descriptor();
      mtl_stencil_descriptor_set_depth_failure_operation(
         front, info->vs.stencil_front.depth_fail);
      mtl_stencil_descriptor_set_stencil_failure_operation(
         front, info->vs.stencil_front.fail);
      mtl_stencil_descriptor_set_depth_stencil_pass_operation(
         front, info->vs.stencil_front.pass);
      mtl_stencil_descriptor_set_stencil_compare_function(
         front, info->vs.stencil_front.compare);
      mtl_stencil_descriptor_set_read_mask(front,
                                           info->vs.stencil_front.compare_mask);
      mtl_stencil_descriptor_set_write_mask(front,
                                            info->vs.stencil_front.write_mask);
      mtl_depth_stencil_descriptor_set_front_face_stencil(descriptor, front);
   }

   mtl_depth_stencil_state *state =
      mtl_new_depth_stencil_state(device->mtl_handle, descriptor);

   if (front)
      mtl_release(front);
   if (back)
      mtl_release(back);
   mtl_release(descriptor);

   return state;
}

static void
kk_gather_ds_info(const struct vk_depth_stencil_state *ds, bool has_depth,
                  bool has_stencil, struct kk_shader_info *info)
{
   /* Depth */
   if (has_depth && ds->depth.test_enable) {
      info->vs.has_depth_write = ds->depth.write_enable;
      info->vs.depth_compare_op = ds->depth.compare_op;
   } else {
      info->vs.has_depth_write = false;
      info->vs.depth_compare_op = VK_COMPARE_OP_ALWAYS;
   }

   /* Stencil */
   info->vs.has_stencil_test = has_stencil && ds->stencil.test_enable;
   if (info->vs.has_stencil_test) {
      info->vs.stencil_back.depth_fail = ds->stencil.back.op.depth_fail;
      info->vs.stencil_back.fail = ds->stencil.back.op.fail;
      info->vs.stencil_back.pass = ds->stencil.back.op.pass;
      info->vs.stencil_back.compare = ds->stencil.back.op.compare;
      info->vs.stencil_back.compare_mask = ds->stencil.back.compare_mask;
      info->vs.stencil_back.write_mask = ds->stencil.back.write_mask;

      info->vs.stencil_front.depth_fail = ds->stencil.front.op.depth_fail;
      info->vs.stencil_front.fail = ds->stencil.front.op.fail;
      info->vs.stencil_front.pass = ds->stencil.front.op.pass;
      info->vs.stencil_front.compare = ds->stencil.front.op.compare;
      info->vs.stencil_front.compare_mask = ds->stencil.front.compare_mask;
      info->vs.stencil_front.write_mask = ds->stencil.front.write_mask;
   }
}

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                               bool has_depth, bool has_stencil)
{
   struct kk_shader_info info = {};
   kk_gather_ds_info(ds, has_depth, has_stencil, &info);
   return kk_compile_ds_state(device, &info);
}

static void
kk_msl_copy(struct msl_compile_data *dst, const struct msl_compile_data *src)
{
   dst->code = ralloc_strdup(NULL, src->code);
   dst->entrypoint_name = ralloc_strdup(NULL, src->entrypoint_name);
}

/* Copies all msl shader data to the vertex and gathers information for pipeline
 * compilation. */
static void
gather_graphics_pipeline_create_info(
   const struct vk_graphics_pipeline_state *state, struct kk_shader **shaders,
   uint32_t shader_count)
{
   assert(state && shader_count >= 2 &&
          "state, vertex and fragment shaders are a must");
   struct kk_shader *vs = shaders[0];
   struct kk_shader_info *info = &vs->info;

   /* Render pass data */
   const struct vk_render_pass_state *rp = state->rp;
   bool has_depth = rp->depth_attachment_format != VK_FORMAT_UNDEFINED;
   bool has_stencil = rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;
   {
      info->vs.color_attachment_count = rp->color_attachment_count;
      for (uint8_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
         info->vs.rt_formats[i] = MTL_PIXEL_FORMAT_INVALID;
      }
      for (uint8_t i = 0u; i < state->rp->color_attachment_count; ++i) {
         uint8_t logical_index = kk_get_logical_color_att_index(state, i);
         if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
            continue;
         }
         VkFormat format = state->rp->color_attachment_formats[i];
         info->vs.rt_formats[logical_index] =
            format == VK_FORMAT_UNDEFINED
               ? MTL_PIXEL_FORMAT_INVALID
               : vk_format_to_mtl_pixel_format(format);
      }
      info->vs.d_format =
         has_depth ? vk_format_to_mtl_pixel_format(rp->depth_attachment_format)
                   : MTL_PIXEL_FORMAT_INVALID;
      info->vs.s_format =
         has_stencil
            ? vk_format_to_mtl_pixel_format(rp->stencil_attachment_format)
            : MTL_PIXEL_FORMAT_INVALID;

      info->vs.view_mask = state->mv->view_mask;
   }

   info->vs.has_ds = has_static_depth_stencil_state(state);
   if (info->vs.has_ds)
      kk_gather_ds_info(state->ds, has_depth, has_stencil, info);

   info->vs.has_ms = state->ms != NULL;
   info->vs.sample_count = 1u;
   if (info->vs.has_ms) {
      const struct vk_multisample_state *ms = state->ms;
      info->vs.sample_count = ms->rasterization_samples;
   }

   /* We need to store all other stage sources in the vertex too otherwise we
    * won't be able to create the whole pipeline correctly. */
   struct kk_shader *gs = NULL;
   for (uint32_t i = 1; i < shader_count; ++i) {
      struct kk_shader *s = shaders[i];
      mesa_shader_stage stage = s->info.stage;
      kk_msl_copy(&vs->msl_data[stage], &s->msl_data[stage]);

      info->vs.additional_stages_bits |= BITFIELD_BIT(stage);

      if (s->info.stage == MESA_SHADER_TESS_CTRL)
         info->vs.tess_local_thread_size = s->info.tess.tcs_output_patch_size;

      if (s->info.stage == MESA_SHADER_GEOMETRY) {
         kk_msl_copy(&vs->gs_main, &s->gs_main);
         gs = s;
      }
   }

   uint8_t topology = state->ia->primitive_topology;
   if (info->vs.additional_stages_bits & BITFIELD_BIT(MESA_SHADER_TESS_CTRL)) {
      /* TODO_KOSMICKRISP Hackity hack */
      struct kk_shader *tesc = shaders[1];
      struct kk_shader *tese = shaders[2];

      struct kk_tess_info info =
         kk_tess_info_merge(tese->info.tess.info, tesc->info.tess.info);

      /* Determine primitive based on the merged state */
      if (info.points) {
         topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      } else if (info.mode == TESS_PRIMITIVE_ISOLINES) {
         topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      } else {
         topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      }
   }

   if (gs) {
      /* Only the topology class matters here */
      enum mesa_prim prim = u_reduced_prim(gs->info.gs.mode);
      if (prim == MESA_PRIM_POINTS)
         topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      else if (prim == MESA_PRIM_LINES)
         topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      else
         topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   }

   info->vs.topology =
      vk_primitive_topology_to_mtl_primitive_topology_class(topology);
}

static VkResult
kk_new_function(struct kk_device *device, const struct msl_compile_data *data,
                mtl_library **lib_out, mtl_function_descriptor **fn_out)
{
   struct kk_physical_device *pdev = kk_device_physical(device);

   mtl_library *library = mtl_new_library(
      device->mtl_compiler_handle, data->code, pdev->info.msl_version,
      MTL_MATH_MODE_FAST, MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST);
   if (library == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   *lib_out = library;
   *fn_out =
      mtl_new_library_function_descriptor(library, data->entrypoint_name);
   return VK_SUCCESS;
}

static bool
kk_msl_native_primitive_id(const struct msl_compile_data *data)
{
   return data->code && strstr(data->code, "[[primitive_id]]") != NULL;
}

static VkResult
kk_build_prerender(struct kk_device *device, struct kk_shader *vs,
                   const struct msl_compile_data **rast_out)
{
   VkResult result = VK_SUCCESS;
   struct kk_pipeline_handles *pipe = &vs->pipeline;
   mesa_shader_stage vs_stage = MESA_SHADER_VERTEX;

   /* When tessellation or geometry shaders are present, the pair that will be
    * used for the Metal render pipeline will be the fragment shader and the
    * previous stage. This means that any shader before that needs to be a
    * compute pipeline to be launched before the render pipeline. */
   uint32_t stages_bits =
      vs->info.vs.additional_stages_bits & ~BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   pipe->gfx.pre_render_count = util_bitcount(stages_bits);
   for (uint32_t i = 0u; i < pipe->gfx.pre_render_count; ++i) {
      uint32_t local_thread_size = vs_stage == MESA_SHADER_TESS_CTRL
                                      ? vs->info.vs.tess_local_thread_size
                                      : KK_POLY_WG_SIZE;
      result = kk_compile_compute_pipeline(device, &vs->msl_data[vs_stage],
                                           local_thread_size,
                                           &pipe->gfx.pre_render[i]);

      if (result != VK_SUCCESS)
         return VK_ERROR_INVALID_SHADER_NV;
      vs_stage = u_bit_scan(&stages_bits);
   }

   /* The GS compute pass is the last pre-render pipeline, its rasterization VS
    * pairs with the FS. */
   if (vs->info.vs.additional_stages_bits &
       BITFIELD_BIT(MESA_SHADER_GEOMETRY)) {
      result = kk_compile_compute_pipeline(
         device, &vs->gs_main, KK_POLY_WG_SIZE,
         &pipe->gfx.pre_render[pipe->gfx.pre_render_count++]);
      if (result != VK_SUCCESS)
         return VK_ERROR_INVALID_SHADER_NV;
   }

   *rast_out = &vs->msl_data[vs_stage];
   return VK_SUCCESS;
}

static VkResult
kk_compile_graphics_pipeline(struct kk_device *device, struct kk_shader *vs)
{
   struct kk_pipeline_handles *pipe = &vs->pipeline;

   const struct msl_compile_data *vs_data = NULL;
   VkResult result = kk_build_prerender(device, vs, &vs_data);
   if (result != VK_SUCCESS)
      return result;

   mtl_library *vertex_library = NULL, *fragment_library = NULL;
   mtl_function_descriptor *vertex_function = NULL, *fragment_function = NULL;
   result =
      kk_new_function(device, vs_data, &vertex_library, &vertex_function);
   if (result != VK_SUCCESS)
      return result;

   const struct msl_compile_data *fs_data = &vs->msl_data[MESA_SHADER_FRAGMENT];
   result =
      kk_new_function(device, fs_data, &fragment_library, &fragment_function);
   if (result != VK_SUCCESS)
      goto destroy_vertex;

   if (vs->info.vs.has_ds)
      pipe->gfx.ds_handle = kk_compile_ds_state(device, &vs->info);

   if (vs->info.vs.vi_prolog) {
      mtl_render_pipeline_descriptor *pipeline_descriptor =
         mtl_new_render_pipeline_descriptor();
      mtl_render_pipeline_descriptor_set_vertex_shader(pipeline_descriptor,
                                                       vertex_function);
      mtl_render_pipeline_descriptor_set_fragment_shader(pipeline_descriptor,
                                                         fragment_function);
      mtl_render_pipeline_descriptor_set_input_primitive_topology(
         pipeline_descriptor, vs->info.vs.topology);
      for (uint8_t i = 0; i < MAX_DRAW_BUFFERS; ++i) {
         if (vs->info.vs.rt_formats[i] != MTL_PIXEL_FORMAT_INVALID)
            mtl_render_pipeline_descriptor_set_color_attachment_format(
               pipeline_descriptor, i, vs->info.vs.rt_formats[i]);
      }
      if (vs->info.vs.view_mask) {
         mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
            pipeline_descriptor, util_bitcount(vs->info.vs.view_mask));
      }
      if (vs->info.vs.has_ms) {
         mtl_render_pipeline_descriptor_set_raster_sample_count(
            pipeline_descriptor, vs->info.vs.sample_count);
      }

      /* The vertex function calls prolog functions that only exist once the
       * vertex input layout is known. Render pipelines are created at draw
       * time from this descriptor. */
      result = kk_vi_prologs_create(device, vs, pipeline_descriptor);
      mtl_release(pipeline_descriptor);
   } else {
      struct kk_pso_key key;
      kk_pso_key_init(&key);
      _mesa_blake3_compute(vs_data->code, strlen(vs_data->code), key.rast);
      _mesa_blake3_compute(fs_data->code, strlen(fs_data->code), key.fs);
      key.topology_class = vs->info.vs.topology;
      for (uint8_t i = 0; i < MAX_DRAW_BUFFERS; ++i)
         key.rt_formats[i] = vs->info.vs.rt_formats[i];
      if (vs->info.vs.view_mask)
         key.amplification = util_bitcount(vs->info.vs.view_mask);
      if (vs->info.vs.has_ms)
         key.sample_count = vs->info.vs.sample_count;

      struct kk_pso_request request = {
         .native_primitive_id = strstr(fs_data->code, "[[primitive_id]]") != NULL,
      };
      pipe->gfx.render = kk_pso_cache_acquire(
         device, &key, vertex_function, fragment_function, &request);
      if (pipe->gfx.render == NULL)
         result = VK_ERROR_INVALID_SHADER_NV;
   }
   mtl_release(fragment_function);
   mtl_release(fragment_library);
destroy_vertex:
   mtl_release(vertex_function);
   mtl_release(vertex_library);

   return result;
}

static VkResult
kk_init_fast_prerast(struct kk_device *device, struct kk_shader *vs)
{
   const struct msl_compile_data *rast = NULL;
   VkResult result = kk_build_prerender(device, vs, &rast);
   if (result != VK_SUCCESS)
      return result;

   result = kk_new_function(device, rast, &vs->fast.lib, &vs->fast.fn);
   if (result != VK_SUCCESS)
      return result;

   _mesa_blake3_compute(rast->code, strlen(rast->code), vs->fast.hash);

   if (vs->info.vs.vi_prolog)
      return kk_vi_prologs_create_separate(device, vs);

   return VK_SUCCESS;
}

const struct kk_fs_variant *
kk_shader_get_rast(struct kk_device *dev, struct kk_shader *vs, bool points)
{
   if (!points || !vs->info.rast_point_variant)
      return &vs->fast;

   const struct kk_fs_variant *rast = &vs->fast_points;
   mtx_lock(&vs->variants_lock);
   if (vs->fast_points.fn == NULL) {
      if (!vs->msl_points.code) {
         nir_shader *nir =
            kk_shader_nir_load(&vs->rast_point_nir, &kk_nir_options);
         if (!nir || nir->info.stage != MESA_SHADER_VERTEX) {
            ralloc_free(nir);
            mtx_unlock(&vs->variants_lock);
            return NULL;
         }
         kk_compile_msl(kk_device_physical(dev), nir, NULL, true, NULL,
                        &vs->msl_points, NULL, false);
      }

      VkResult result = kk_new_function(dev, &vs->msl_points,
                                        &vs->fast_points.lib,
                                        &vs->fast_points.fn);
      if (result == VK_SUCCESS) {
         _mesa_blake3_compute(vs->msl_points.code, strlen(vs->msl_points.code),
                              vs->fast_points.hash);
      } else {
         rast = NULL;
      }
   }
   mtx_unlock(&vs->variants_lock);

   return rast;
}

bool
kk_shader_rast_ready(struct kk_shader *vs, bool points)
{
   if (!points || !vs->info.rast_point_variant)
      return true;
   mtx_lock(&vs->variants_lock);
   bool ready = vs->fast_points.fn != NULL;
   mtx_unlock(&vs->variants_lock);
   return ready;
}

static uint32_t
kk_fs_link_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct kk_fs_link_key));
}

static bool
kk_fs_link_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct kk_fs_link_key)) == 0;
}

static VkResult
kk_init_fast_fs(struct kk_device *device, struct kk_shader *fs)
{
   const struct msl_compile_data *data = &fs->msl_data[MESA_SHADER_FRAGMENT];
   VkResult result = kk_new_function(device, data, &fs->fast.lib, &fs->fast.fn);
   if (result != VK_SUCCESS)
      return result;

   _mesa_blake3_compute(data->code, strlen(data->code), fs->fast.hash);
   fs->fast.native_primitive_id = kk_msl_native_primitive_id(data);

   fs->variants =
      _mesa_hash_table_create(NULL, kk_fs_link_key_hash, kk_fs_link_key_equal);
   return fs->variants ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
}

static VkResult
kk_init_partition(struct kk_device *device, struct kk_shader **shaders,
                  uint32_t shader_count)
{
   if (shaders[0]->info.stage == MESA_SHADER_FRAGMENT)
      return kk_init_fast_fs(device, shaders[0]);

   struct kk_shader *vs = shaders[0];
   for (uint32_t i = 1u; i < shader_count; ++i) {
      struct kk_shader *s = shaders[i];
      mesa_shader_stage stage = s->info.stage;
      kk_msl_copy(&vs->msl_data[stage], &s->msl_data[stage]);
      vs->info.vs.additional_stages_bits |= BITFIELD_BIT(stage);

      if (stage == MESA_SHADER_TESS_CTRL)
         vs->info.vs.tess_local_thread_size =
            s->info.tess.tcs_output_patch_size;

      if (stage == MESA_SHADER_GEOMETRY)
         kk_msl_copy(&vs->gs_main, &s->gs_main);
   }

   struct kk_shader *last = shaders[shader_count - 1u];
   vs->info.rast_outputs_written = last->info.rast_outputs_written;
   vs->info.rast_num_cull_distances = last->info.num_cull_distances;
   vs->info.rast_primitive_id_slot = last->info.rast_primitive_id_slot;

   return kk_init_fast_prerast(device, vs);
}

static bool
move_primitive_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const unsigned *slot = data;

   /* Metal requires the vertex output and fragment input types to match */
   if (intr->intrinsic == nir_intrinsic_load_primitive_id &&
       b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *id = nir_load_input(b, 1, 32, nir_imm_int(b, 0),
                                   .dest_type = nir_type_uint32,
                                   .io_semantics.location = *slot,
                                   .io_semantics.num_slots = 1);
      nir_def_replace(&intr->def, id);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_PRIMITIVE_ID)
      return false;

   sem.location = *slot;
   nir_intrinsic_set_io_semantics(intr, sem);
   nir_intrinsic_set_src_type(intr, nir_type_uint32);
   return true;
}

/* Metal's primitive_id attribute numbers the primitives the GS rasterization
 * pass draws, not the value the GS writes. Pass that value as a flat varying
 * in a slot neither shader uses instead. */
static void
kk_forward_gs_primitive_id(nir_shader *gs, nir_shader *fs)
{
   assert(gs->info.io_lowered && fs->info.io_lowered);

   uint64_t used = gs->info.outputs_written | fs->info.inputs_read;
   unsigned slot = VARYING_SLOT_VAR31;
   while (slot >= VARYING_SLOT_VAR0 && (used & BITFIELD64_BIT(slot)))
      --slot;

   if (!(gs->info.outputs_written & VARYING_BIT_PRIMITIVE_ID) ||
       slot < VARYING_SLOT_VAR0)
      return;

   /* Makes progress only if the FS reads the primitive ID */
   if (!nir_shader_intrinsics_pass(fs, move_primitive_id,
                                   nir_metadata_control_flow, &slot))
      return;

   nir_shader_intrinsics_pass(gs, move_primitive_id, nir_metadata_all, &slot);

   BITSET_CLEAR(fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
   fs->info.inputs_read |= BITFIELD64_BIT(slot);
   gs->info.outputs_written &= ~VARYING_BIT_PRIMITIVE_ID;
   gs->info.outputs_written |= BITFIELD64_BIT(slot);
}

static uint8_t
kk_partition_gs_primitive_id(nir_shader *gs)
{
   uint64_t written = gs->info.outputs_written;
   if (!(written & VARYING_BIT_PRIMITIVE_ID))
      return 0u;

   unsigned slot = VARYING_SLOT_VAR31;
   while (slot >= VARYING_SLOT_VAR0 && (written & BITFIELD64_BIT(slot)))
      --slot;
   if (slot < VARYING_SLOT_VAR0)
      return 0u;

   nir_shader_intrinsics_pass(gs, move_primitive_id, nir_metadata_all, &slot);
   nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
   return slot;
}

static nir_def *
build_patch_id(nir_builder *b)
{
   return nir_load_per_vertex_input(
      b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, 0),
      .dest_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_PRIMITIVE_ID,
      .io_semantics.num_slots = 1);
}

static bool
load_patch_id(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_primitive_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, build_patch_id(b));
   return true;
}

static void
kk_store_tes_primitive_id(nir_shader *tes)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(tes);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_store_output(&b, nir_load_primitive_id(&b), nir_imm_int(&b, 0),
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_PRIMITIVE_ID,
                    .io_semantics.num_slots = 1);
   nir_progress(true, impl, nir_metadata_control_flow);
   nir_shader_gather_info(tes, impl);
}

/* After tessellation, the GS primitive ID is the patch index the tessellation
 * shaders read, but poly numbers the tessellated primitives. Pass the TES
 * primitive ID to the GS as an input. */
static void
kk_forward_tes_primitive_id(nir_shader *tes, nir_shader *gs)
{
   if (!nir_shader_intrinsics_pass(gs, load_patch_id, nir_metadata_control_flow,
                                   NULL))
      return;

   kk_store_tes_primitive_id(tes);
   nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
}

static bool
load_forwarded_patch_id(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_primitive_id)
      return false;

   STATIC_ASSERT(VARYING_SLOT_PRIMITIVE_ID < 32);

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *vp = nir_load_vertex_param_buffer_poly(b);
   nir_def *outputs = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, vp, offsetof(struct poly_vertex_params, outputs)),
      .align_mul = 4);
   nir_def *forwarded = nir_test_mask(b, outputs, VARYING_BIT_PRIMITIVE_ID);
   nir_push_if(b, forwarded);
   nir_def *patch_id = build_patch_id(b);
   nir_pop_if(b, NULL);
   nir_def *id = nir_if_phi(b, patch_id, &intr->def);
   nir_foreach_use_safe(src, &intr->def) {
      if (nir_src_is_if(src) || nir_src_use_instr(src) != nir_def_instr(id))
         nir_src_rewrite(src, id);
   }
   return true;
}

static VkResult
kk_so_init(struct kk_device *dev, struct kk_shader *shader)
{
   VkResult result = VK_SUCCESS;
   mesa_shader_stage stage = shader->info.stage;
   struct msl_compile_data *data = &shader->msl_data[stage];

   switch (stage) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_TESS_EVAL:
      if (shader->info.so_emu) {
         result = kk_compile_compute_pipeline(
            dev, shader->info.so_hw ? &shader->msl_emu : data, KK_POLY_WG_SIZE,
            &shader->so_cs);
         if (result != VK_SUCCESS)
            return result;
      }
      if (shader->info.so_hw) {
         result =
            kk_new_function(dev, data, &shader->fast.lib, &shader->fast.fn);
         if (result != VK_SUCCESS)
            return result;
         _mesa_blake3_compute(data->code, strlen(data->code),
                              shader->fast.hash);
         if (stage == MESA_SHADER_VERTEX && shader->info.vs.vi_prolog)
            result = kk_vi_prologs_create_separate(dev, shader);
      }
      return result;
   case MESA_SHADER_TESS_CTRL:
      return kk_compile_compute_pipeline(
         dev, data, shader->info.tess.tcs_output_patch_size, &shader->so_cs);
   case MESA_SHADER_GEOMETRY:
      result = kk_compile_compute_pipeline(dev, &shader->gs_main,
                                           KK_POLY_WG_SIZE, &shader->so_cs);
      if (result != VK_SUCCESS)
         return result;
      result = kk_new_function(dev, data, &shader->fast.lib, &shader->fast.fn);
      if (result == VK_SUCCESS)
         _mesa_blake3_compute(data->code, strlen(data->code),
                              shader->fast.hash);
      return result;
   case MESA_SHADER_FRAGMENT:
      return kk_init_fast_fs(dev, shader);
   default:
      UNREACHABLE("Unsupported shader object stage");
   }
}

static VkResult
kk_compile_so_variant(struct kk_device *dev,
                      const struct vk_shader_compile_info *info,
                      nir_shader *nir, bool emulated,
                      enum kk_feature_key features,
                      const VkAllocationCallbacks *pAllocator,
                      struct kk_shader **shader_out)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);
   const struct vk_graphics_pipeline_state *state = &kk_unknown_state;
   mesa_shader_stage stage = nir->info.stage;

   bool tex_ia = false;
   msl_preprocess_nir_workarounds(nir, pdev->settings.disabled_workarounds);
   kk_lower_nir(dev, nir, emulated, true, info->robustness,
                info->set_layout_count, info->set_layouts, state, features,
                &tex_ia);

   uint8_t primitive_id_slot = 0u;
   if (stage == MESA_SHADER_GEOMETRY)
      primitive_id_slot = kk_partition_gs_primitive_id(nir);

   nir_opt_varyings_bulk(&nir, 1u, true, UINT32_MAX, UINT32_MAX, nir_opts,
                         NULL);

   if (emulated && stage == MESA_SHADER_TESS_EVAL) {
      kk_store_tes_primitive_id(nir);
   } else if (stage == MESA_SHADER_GEOMETRY &&
              nir_shader_intrinsics_pass(nir, load_forwarded_patch_id,
                                         nir_metadata_none, NULL)) {
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   }

   if (stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_TESS_EVAL) {
      if (!emulated)
         nir->info.next_stage = MESA_SHADER_FRAGMENT;
      else if (stage == MESA_SHADER_VERTEX &&
               (info->next_stage_mask &
                VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT))
         nir->info.next_stage = MESA_SHADER_TESS_CTRL;
      else
         nir->info.next_stage = MESA_SHADER_GEOMETRY;
   }

   bool force_wa19 =
      emulated && (info->next_stage_mask & VK_SHADER_STAGE_GEOMETRY_BIT);
   bool apply_wa19 =
      !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19)) &&
      (stage == MESA_SHADER_GEOMETRY || force_wa19);

   VkResult result = kk_compile_shader(dev, nir, NULL, true, info->robustness,
                                       state, pAllocator, shader_out,
                                       apply_wa19, force_wa19);
   if (result != VK_SUCCESS)
      return result;

   (*shader_out)->info.rast_primitive_id_slot = primitive_id_slot;
   (*shader_out)->info.shader_object = true;
   if (stage == MESA_SHADER_FRAGMENT)
      (*shader_out)->info.fs.tex_input_attachment = tex_ia;
   return VK_SUCCESS;
}

static VkResult
kk_compile_shader_object(struct kk_device *dev,
                         const struct vk_shader_compile_info *info,
                         enum kk_feature_key features,
                         const VkAllocationCallbacks *pAllocator,
                         struct vk_shader **shader_out)
{
   nir_shader *nir = info->nir;
   mesa_shader_stage stage = nir->info.stage;
   VkShaderStageFlags emu_stages =
      stage == MESA_SHADER_VERTEX
         ? VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
              VK_SHADER_STAGE_GEOMETRY_BIT
      : stage == MESA_SHADER_TESS_EVAL ? VK_SHADER_STAGE_GEOMETRY_BIT
                                       : 0;
   bool emu = info->next_stage_mask & emu_stages;
   bool hw = emu_stages &&
             (!emu || (info->next_stage_mask & VK_SHADER_STAGE_FRAGMENT_BIT));

   nir_shader *emu_nir = NULL;
   if (emu && hw)
      emu_nir = nir_shader_clone(NULL, nir);
   else if (emu)
      emu_nir = nir, nir = NULL;

   struct kk_shader *shader = NULL, *emu_shader = NULL;
   VkResult result = VK_SUCCESS;
   if (nir) {
      result = kk_compile_so_variant(dev, info, nir, false, features,
                                     pAllocator, &shader);
      if (result != VK_SUCCESS) {
         ralloc_free(emu_nir);
         return result;
      }
   }

   if (emu_nir) {
      result = kk_compile_so_variant(dev, info, emu_nir, true, features,
                                     pAllocator, &emu_shader);
      if (result != VK_SUCCESS) {
         if (shader)
            kk_shader_destroy(&dev->vk, shader, pAllocator);
         return result;
      }
   }

   if (shader && emu_shader) {
      shader->msl_emu = emu_shader->msl_data[stage];
      memset(&emu_shader->msl_data[stage], 0, sizeof(struct msl_compile_data));
      shader->info.outputs_written = emu_shader->info.outputs_written;
      shader->info.uses_per_draw_data |= emu_shader->info.uses_per_draw_data;
      kk_shader_destroy(&dev->vk, emu_shader, pAllocator);
   } else if (emu_shader) {
      shader = emu_shader;
   }

   shader->info.so_hw = hw;
   shader->info.so_emu = emu;

   result = kk_so_init(dev, shader);
   if (result != VK_SUCCESS) {
      kk_shader_destroy(&dev->vk, shader, pAllocator);
      return result;
   }

   *shader_out = &shader->vk;
   return VK_SUCCESS;
}

static VkResult
kk_compile_shaders(struct vk_device *device, uint32_t shader_count,
                   struct vk_shader_compile_info *infos,
                   const struct vk_graphics_pipeline_state *state,
                   const struct vk_features *enabled_features,
                   const VkAllocationCallbacks *pAllocator,
                   struct vk_shader **shaders_out)
{
   VkResult result = VK_SUCCESS;
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   if (enabled_features == NULL)
      enabled_features = &device->enabled_features;
   enum kk_feature_key features = kk_make_feature_key(enabled_features, pdev);

   if (state == NULL && infos[0].stage != MESA_SHADER_COMPUTE) {
      for (uint32_t i = 0u; i < shader_count; ++i) {
         result = kk_compile_shader_object(dev, &infos[i], features,
                                           pAllocator, &shaders_out[i]);
         if (result != VK_SUCCESS) {
            for (uint32_t j = 0u; j < i; ++j)
               vk_shader_destroy(device, shaders_out[j], pAllocator);
            for (uint32_t j = i + 1u; j < shader_count; ++j)
               ralloc_free(infos[j].nir);
            memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
            return result;
         }
      }
      return VK_SUCCESS;
   }

   bool has_fs = infos[shader_count - 1u].stage == MESA_SHADER_FRAGMENT;
   bool partition = state && !(has_fs && shader_count > 1u);

   if (state && has_fs && shader_count > 1u &&
       (KK_DEBUG(PARTITION) || kk_state_needs_link(state))) {
      result = kk_compile_shaders(device, shader_count - 1u, infos, state,
                                  enabled_features, pAllocator, shaders_out);
      if (result != VK_SUCCESS)
         return result;

      result = kk_compile_shaders(device, 1u, &infos[shader_count - 1u], state,
                                  enabled_features, pAllocator,
                                  &shaders_out[shader_count - 1u]);
      if (result != VK_SUCCESS) {
         for (uint32_t i = 0u; i < shader_count - 1u; ++i)
            vk_shader_destroy(device, shaders_out[i], pAllocator);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
      }
      return result;
   }

   nir_shader *nir_shaders[shader_count];
   struct kk_shader *shaders[shader_count];
   bool tex_ia[shader_count];
   memset(tex_ia, 0, sizeof(tex_ia));

   /* Lower shaders, notably lowering IO. This is a prerequisite for intershader
    * optimization. */
   const struct vk_pipeline_robustness_state *vertex_robustness = &rs_none;
   for (uint32_t i = 0u; i < shader_count; ++i) {
      const struct vk_shader_compile_info *info = &infos[i];
      nir_shader *nir = info->nir;

      /* Stages before the tessellator or a GS run as compute */
      bool emulated_stage =
         info->next_stage_mask & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                  VK_SHADER_STAGE_GEOMETRY_BIT);

      msl_preprocess_nir_workarounds(nir, pdev->settings.disabled_workarounds);
      kk_lower_nir(dev, nir, emulated_stage, partition, info->robustness,
                   info->set_layout_count, info->set_layouts, state, features,
                   &tex_ia[i]);

      if (nir->info.stage == MESA_SHADER_VERTEX)
         vertex_robustness = info->robustness;

      nir_shaders[i] = nir;
   }

   /* KK_WORKAROUND_19 */
   bool apply_wa19 = false;
   uint8_t gs_primitive_id_slot = 0u;

   if (partition) {
      uint32_t link_count = has_fs ? 1u : shader_count;
      if (!has_fs &&
          nir_shaders[link_count - 1u]->info.stage == MESA_SHADER_GEOMETRY) {
         gs_primitive_id_slot =
            kk_partition_gs_primitive_id(nir_shaders[link_count - 1u]);
         apply_wa19 =
            !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19));
      }

      nir_opt_varyings_bulk(nir_shaders, link_count, true, UINT32_MAX,
                            UINT32_MAX, nir_opts, NULL);
      nir_opt_varyings_bulk(nir_shaders, link_count, true, UINT32_MAX,
                            UINT32_MAX, nir_opts, NULL);

      if (link_count >= 2u &&
          nir_shaders[link_count - 2u]->info.stage == MESA_SHADER_TESS_EVAL &&
          nir_shaders[link_count - 1u]->info.stage == MESA_SHADER_GEOMETRY) {
         kk_forward_tes_primitive_id(nir_shaders[link_count - 2u],
                                     nir_shaders[link_count - 1u]);
      }
   } else {
      /* nir_opt_varyings_bulk removes a GS primitive ID output that the FS does
       * not read as an input. The FS is last and a GS right before it. */
      if (shader_count >= 2u &&
          nir_shaders[shader_count - 2u]->info.stage == MESA_SHADER_GEOMETRY) {
         kk_forward_gs_primitive_id(nir_shaders[shader_count - 2u],
                                    nir_shaders[shader_count - 1u]);
         apply_wa19 =
            !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19));
      }

      nir_opt_varyings_bulk(nir_shaders, shader_count, true, UINT32_MAX,
                            UINT32_MAX, nir_opts, NULL);
      /* Second pass is required because some dEQP-VK.glsl.matrix.sub.dynamic.*
       * would fail otherwise due to vertex outputting vec4 while fragments
       * reading vec3 when in reality only vec3 is needed. */
      nir_opt_varyings_bulk(nir_shaders, shader_count, true, UINT32_MAX,
                            UINT32_MAX, nir_opts, NULL);

      /* After linking, so nir_opt_varyings leaves the new slot alone */
      if (shader_count >= 3u &&
          nir_shaders[shader_count - 3u]->info.stage == MESA_SHADER_TESS_EVAL &&
          nir_shaders[shader_count - 2u]->info.stage == MESA_SHADER_GEOMETRY) {
         kk_forward_tes_primitive_id(nir_shaders[shader_count - 3u],
                                     nir_shaders[shader_count - 2u]);
      }
   }

   for (uint32_t i = 0; i < shader_count; i++) {
      struct kk_shader *prev_stage = i > 0 ? shaders[i - 1] : NULL;
      result = kk_compile_shader(dev, nir_shaders[i], prev_stage, partition,
                                 vertex_robustness, state, pAllocator,
                                 &shaders[i], apply_wa19, false);
      if (result == VK_SUCCESS && shaders[i]->info.stage == MESA_SHADER_FRAGMENT)
         shaders[i]->info.fs.tex_input_attachment = tex_ia[i];

      if (result != VK_SUCCESS) {
         /* Clean up all the shaders before this point */
         for (uint32_t j = 0; j < i; j++)
            kk_shader_destroy(&dev->vk, shaders[j], pAllocator);

         /* Clean up all the NIR after this point */
         for (uint32_t j = i + 1; j < shader_count; j++)
            ralloc_free(nir_shaders[j]);

         /* Memset the output array */
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));

         return result;
      }

      if (shaders[i]->info.stage == MESA_SHADER_GEOMETRY)
         shaders[i]->info.rast_primitive_id_slot = gs_primitive_id_slot;
   }

   if (shaders[0]->vk.stage == MESA_SHADER_COMPUTE) {
      struct kk_shader *s = shaders[0];
      uint32_t local_size_threads = s->info.cs.local_size.x *
                                    s->info.cs.local_size.y *
                                    s->info.cs.local_size.z;
      result =
         kk_compile_compute_pipeline(dev, &s->msl_data[MESA_SHADER_COMPUTE],
                                     local_size_threads, &s->pipeline.cs);
   } else if (partition) {
      result = kk_init_partition(dev, shaders, shader_count);
   } else {
      gather_graphics_pipeline_create_info(state, shaders, shader_count);
      result = kk_compile_graphics_pipeline(dev, shaders[0]);
   }

   if (result != VK_SUCCESS) {
      for (uint32_t i = 0; i < shader_count; i++) {
         kk_shader_destroy(&dev->vk, shaders[i], pAllocator);
      }

      /* Memset the output array */
      memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
   } else {
      memcpy(shaders_out, shaders, shader_count * sizeof(*shaders_out));
   }

   return result;
}

/* A GS and the VS holding its pipeline also carry the GS compute pass. */
static bool
kk_has_gs_main(const struct kk_shader_info *info)
{
   return info->stage == MESA_SHADER_GEOMETRY ||
          (info->stage == MESA_SHADER_VERTEX &&
           (info->vs.additional_stages_bits &
            BITFIELD_BIT(MESA_SHADER_GEOMETRY)));
}

static void
kk_msl_serialize(const struct msl_compile_data *data, struct blob *blob)
{
   uint32_t entrypoint_length = strlen(data->entrypoint_name) + 1;
   uint32_t code_length = strlen(data->code) + 1;
   blob_write_uint32(blob, entrypoint_length);
   blob_write_uint32(blob, code_length);
   blob_write_bytes(blob, data->entrypoint_name, entrypoint_length);
   blob_write_bytes(blob, data->code, code_length);
}

static bool
kk_shader_serialize(struct vk_device *vk_dev, const struct vk_shader *vk_shader,
                    struct blob *blob)
{
   struct kk_shader *shader = container_of(vk_shader, struct kk_shader, vk);

   blob_write_uint32(blob, KK_SHADER_BINARY_MAGIC);
   blob_write_uint32(blob, KK_SHADER_BINARY_VERSION);
   blob_write_bytes(blob, &shader->info, sizeof(shader->info));
   kk_msl_serialize(&shader->msl_data[shader->info.stage], blob);
   if (shader->info.stage == MESA_SHADER_VERTEX) {
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits) {
         kk_msl_serialize(&shader->msl_data[stage], blob);
      }
   }
   if (kk_has_gs_main(&shader->info))
      kk_msl_serialize(&shader->gs_main, blob);

   if (shader->info.rast_point_variant)
      kk_shader_nir_write(blob, &shader->rast_point_nir);

   if (shader->info.so_hw && shader->info.so_emu)
      kk_msl_serialize(&shader->msl_emu, blob);

   if (shader->info.partial && shader->info.stage == MESA_SHADER_FRAGMENT)
      kk_shader_nir_write(blob, &shader->fs_nir);

   return !blob->out_of_memory;
}

static VkResult
kk_msl_deserialize(struct blob_reader *blob, struct msl_compile_data *data)
{
   const uint32_t entrypoint_length = blob_read_uint32(blob);
   const uint32_t code_length = blob_read_uint32(blob);
   /* Check lengths before handing strings to the Metal compiler. */
   size_t remaining = blob->end - blob->current;
   if (blob->overrun || entrypoint_length == 0 || code_length == 0 ||
       entrypoint_length > remaining ||
       code_length > remaining - entrypoint_length)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   data->entrypoint_name = ralloc_array(NULL, char, entrypoint_length);
   if (data->entrypoint_name == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   data->code = ralloc_array(NULL, char, code_length);
   if (data->code == NULL) {
      ralloc_free(data->entrypoint_name);
      data->entrypoint_name = NULL;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   blob_copy_bytes(blob, (void *)data->entrypoint_name, entrypoint_length);
   blob_copy_bytes(blob, (void *)data->code, code_length);

   if (blob->overrun || data->entrypoint_name[entrypoint_length - 1] != '\0' ||
       data->code[code_length - 1] != '\0' ||
       strlen(data->entrypoint_name) != entrypoint_length - 1 ||
       strlen(data->code) != code_length - 1)
      return VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;

   return VK_SUCCESS;
}

static VkResult
kk_deserialize_shader(struct vk_device *vk_dev, struct blob_reader *blob,
                      uint32_t binary_version,
                      const VkAllocationCallbacks *pAllocator,
                      struct vk_shader **shader_out)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);

   uint32_t magic = blob_read_uint32(blob);
   uint32_t version = blob_read_uint32(blob);
   if (blob->overrun || binary_version != KK_SHADER_BINARY_VERSION ||
       magic != KK_SHADER_BINARY_MAGIC || version != KK_SHADER_BINARY_VERSION)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   struct kk_shader_info info;
   blob_copy_bytes(blob, &info, sizeof(info));
   const uint32_t graphics_stages =
      BITFIELD_BIT(MESA_SHADER_TESS_CTRL) |
      BITFIELD_BIT(MESA_SHADER_TESS_EVAL) |
      BITFIELD_BIT(MESA_SHADER_GEOMETRY) |
      BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   if (blob->overrun || (unsigned)info.stage > MESA_SHADER_COMPUTE ||
       (info.stage == MESA_SHADER_VERTEX &&
        (info.vs.additional_stages_bits & ~graphics_stages)))
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   bool so_split =
      info.stage == MESA_SHADER_VERTEX || info.stage == MESA_SHADER_TESS_EVAL;
   if ((info.shader_object &&
        (info.stage == MESA_SHADER_COMPUTE || !info.partial ||
         (so_split && !info.so_hw && !info.so_emu))) ||
       ((info.so_hw || info.so_emu) && (!so_split || !info.shader_object)))
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   struct kk_shader *shader = vk_shader_zalloc(
      &dev->vk, &kk_shader_ops, info.stage, pAllocator, sizeof(*shader));
   if (shader == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   mtx_init(&shader->variants_lock, mtx_plain);

   shader->info = info;
   VkResult result = kk_msl_deserialize(blob, &shader->msl_data[info.stage]);
   if (result != VK_SUCCESS)
      goto fail;

   if (shader->info.stage == MESA_SHADER_VERTEX) {
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits) {
         result = kk_msl_deserialize(blob, &shader->msl_data[stage]);
         if (result != VK_SUCCESS)
            goto fail;
      }
   }

   if (kk_has_gs_main(&info)) {
      result = kk_msl_deserialize(blob, &shader->gs_main);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (info.rast_point_variant) {
      result = kk_shader_nir_read(blob, &shader->rast_point_nir);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (info.so_hw && info.so_emu) {
      result = kk_msl_deserialize(blob, &shader->msl_emu);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (info.partial && info.stage == MESA_SHADER_FRAGMENT) {
      result = kk_shader_nir_read(blob, &shader->fs_nir);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (info.stage == MESA_SHADER_COMPUTE) {
      uint32_t local_size_threads = shader->info.cs.local_size.x *
                                    shader->info.cs.local_size.y *
                                    shader->info.cs.local_size.z;
      result = kk_compile_compute_pipeline(
         dev, &shader->msl_data[MESA_SHADER_COMPUTE], local_size_threads,
         &shader->pipeline.cs);
   } else if (info.shader_object) {
      result = kk_so_init(dev, shader);
   } else if (info.partial && info.stage == MESA_SHADER_VERTEX) {
      result = kk_init_fast_prerast(dev, shader);
   } else if (info.partial && info.stage == MESA_SHADER_FRAGMENT) {
      result = kk_init_fast_fs(dev, shader);
   } else if (info.stage == MESA_SHADER_VERTEX) {
      result = kk_compile_graphics_pipeline(dev, shader);
   }

   if (result != VK_SUCCESS)
      goto fail;

   *shader_out = &shader->vk;

   return VK_SUCCESS;

fail:
   kk_shader_destroy(&dev->vk, shader, pAllocator);
   return vk_error(dev, result);
}

static bool
zero_missing_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;

   unsigned idx = nir_src_as_uint(
      intr->src[intr->intrinsic == nir_intrinsic_load_interpolated_input
                   ? 1u
                   : 0u]);
   const uint64_t *missing = data;
   nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   if (!(*missing & BITFIELD64_BIT(io.location + idx)))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components,
                                            intr->def.bit_size));
   return true;
}

static VkResult
kk_compile_fs_variant(struct kk_device *dev, struct kk_shader *fs,
                      const struct kk_fs_link_key *key,
                      struct kk_fs_variant *variant)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct disk_cache *cache =
      dev->vk.disable_internal_cache ? NULL : pdev->vk.disk_cache;
   cache_key disk_key;
   if (cache) {
      struct mesa_blake3 hash;
      _mesa_blake3_init(&hash);
      _mesa_blake3_update(&hash, fs->fs_nir.data, fs->fs_nir.size);
      _mesa_blake3_update(&hash, key, sizeof(*key));
      blake3_hash digest;
      _mesa_blake3_final(&hash, digest);
      disk_cache_compute_key(cache, digest, sizeof(digest), disk_key);
      size_t size;
      void *cached = disk_cache_get(cache, disk_key, &size);
      if (cached) {
         struct blob_reader blob;
         blob_reader_init(&blob, cached, size);
         struct msl_compile_data data = {0};
         VkResult result = kk_msl_deserialize(&blob, &data);
         if (result == VK_SUCCESS && blob.current == blob.end) {
            result = kk_new_function(dev, &data, &variant->lib, &variant->fn);
            if (result == VK_SUCCESS) {
               _mesa_blake3_compute(data.code, strlen(data.code),
                                    variant->hash);
               variant->shader_blend = key->shader_blend;
               variant->native_primitive_id = kk_msl_native_primitive_id(&data);
            }
         } else {
            result = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
         }
         ralloc_free(data.code);
         ralloc_free(data.entrypoint_name);
         free(cached);
         if (result == VK_SUCCESS) {
            if (KK_DEBUG(PSO))
               mesa_logi("FS variant disk cache hit");
            return result;
         }
      }
   }
   if (KK_DEBUG(PSO))
      mesa_logi("FS variant compile");

   nir_shader *nir = kk_shader_nir_load(&fs->fs_nir, &kk_nir_options);
   if (nir == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   if (key->missing_inputs) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, zero_missing_input,
               nir_metadata_control_flow, (void *)&key->missing_inputs);
   }

   if (key->primitive_id_slot) {
      unsigned slot = key->primitive_id_slot;
      if (nir_shader_intrinsics_pass(nir, move_primitive_id,
                                     nir_metadata_control_flow, &slot)) {
         BITSET_CLEAR(nir->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
         nir->info.inputs_read |= BITFIELD64_BIT(slot);
      }
   }

   struct vk_render_pass_state rp = {
      .color_attachment_count = MAX_DRAW_BUFFERS,
      .depth_attachment_format =
         key->remove_depth ? VK_FORMAT_UNDEFINED : VK_FORMAT_D32_SFLOAT,
   };
   memcpy(rp.color_attachment_formats, key->rt_formats,
          sizeof(key->rt_formats));

   struct vk_color_blend_state cb = {
      .logic_op_enable = key->logic_op_enable,
      .logic_op = key->logic_op,
      .attachment_count = MAX_DRAW_BUFFERS,
   };
   memcpy(cb.attachments, key->blend, sizeof(key->blend));

   const struct vk_graphics_pipeline_state state = {
      .rp = &rp,
      .cb = key->shader_blend ? &cb : NULL,
   };

   if (key->alpha_to_coverage || key->alpha_to_one) {
      NIR_PASS(_, nir, msl_nir_lower_multisample_alpha,
               key->alpha_to_coverage, key->alpha_to_one);
   }

   if (state.cb)
      kk_lower_fs_blend(nir, &state);

   enum pipe_format rts[MAX_DRAW_BUFFERS];
   for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i)
      rts[i] = vk_format_to_pipe_format(key->rt_formats[i]);
   NIR_PASS(_, nir, msl_nir_fs_force_output_signedness, rts);

   if (key->remove_depth)
      NIR_PASS(_, nir, msl_nir_fs_remove_depth_write);

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, kk_nir_swizzle_fragment_output,
            nir_metadata_control_flow, (void *)&state);
   NIR_PASS(_, nir, msl_nir_fs_io_types);

   if (key->sample_mask) {
      if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(7)) &&
          !nir->info.fs.early_fragment_tests) {
         nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
         nir_builder b = nir_builder_at(nir_after_impl(entrypoint));

         nir_def *sample_id = nir_load_sample_id(&b);
         nir_def *sample_bit = nir_ishl(&b, nir_imm_int(&b, 1), sample_id);
         nir_def *sample_mask_bit =
            nir_iand(&b, nir_load_sample_mask_in(&b), sample_bit);
         nir_discard_if(&b, nir_ieq_imm(&b, sample_mask_bit, 0u));
      }
      NIR_PASS(_, nir, msl_lower_dynamic_sample_mask);
   }

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, kk_nir_lower_descriptors, &rs_none, 0, NULL);
   msl_nir_lower_clip_cull_distance(nir, key->num_cull_distances);

   struct msl_compile_data data = {0};
   kk_compile_msl(pdev, nir, &state, true, NULL, &data, NULL, false);

   VkResult result = kk_new_function(dev, &data, &variant->lib, &variant->fn);
   if (result == VK_SUCCESS) {
      _mesa_blake3_compute(data.code, strlen(data.code), variant->hash);
      variant->shader_blend = key->shader_blend;
      variant->native_primitive_id = kk_msl_native_primitive_id(&data);
      if (cache) {
         struct blob blob;
         blob_init(&blob);
         kk_msl_serialize(&data, &blob);
         if (!blob.out_of_memory)
            disk_cache_put(cache, disk_key, blob.data, blob.size, NULL);
         blob_finish(&blob);
      }
   }

   ralloc_free(data.code);
   ralloc_free(data.entrypoint_name);
   return result;
}

VkResult
kk_shader_get_fs_variant(struct kk_device *dev, struct kk_shader *fs,
                         const struct kk_fs_link_key *key,
                         const struct kk_fs_variant **variant_out,
                         const struct kk_pso_request *request)
{
   uint32_t hash = kk_fs_link_key_hash(key);
   mtx_lock(&fs->variants_lock);
   struct hash_entry *he =
      _mesa_hash_table_search_pre_hashed(fs->variants, hash, key);
   bool lookup_only = request && request->lookup_only;
   if (lookup_only &&
       (!he || ((struct kk_fs_variant_entry *)he->data)->compiling)) {
      mtx_unlock(&fs->variants_lock);
      return VK_NOT_READY;
   }
   if (he) {
      struct kk_fs_variant_entry *entry = he->data;
      while (entry->compiling)
         cnd_wait(&entry->ready, &fs->variants_lock);
      VkResult result = entry->result;
      mtx_unlock(&fs->variants_lock);
      if (result == VK_SUCCESS)
         *variant_out = &entry->variant;
      return result;
   }

   struct kk_fs_variant_entry *entry =
      rzalloc(fs->variants, struct kk_fs_variant_entry);
   if (!entry) {
      mtx_unlock(&fs->variants_lock);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   entry->key = *key;
   entry->compiling = true;
   if (cnd_init(&entry->ready) != thrd_success) {
      ralloc_free(entry);
      mtx_unlock(&fs->variants_lock);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   if (!_mesa_hash_table_insert_pre_hashed(fs->variants, hash, &entry->key,
                                           entry)) {
      cnd_destroy(&entry->ready);
      ralloc_free(entry);
      mtx_unlock(&fs->variants_lock);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   mtx_unlock(&fs->variants_lock);

   struct kk_fs_variant variant = {0};
   VkResult result = kk_compile_fs_variant(dev, fs, key, &variant);

   mtx_lock(&fs->variants_lock);
   if (result == VK_SUCCESS)
      entry->variant = variant;
   entry->result = result;
   entry->compiling = false;
   cnd_broadcast(&entry->ready);
   mtx_unlock(&fs->variants_lock);

   if (result == VK_SUCCESS)
      *variant_out = &entry->variant;
   return result;
}

struct kk_shader *
kk_device_get_empty_fs(struct kk_device *dev)
{
   struct kk_shader *empty_fs = p_atomic_read(&dev->empty_fs);
   if (empty_fs)
      return empty_fs;

   simple_mtx_lock(&dev->empty_fs_lock);
   if (dev->empty_fs == NULL) {
      struct vk_multiview_state mv = {0};
      struct vk_render_pass_state rp = {0};
      const struct vk_graphics_pipeline_state state = {
         .mv = &mv,
         .rp = &rp,
      };
      nir_shader *nir =
         get_empty_nir(dev, MESA_SHADER_FRAGMENT, &state, 0, true);

      struct kk_shader *fs = NULL;
      if (kk_compile_shader(dev, nir, NULL, true, &rs_none, &state, NULL, &fs,
                            false, false) == VK_SUCCESS) {
         if (kk_init_fast_fs(dev, fs) == VK_SUCCESS)
            p_atomic_set(&dev->empty_fs, fs);
         else
            kk_shader_destroy(&dev->vk, fs, NULL);
      }
   }
   simple_mtx_unlock(&dev->empty_fs_lock);

   return dev->empty_fs;
}

void
kk_device_finish_empty_fs(struct kk_device *dev)
{
   if (dev->empty_fs)
      kk_shader_destroy(&dev->vk, dev->empty_fs, NULL);
   dev->empty_fs = NULL;
}

void
kk_cmd_bind_compute_shader(struct kk_cmd_buffer *cmd, struct kk_shader *shader)
{
   cmd->state.shaders[MESA_SHADER_COMPUTE] = shader;
}

static void
kk_cmd_bind_graphics_shader(struct kk_cmd_buffer *cmd,
                            const mesa_shader_stage stage,
                            struct kk_shader *shader)
{
   cmd->state.shaders[stage] = shader;
   cmd->state.dirty_shaders |= BITFIELD_BIT(stage);
   cmd->state.gfx.dirty |= KK_DIRTY_PSO;

   /* Relevant pipeline data is only stored in vertex shaders */
   if (stage != MESA_SHADER_VERTEX || shader == NULL)
      return;

   bool requires_dynamic_depth_stencil =
      shader->info.partial || shader->pipeline.gfx.ds_handle == NULL;
   if (!cmd->state.gfx.is_depth_stencil_dynamic &&
       requires_dynamic_depth_stencil) {
      struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE);
   }

   if (cmd->state.gfx.is_depth_stencil_dynamic) {
      /* If we are switching from dynamic to static, we need to clean up
       * temporary state. Otherwise, leave the existing dynamic state
       * untouched.
       */
      if (!requires_dynamic_depth_stencil) {
         mtl_release(cmd->state.gfx.depth_stencil_state);
         cmd->state.gfx.depth_stencil_state = shader->pipeline.gfx.ds_handle;
      }
   } else
      cmd->state.gfx.depth_stencil_state = shader->pipeline.gfx.ds_handle;
   cmd->state.gfx.is_depth_stencil_dynamic = requires_dynamic_depth_stencil;
   cmd->state.gfx.dirty |= KK_DIRTY_VB;

   if (!shader->info.partial)
      cmd->state.gfx.pipeline_sample_count = shader->info.vs.sample_count;
}

static void
kk_cmd_bind_shaders(struct vk_command_buffer *cmd_buffer, uint32_t stage_count,
                    const mesa_shader_stage *stages,
                    struct vk_shader **const shaders)
{
   struct kk_cmd_buffer *cmd =
      container_of(cmd_buffer, struct kk_cmd_buffer, vk);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct kk_shader *shader =
         shaders[i] ? container_of(shaders[i], struct kk_shader, vk) : NULL;

      if (stages[i] == MESA_SHADER_COMPUTE || stages[i] == MESA_SHADER_KERNEL)
         kk_cmd_bind_compute_shader(cmd, shader);
      else
         kk_cmd_bind_graphics_shader(cmd, stages[i], shader);
   }
}

static VkResult
kk_shader_get_executable_properties(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);

   return vk_outarray_status(&out);
}

static VkResult
kk_shader_get_executable_statistics(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   /* TODO_KOSMICKRISP */
   return VK_SUCCESS;
}

static VkResult
kk_shader_get_executable_internal_representations(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   /* TODO_KOSMICKRISP */
   return VK_SUCCESS;
}

static void
kk_vk_shader_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                     const VkAllocationCallbacks *pAllocator)
{
   kk_shader_destroy(vk_dev, container_of(vk_shader, struct kk_shader, vk),
                     pAllocator);
}

static const struct vk_shader_ops kk_shader_ops = {
   .destroy = kk_vk_shader_destroy,
   .serialize = kk_shader_serialize,
   .get_executable_properties = kk_shader_get_executable_properties,
   .get_executable_statistics = kk_shader_get_executable_statistics,
   .get_executable_internal_representations =
      kk_shader_get_executable_internal_representations,
};

const struct vk_device_shader_ops kk_device_shader_ops = {
   .get_nir_options = kk_get_nir_options,
   .get_spirv_options = kk_get_spirv_options,
   .preprocess_nir = kk_preprocess_nir,
   .hash_state = kk_hash_graphics_state,
   .compile =
      kk_compile_shaders, /* This will only generate the MSL string we need
                             to use for actual library generation */
   .deserialize = kk_deserialize_shader,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
   .cmd_bind_shaders = kk_cmd_bind_shaders,
};
