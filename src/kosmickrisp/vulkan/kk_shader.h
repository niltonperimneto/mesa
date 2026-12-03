/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_SHADER_H
#define KK_SHADER_H 1

#include "kk_device_memory.h"
#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_format.h"

#include "poly/nir/poly_nir.h"

#include "vk_pipeline_cache.h"

#include "vk_shader.h"

struct kk_cmd_buffer;

struct kk_tess_info {
   enum tess_primitive_mode mode : 8;
   enum gl_tess_spacing spacing  : 8;
   bool points;
   bool ccw;
};
static_assert(sizeof(struct kk_tess_info) == 4, "packed");

static struct kk_tess_info
kk_tess_info_merge(struct kk_tess_info a, struct kk_tess_info b)
{
   static_assert(TESS_PRIMITIVE_UNSPECIFIED == 0, "zero state");
   static_assert(TESS_SPACING_UNSPECIFIED == 0, "zero state");

   /* Just merge by OR'ing the raw bits */
   uint32_t x, y;
   memcpy(&x, &a, sizeof(x));
   memcpy(&y, &b, sizeof(y));

   x |= y;

   struct kk_tess_info out;
   memcpy(&out, &x, sizeof(out));
   return out;
}

struct kk_shader_info {
   mesa_shader_stage stage;
   bool uses_per_draw_data;
   /* Triangles and threads per mesh threadgroup when the last rasterizing
    * stage is a polygon mesh shader (POINT or LINE polygon mode), else 0 */
   uint32_t point_mesh_triangles;
   uint32_t point_mesh_threads;
   /* The pipeline draws POINT or LINE polygon mode through a geometry shader
    * lowered by kk_nir_lower_gs_polygon(), for interfaces too wide for a
    * mesh shader */
   bool polygon_gs;
   /* That geometry shader is the driver's own passthrough, which no shader
    * binding carries: draws take its info from here */
   bool internal_gs;
   struct poly_gs_info internal_gs_info;

   /* Required for fragment shader cull distance discards. */
   uint8_t num_cull_distances;

   /* Outputs a VS, or a TES followed by a GS, writes for the next stage */
   uint64_t outputs_written;

   union {
      /* Vertex shader is the pipeline, store all relevant data here. */
      struct {
         /* Required to know which extra states does the pipeline contain for
          * serialization. */
         uint32_t additional_stages_bits;

         uint32_t tess_local_thread_size;

         /* Data needed to start render pass and bind pipeline. */
         uint32_t attribs_read;
         bool dynamic_vi;
         /* Dynamic vertex input is fetched by a prolog linked into a render
          * pipeline per vertex input layout. */
         bool vi_prolog;
         bool vi_robust2;
         /* Attribute slots (compacted attribs_read indices) the shader reads
          * as signed or unsigned integers; the rest are float. */
         uint32_t vi_int_slots;
         uint32_t vi_uint_slots;
         uint32_t sample_count;

         /* Data needed for serialization. */
         enum mtl_primitive_topology_class topology;
         enum mtl_pixel_format rt_formats[MAX_DRAW_BUFFERS];
         enum mtl_pixel_format d_format;
         enum mtl_pixel_format s_format;
         uint32_t view_mask;
         VkCompareOp depth_compare_op;
         struct {
            uint8_t depth_fail;
            uint8_t fail;
            uint8_t pass;
            uint8_t compare;
            uint8_t compare_mask;
            uint8_t write_mask;
         } stencil_front, stencil_back;
         uint8_t color_attachment_count;
         bool has_ms;
         bool has_ds;
         bool has_depth_write;
         bool has_stencil_test;
      } vs;

      struct {
         uint64_t tcs_per_vertex_outputs;
         uint32_t tcs_output_stride;
         uint8_t tcs_output_patch_size;
         uint8_t tcs_nr_patch_outputs;

         struct kk_tess_info info;
      } tess;

      struct poly_gs_info gs;

      struct {
         bool uses_flat_varyings;
      } fs;

      struct {
         struct mtl_size local_size;
      } cs;
   };
};

/* Threadgroup size the VS, TES and GS compute passes are compiled for and
 * dispatched with */
#define KK_POLY_WG_SIZE 64u

/* Metal handles for binding. */
struct kk_pipeline_handles {
   union {
      struct {
         mtl_render_pipeline_state *render;
         /* VS, TCS, TES and the GS compute pass at most run before the render
          * pipeline. */
         mtl_compute_pipeline_state *pre_render[4];
         mtl_depth_stencil_state *ds_handle;
         uint32_t pre_render_count;
      } gfx;
      mtl_compute_pipeline_state *cs;
   };
};

struct msl_compile_data {
   char *code;
   char *entrypoint_name;
};

struct kk_shader {
   struct vk_shader vk;

   struct kk_pipeline_handles pipeline;
   struct kk_shader_info info;
   struct msl_compile_data msl_data[MESA_SHADER_STAGES];
   /* Compute pass of a GS. Its rasterization VS is in
    * msl_data[MESA_SHADER_GEOMETRY]. */
   struct msl_compile_data gs_main;
   /* Render pipelines per vertex input layout, for vertex shaders with
    * info.vs.vi_prolog. */
   struct kk_vi_prologs *vi_prologs;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_shader, vk.base, VkShaderEXT,
                               VK_OBJECT_TYPE_SHADER_EXT);

extern const struct vk_device_shader_ops kk_device_shader_ops;

static inline nir_address_format
kk_buffer_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness)
{
   switch (robustness) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED:
      return nir_address_format_64bit_global_32bit_offset;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS:
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2:
      return nir_address_format_64bit_bounded_global;
   default:
      UNREACHABLE("Invalid robust buffer access behavior");
   }
}

bool
kk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts);

/* KK_WORKAROUND_18 */
bool kk_nir_add_device_barrier_workaround(nir_shader *nir);

bool kk_nir_lower_poly(struct nir_shader *nir);
bool kk_nir_lower_null_images(nir_shader *nir);

bool kk_nir_lower_textures(nir_shader *nir);

bool kk_nir_lower_vs_multiview(nir_shader *nir, uint32_t view_mask);
bool kk_nir_lower_fs_multiview(nir_shader *nir, uint32_t view_mask);

/* Indicates that the sampler should be overridden to clamp to 0 instead of 1 */
#define KK_TEXTURE_FLAG_CLAMP_TO_0 (1 << 0)

bool kk_nir_lower_custom_border(nir_shader *nir);

/* Primitive topologies of polygon point draws, see kk_point_params */
enum kk_point_topology {
   KK_POINT_TOPOLOGY_LIST = 0,
   KK_POINT_TOPOLOGY_STRIP = 1,
   KK_POINT_TOPOLOGY_FAN = 2,
};

/* Draw state read by the mesh shader that draws VK_POLYGON_MODE_POINT, see
 * kk_nir_build_point_mesh(). Uploaded for point draws only and addressed
 * through kk_per_draw_data::point_params.
 */
struct kk_point_params {
   /* Index buffer address, or 0 for non-indexed draws */
   uint64_t index_addr;
   /* Indices readable from index_addr; later ones read as 0 */
   uint32_t index_count;
   /* Bytes per index: 1, 2 or 4 */
   uint32_t index_size_B;
   /* firstVertex, or firstIndex of indexed draws */
   uint32_t first;
   /* vertexOffset of indexed draws */
   int32_t vertex_offset;
   uint32_t first_instance;
   /* Triangles per instance */
   uint32_t triangle_count;
   /* enum kk_point_topology */
   uint32_t topology;
   /* Whether triangles counter-clockwise in framebuffer coordinates face
    * front, and the VkCullModeFlags culling them */
   uint32_t front_ccw;
   uint32_t cull_mode;
   /* Whether depth clipping is enabled, so polygons are clipped against the
    * near and far planes */
   uint32_t clip_z;
   /* x, y, width and height of each viewport */
   float viewport[KK_MAX_VIEWPORTS][4];
   /* minDepth and maxDepth - minDepth of each viewport */
   float viewport_depth[KK_MAX_VIEWPORTS][2];
   /* Constant factor, slope factor and clamp of the depth bias, all 0 when
    * it is disabled, and the minimum resolvable difference r of a
    * fixed-point depth format, or 0 to derive it from the primitive's depth.
    */
   float depth_bias[4];
};

/* What the point mesh shader needs from the fragment shader it feeds */
/* What a polygon mesh shader emits for each clipped polygon, see
 * kk_nir_build_point_mesh() */
enum kk_polygon_emit {
   /* VK_POLYGON_MODE_POINT as native points: cheapest, but Metal treats
    * points as front-facing for stencil, so only without a stencil test */
   KK_POLYGON_EMIT_POINTS,
   /* VK_POLYGON_MODE_POINT as one-pixel quads wound like the polygon, so
    * culling, facing and two-sided stencil are Metal's own */
   KK_POLYGON_EMIT_QUADS,
   /* VK_POLYGON_MODE_LINE: the triangle itself, drawn with Metal's wireframe
    * fill mode, plus a sliver triangle for each edge clipping creates, which
    * Metal's wireframe doesn't draw */
   KK_POLYGON_EMIT_LINES,
};

/* What the polygon mesh shader needs from the pipeline */
struct kk_point_mesh_key {
   enum kk_polygon_emit emit;
   /* Outputs the fragment shader reads flat */
   uint64_t flat_outputs;
   /* Whether the fragment shader reads gl_FrontFacing (passed per primitive
    * for native points) and gl_PrimitiveID (always passed per primitive) */
   bool reads_front_face;
   bool reads_primitive_id;
   /* Whether depth clipping may be enabled */
   bool clip_z;
   /* Whether the viewport Z transform may be emulated in the shader */
   bool z_lowered;
};

/* Threadgroup shape of a polygon mesh shader */
struct kk_point_mesh_layout {
   uint32_t triangles;
   uint32_t threads;
};

bool kk_nir_build_point_mesh(nir_shader *vs, const struct kk_point_mesh_key *key,
                             struct kk_point_mesh_layout *layout);
bool kk_nir_lower_fs_point_mesh(nir_shader *fs,
                                const struct kk_point_mesh_key *key);
bool kk_nir_lower_gs_polygon(nir_shader *gs, const struct kk_point_mesh_key *key);
nir_shader *kk_nir_polygon_passthrough_gs(const nir_shader *src,
                                          const nir_shader_compiler_options *options);
bool kk_nir_lower_image_view_min_lod(nir_shader *nir);

VkResult kk_compile_nir_shader(struct kk_device *dev, nir_shader *nir,
                               const VkAllocationCallbacks *alloc,
                               struct kk_shader **shader_out);

void kk_cmd_bind_compute_shader(struct kk_cmd_buffer *cmd,
                                struct kk_shader *shader);

#endif /* KK_SHADER_H */
