/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

/*
 * Metal has no polygon point mode, but its mesh shaders can emit points.
 * This turns a vertex shader into a mesh shader drawing its triangles as
 * VK_POLYGON_MODE_POINT does:
 *
 * - A threadgroup covers T triangles of one instance with one thread per
 *   triangle corner. Each thread fetches its vertex (index buffer, strip and
 *   fan order, provoking vertex mode), runs the vertex shader and emits the
 *   vertex as a point of size 1, so the rasterizer clips and rasterizes it
 *   natively.
 * - The corners share their clip positions through threadgroup memory. The
 *   triangle's facing is computed as Metal would for the filled triangle
 *   (framebuffer positions snapped to 1/256 pixel), and culled triangles
 *   mark their points [[primitive_culled]].
 * - Outputs the fragment shader reads flat take the provoking vertex's
 *   value and become per-primitive data, as do the layer and the viewport
 *   index. gl_FrontFacing and gl_PrimitiveID of the triangle are passed the
 *   same way, see kk_nir_lower_fs_point_mesh().
 * - The triangle's depth bias is computed here and added to each point; the
 *   hardware bias is disabled for these draws.
 *
 * The point size is 1, as polygonModePointSize is not advertised.
 */

#include "kk_cmd_buffer.h"
#include "kk_private.h"
#include "kk_shader.h"

#include "nir_builder.h"

/* Metal limits of a mesh threadgroup's outputs */
#define KK_MESH_MAX_VERTICES     256u
#define KK_MESH_MAX_OUTPUT_BYTES 32768u
/* Threadgroup memory the point mesh shader may use */
#define KK_MESH_MAX_SHARED_BYTES 16384u

/* A 32-bit component of an output written by the vertex shader */
struct point_output {
   nir_io_semantics sem;
   unsigned base;
   unsigned offset;
   unsigned component;
   unsigned bit_size;
   nir_alu_type type;
   /* Index among the flat components, or -1 */
   int flat;
};

struct point_state {
   const struct kk_point_mesh_key *key;
   struct point_output outputs[NUM_TOTAL_VARYING_SLOTS * 4];
   unsigned num_outputs;
   unsigned num_flat;
   uint64_t written;
   bool unsupported;
   /* Threadgroup memory layout */
   unsigned pos_base;
   unsigned flat_base;
};

static bool
is_flat(const struct point_state *state, unsigned location)
{
   /* Metal takes the layer and the viewport index per primitive */
   if (location == VARYING_SLOT_LAYER || location == VARYING_SLOT_VIEWPORT)
      return true;

   return location < 64 && (state->key->flat_outputs & BITFIELD64_BIT(location));
}

static struct point_output *
find_output(struct point_state *state, unsigned location, unsigned component)
{
   for (unsigned i = 0; i < state->num_outputs; ++i) {
      struct point_output *out = &state->outputs[i];
      if (out->sem.location + out->offset == location &&
          out->component == component)
         return out;
   }
   return NULL;
}

static bool
gather_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct point_state *state = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   nir_def *value = intr->src[0].ssa;
   if (!nir_src_is_const(intr->src[1]) || value->num_components != 1 ||
       (value->bit_size != 16 && value->bit_size != 32)) {
      state->unsupported = true;
      return false;
   }

   unsigned offset = nir_src_as_uint(intr->src[1]);
   unsigned location = sem.location + offset;
   unsigned component = nir_intrinsic_component(intr);
   if (location >= NUM_TOTAL_VARYING_SLOTS || component >= 4 ||
       location == VARYING_SLOT_PSIZ)
      return false;

   struct point_output *out = find_output(state, location, component);
   if (out) {
      if (out->bit_size != value->bit_size)
         state->unsupported = true;
      return false;
   }

   out = &state->outputs[state->num_outputs++];
   *out = (struct point_output){
      .sem = sem,
      .base = nir_intrinsic_base(intr),
      .offset = offset,
      .component = component,
      .bit_size = value->bit_size,
      .type = nir_intrinsic_src_type(intr),
      .flat = is_flat(state, location) ? (int)state->num_flat++ : -1,
   };
   if (location < 64)
      state->written |= BITFIELD64_BIT(location);
   return false;
}

static nir_def *
load_param(nir_builder *b, unsigned num_components, unsigned offset)
{
   return nir_load_point_params_kk(b, num_components, 32,
                                   nir_imm_int(b, offset));
}

#define PARAM(b, n, member)                                                    \
   load_param(b, n, offsetof(struct kk_point_params, member))

static nir_def *
load_viewport(nir_builder *b, nir_def *viewport, unsigned num_components,
              unsigned offset, unsigned stride)
{
   nir_def *at = nir_iadd_imm(b, nir_imul_imm(b, viewport, stride), offset);
   return nir_load_point_params_kk(b, num_components, 32, at);
}

/* The vertex number of a triangle corner, in the order Vulkan defines for
 * each topology and provoking vertex mode. */
static nir_def *
corner_vertex(nir_builder *b, nir_def *topology, nir_def *provoking_last,
              nir_def *tri, nir_def *corner)
{
   nir_def *list = nir_iadd(b, nir_imul_imm(b, tri, 3), corner);

   /* Strips, first: i, i + 1 + i % 2, i + 2 - i % 2
    *         last:  i + i % 2, i + 1 - i % 2, i + 2 */
   nir_def *odd = nir_iand_imm(b, tri, 1);
   nir_def *even = nir_isub_imm(b, 1, odd);
   nir_def *c0 = nir_ieq_imm(b, corner, 0), *c1 = nir_ieq_imm(b, corner, 1);
   nir_def *strip_first =
      nir_iadd(b, tri,
               nir_bcsel(b, c0, nir_imm_int(b, 0),
                         nir_bcsel(b, c1, nir_iadd_imm(b, odd, 1),
                                   nir_iadd_imm(b, even, 1))));
   nir_def *strip_last =
      nir_iadd(b, tri,
               nir_bcsel(b, c0, odd,
                         nir_bcsel(b, c1, even, nir_imm_int(b, 2))));
   nir_def *strip = nir_bcsel(b, provoking_last, strip_last, strip_first);

   /* Fans, first: i + 1, i + 2, 0
    *       last:  0, i + 1, i + 2 */
   nir_def *fan_first =
      nir_bcsel(b, nir_ieq_imm(b, corner, 2), nir_imm_int(b, 0),
                nir_iadd(b, tri, nir_iadd_imm(b, corner, 1)));
   nir_def *fan_last = nir_bcsel(b, c0, nir_imm_int(b, 0),
                                 nir_iadd(b, tri, corner));
   nir_def *fan = nir_bcsel(b, provoking_last, fan_last, fan_first);

   return nir_bcsel(b, nir_ieq_imm(b, topology, KK_POINT_TOPOLOGY_STRIP), strip,
                    nir_bcsel(b, nir_ieq_imm(b, topology, KK_POINT_TOPOLOGY_FAN),
                              fan, list));
}

/* Reads index n of the index buffer, 0 past its end. The buffer may start at
 * any multiple of the index size, as vkCmdDrawIndexed's firstIndex offsets
 * its address, so align the load itself. */
static nir_def *
fetch_index(nir_builder *b, nir_def *index_addr, nir_def *index_count,
            nir_def *index_size_B, nir_def *n)
{
   nir_def *index = nir_imm_int(b, 0);
   nir_push_if(b, nir_ult(b, n, index_count));
   {
      nir_def *byte_addr = nir_iadd(b, index_addr,
                                    nir_u2u64(b, nir_imul(b, n, index_size_B)));
      nir_def *word_addr = nir_iand_imm(b, byte_addr, ~3ull);
      nir_def *word =
         nir_load_global_constant(b, 1, 32, word_addr, .align_mul = 4);
      nir_def *shift =
         nir_imul_imm(b, nir_u2u32(b, nir_iand_imm(b, byte_addr, 3)), 8);
      nir_def *shifted = nir_ushr(b, word, shift);
      nir_def *loaded =
         nir_bcsel(b, nir_ieq_imm(b, index_size_B, 1),
                   nir_iand_imm(b, shifted, 0xff),
                   nir_bcsel(b, nir_ieq_imm(b, index_size_B, 2),
                             nir_iand_imm(b, shifted, 0xffff), word));
      nir_pop_if(b, NULL);
      index = nir_if_phi(b, loaded, index);
   }
   return index;
}

struct point_sysvals {
   nir_def *vertex_id;
   nir_def *vertex_id_zero_base;
   nir_def *first_vertex;
   nir_def *instance_id;
   nir_def *base_instance;
   nir_def *is_indexed;
};

static bool
replace_sysval(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct point_sysvals *sv = data;
   nir_def *value;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_id:
      value = sv->vertex_id;
      break;
   case nir_intrinsic_load_vertex_id_zero_base:
      value = sv->vertex_id_zero_base;
      break;
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
      value = sv->first_vertex;
      break;
   case nir_intrinsic_load_instance_id:
      value = sv->instance_id;
      break;
   case nir_intrinsic_load_base_instance:
      value = sv->base_instance;
      break;
   case nir_intrinsic_load_is_indexed_draw:
      value = sv->is_indexed;
      break;
   default:
      return false;
   }

   nir_def_replace(&intr->def, value);
   return true;
}

/* Rewrites the vertex shader's output stores: per-vertex outputs go to this
 * thread's vertex, the position also to threadgroup memory, flat outputs of
 * the provoking corner only to threadgroup memory. */
struct rewrite_ctx {
   struct point_state *state;
   nir_def *tid;
   nir_def *tri_local;
   nir_def *is_provoking;
};

static bool
rewrite_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct rewrite_ctx *ctx = data;
   struct point_state *state = ctx->state;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned offset = nir_src_as_uint(intr->src[1]);
   unsigned location = sem.location + offset;
   unsigned component = nir_intrinsic_component(intr);
   nir_def *value = intr->src[0].ssa;

   b->cursor = nir_before_instr(&intr->instr);

   if (location == VARYING_SLOT_PSIZ) {
      nir_instr_remove(&intr->instr);
      return true;
   }

   struct point_output *out = find_output(state, location, component);
   assert(out);

   if (out->flat >= 0) {
      nir_def *at = nir_imul_imm(
         b, nir_iadd_imm(b, nir_imul_imm(b, ctx->tri_local, state->num_flat),
                         out->flat),
         4);
      nir_push_if(b, ctx->is_provoking);
      nir_store_shared(b, nir_u2u32(b, value), at, .base = state->flat_base,
                       .align_mul = 4);
      nir_pop_if(b, NULL);
   } else {
      if (location == VARYING_SLOT_POS) {
         nir_def *at = nir_imul_imm(b, ctx->tid, 16);
         nir_store_shared(b, value, at, .base = state->pos_base + component * 4,
                          .align_mul = 4);
      }
      nir_store_per_vertex_output(b, value, ctx->tid, intr->src[1].ssa,
                                  .base = out->base, .component = component,
                                  .src_type = out->type, .io_semantics = sem,
                                  .write_mask = 0x1);
   }

   nir_instr_remove(&intr->instr);
   return true;
}

static nir_def *
det3(nir_builder *b, nir_def *const a[3], nir_def *const c[3],
     nir_def *const w[3])
{
   nir_def *c0 = nir_fsub(b, nir_fmul(b, c[1], w[2]), nir_fmul(b, c[2], w[1]));
   nir_def *c1 = nir_fsub(b, nir_fmul(b, c[0], w[2]), nir_fmul(b, c[2], w[0]));
   nir_def *c2 = nir_fsub(b, nir_fmul(b, c[0], w[1]), nir_fmul(b, c[1], w[0]));
   return nir_fadd(b, nir_fsub(b, nir_fmul(b, a[0], c0), nir_fmul(b, a[1], c1)),
                   nir_fmul(b, a[2], c2));
}

/* Whether the triangle is counter-clockwise in framebuffer coordinates, as
 * the rasterizer would decide for the filled triangle. */
static nir_def *
triangle_ccw(nir_builder *b, nir_def *pos[4][3], nir_def *vp)
{
   nir_def *all_front = nir_imm_true(b);
   for (unsigned i = 0; i < 3; ++i)
      all_front = nir_iand(b, all_front, nir_flt(b, nir_imm_float(b, 0.0f),
                                                 pos[3][i]));

   /* Framebuffer positions snapped to Metal's 1/256 pixel grid */
   nir_def *half_w = nir_fmul_imm(b, nir_channel(b, vp, 2), 0.5f);
   nir_def *half_h = nir_fmul_imm(b, nir_channel(b, vp, 3), 0.5f);
   nir_def *ox = nir_fadd(b, nir_channel(b, vp, 0), half_w);
   nir_def *oy = nir_fadd(b, nir_channel(b, vp, 1), half_h);
   nir_def *fx[3], *fy[3];
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *inv_w = nir_frcp(b, pos[3][i]);
      fx[i] = nir_ffma(b, nir_fmul(b, pos[0][i], inv_w), half_w, ox);
      fy[i] = nir_ffma(b, nir_fmul(b, pos[1][i], inv_w), half_h, oy);
      fx[i] = nir_fmul_imm(b, nir_fround_even(b, nir_fmul_imm(b, fx[i], 256.0f)),
                           1.0f / 256.0f);
      fy[i] = nir_fmul_imm(b, nir_fround_even(b, nir_fmul_imm(b, fy[i], 256.0f)),
                           1.0f / 256.0f);
   }
   nir_def *area =
      nir_fsub(b, nir_fmul(b, nir_fsub(b, fx[1], fx[0]), nir_fsub(b, fy[2], fy[0])),
               nir_fmul(b, nir_fsub(b, fx[2], fx[0]), nir_fsub(b, fy[1], fy[0])));

   /* With a vertex behind the eye, the homogeneous determinant keeps the
    * orientation the clipped triangle would have. */
   nir_def *det = det3(b, pos[0], pos[1], pos[3]);
   nir_def *scale = nir_fmul(b, half_w, half_h);
   nir_def *area_h = nir_fmul(b, det, scale);

   /* Zero-area triangles count as counter-clockwise */
   return nir_bcsel(b, all_front, nir_fle_imm(b, area, 0.0f),
                    nir_fle_imm(b, area_h, 0.0f));
}

/* Vulkan's depth bias of the triangle, in clip-space z per unit of w */
static nir_def *
depth_bias(nir_builder *b, const struct point_state *state,
           nir_def *pos[4][3], nir_def *viewport)
{
   nir_def *vp = load_viewport(b, viewport, 4,
                               offsetof(struct kk_point_params, viewport),
                               4 * sizeof(float));
   nir_def *depth = load_viewport(b, viewport, 2,
                                  offsetof(struct kk_point_params,
                                           viewport_depth),
                                  2 * sizeof(float));
   nir_def *zmin = nir_channel(b, depth, 0);
   nir_def *zscale = nir_channel(b, depth, 1);
   nir_def *scale, *base;
   if (state->key->z_lowered) {
      nir_def *emulated = nir_load_is_viewport_z_transform_emulated_kk(b);
      scale = nir_bcsel(b, emulated, nir_imm_float(b, 1.0f), zscale);
      base = nir_bcsel(b, emulated, nir_imm_float(b, 0.0f), zmin);
   } else {
      nir_def *coeff = nir_load_clip_z_coeff(b);
      scale = nir_fmul(b, zscale, nir_fsub_imm(b, 1.0f, coeff));
      base = nir_ffma(b, zscale, coeff, zmin);
   }

   nir_def *det = det3(b, pos[0], pos[1], pos[3]);
   nir_def *a = det3(b, pos[1], pos[2], pos[3]);
   nir_def *c = det3(b, pos[0], pos[2], pos[3]);
   nir_def *inv_w = nir_frcp(b, nir_fabs(b, nir_channel(b, vp, 2)));
   nir_def *inv_h = nir_frcp(b, nir_fabs(b, nir_channel(b, vp, 3)));
   nir_def *gradient = nir_fmax(b, nir_fmul(b, nir_fabs(b, a), inv_w),
                                nir_fmul(b, nir_fabs(b, c), inv_h));
   nir_def *slope =
      nir_fdiv(b, nir_fmul_imm(b, nir_fmul(b, gradient, nir_fabs(b, scale)), 2.0f),
               nir_fabs(b, det));
   slope = nir_bcsel(b, nir_fneu_imm(b, det, 0.0f), slope, nir_imm_float(b, 0.0f));

   nir_def *max_z = nir_imm_float(b, 0.0f);
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *z = nir_ffma(b, scale, nir_fdiv(b, pos[2][i], pos[3][i]), base);
      z = nir_bcsel(b, nir_fneu_imm(b, pos[3][i], 0.0f), nir_fabs(b, z),
                    nir_imm_float(b, 0.0f));
      max_z = nir_fmax(b, max_z, z);
   }
   nir_def *exponent = nir_iand_imm(b, max_z, 0x7f800000);
   nir_def *float_r =
      nir_imax(b, nir_iadd_imm(b, exponent, -(23 << 23)), nir_imm_int(b, 0));

   nir_def *factors = PARAM(b, 4, depth_bias);
   nir_def *fixed_r = nir_channel(b, factors, 3);
   nir_def *r = nir_bcsel(b, nir_fneu_imm(b, fixed_r, 0.0f), fixed_r, float_r);
   nir_def *offset = nir_ffma(b, nir_channel(b, factors, 1), slope,
                              nir_fmul(b, nir_channel(b, factors, 0), r));
   nir_def *clamp = nir_channel(b, factors, 2);
   offset = nir_bcsel(b, nir_flt(b, nir_imm_float(b, 0.0f), clamp),
                      nir_fmin(b, offset, clamp),
                      nir_bcsel(b, nir_flt_imm(b, clamp, 0.0f),
                                nir_fmax(b, offset, clamp), offset));

   return nir_bcsel(b, nir_fneu_imm(b, scale, 0.0f), nir_fdiv(b, offset, scale),
                    nir_imm_float(b, 0.0f));
}

static void
store_primitive(nir_builder *b, nir_def *value, nir_def *index,
                unsigned location, nir_alu_type type)
{
   nir_io_semantics sem = {
      .location = location,
      .num_slots = 1,
   };
   nir_store_per_primitive_output(b, value, index, nir_imm_int(b, 0),
                                  .base = 0, .component = 0, .src_type = type,
                                  .io_semantics = sem, .write_mask = 0x1);
}

/* Bytes a vertex and a primitive of the mesh take */
static void
output_sizes(const struct point_state *state, unsigned *vertex_B,
             unsigned *primitive_B)
{
   unsigned v = 16 /* position */ + 4 /* point size */, p = 4 /* culled */;
   for (unsigned i = 0; i < state->num_outputs; ++i) {
      const struct point_output *out = &state->outputs[i];
      if (out->sem.location + out->offset == VARYING_SLOT_POS)
         continue;
      if (out->flat >= 0)
         p += 4;
      else
         v += 4;
   }
   if (state->key->front_facing_slot)
      p += 4;
   if (state->key->primitive_id_slot)
      p += 4;
   *vertex_B = v;
   *primitive_B = p;
}

unsigned
kk_nir_build_point_mesh(nir_shader *nir, const struct kk_point_mesh_key *key)
{
   assert(nir->info.stage == MESA_SHADER_VERTEX && nir->info.io_lowered);

   NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   struct point_state *state = calloc(1, sizeof(*state));
   if (!state)
      return 0;
   state->key = key;
   nir_shader_intrinsics_pass(nir, gather_output, nir_metadata_all, state);
   if (state->unsupported || !(state->written & VARYING_BIT_POS) ||
       find_output(state, VARYING_SLOT_POS, 3) == NULL) {
      free(state);
      return 0;
   }

   /* Triangles per threadgroup, within the mesh output and threadgroup
    * memory limits */
   unsigned vertex_B, primitive_B;
   output_sizes(state, &vertex_B, &primitive_B);
   /* Metal stores separate arrays of vertex and primitive records. Allow
    * for vector alignment in both records and for the point index. */
   unsigned per_tri_B = 3 * (align(vertex_B, 16) + align(primitive_B, 16) + 4);
   unsigned shared_per_tri_B = 3 * 16 + state->num_flat * 4;
   unsigned tris = MIN3(KK_MESH_MAX_VERTICES / 3,
                        KK_MESH_MAX_OUTPUT_BYTES / per_tri_B,
                        KK_MESH_MAX_SHARED_BYTES / shared_per_tri_B);
   if (tris == 0) {
      free(state);
      return 0;
   }
   unsigned threads = 3 * tris;
   state->pos_base = 0;
   state->flat_base = threads * 16;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder bld = nir_builder_at(nir_before_impl(impl));
   nir_builder *b = &bld;

   nir_def *tid = nir_load_local_invocation_index(b);
   nir_def *group = nir_load_workgroup_id(b);
   nir_def *tri_local = nir_udiv_imm(b, tid, 3);
   nir_def *corner = nir_isub(b, tid, nir_imul_imm(b, tri_local, 3));
   nir_def *tri = nir_iadd(b, nir_imul_imm(b, nir_channel(b, group, 0), tris),
                           tri_local);
   nir_def *instance = nir_channel(b, group, 1);

   nir_def *index_addr = nir_pack_64_2x32(b, PARAM(b, 2, index_addr));
   nir_def *index_info = PARAM(b, 4, index_count);
   nir_def *index_count = nir_channel(b, index_info, 0);
   nir_def *index_size_B = nir_channel(b, index_info, 1);
   nir_def *first = nir_channel(b, index_info, 2);
   nir_def *vertex_offset = nir_channel(b, index_info, 3);
   nir_def *draw_info = PARAM(b, 3, first_instance);
   nir_def *first_instance = nir_channel(b, draw_info, 0);
   nir_def *triangle_count = nir_channel(b, draw_info, 1);
   nir_def *topology = nir_channel(b, draw_info, 2);
   nir_def *provoking_last = nir_i2b(b, nir_load_provoking_last(b));
   nir_def *provoking_corner =
      nir_bcsel(b, provoking_last, nir_imm_int(b, 2), nir_imm_int(b, 0));

   nir_def *valid = nir_ult(b, tri, triangle_count);
   nir_def *indexed = nir_ine_imm(b, index_addr, 0);
   nir_def *v = corner_vertex(b, topology, provoking_last, tri, corner);

   nir_push_if(b, indexed);
   nir_def *index = fetch_index(b, index_addr, index_count, index_size_B,
                                nir_iadd(b, first, v));
   nir_pop_if(b, NULL);
   index = nir_if_phi(b, index, nir_imm_int(b, 0));

   struct point_sysvals sv = {
      .vertex_id = nir_bcsel(b, indexed, nir_iadd(b, index, vertex_offset),
                             nir_iadd(b, first, v)),
      .vertex_id_zero_base = nir_bcsel(b, indexed, index, v),
      .first_vertex = nir_bcsel(b, indexed, vertex_offset, first),
      .instance_id = instance,
      .base_instance = first_instance,
      .is_indexed = nir_b2i32(b, indexed),
   };
   nir_def *is_provoking = nir_ieq(b, corner, provoking_corner);

   /* The vertex shader, for corners of existing triangles */
   nir_push_if(b, valid);
   b->cursor = nir_cf_reinsert(&body, b->cursor);
   nir_pop_if(b, NULL);

   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);

   nir_push_if(b, valid);
   {
      nir_def *pos[4][3];
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *at = nir_imul_imm(b, nir_iadd_imm(b, nir_imul_imm(b, tri_local, 3), i), 16);
         nir_def *p = nir_load_shared(b, 4, 32, at, .base = state->pos_base,
                                      .align_mul = 16);
         for (unsigned c = 0; c < 4; ++c)
            pos[c][i] = nir_channel(b, p, c);
      }

      /* Flat values of the provoking vertex become per-primitive data */
      nir_def *viewport = nir_imm_int(b, 0);
      for (unsigned i = 0; i < state->num_outputs; ++i) {
         const struct point_output *out = &state->outputs[i];
         if (out->flat < 0)
            continue;
         nir_def *at = nir_imul_imm(
            b, nir_iadd_imm(b, nir_imul_imm(b, tri_local, state->num_flat),
                            out->flat),
            4);
         nir_def *value = nir_load_shared(b, 1, 32, at, .base = state->flat_base,
                                          .align_mul = 4);
         unsigned location = out->sem.location + out->offset;
         if (location == VARYING_SLOT_VIEWPORT)
            viewport = nir_umin(b, value, nir_imm_int(b, KK_MAX_VIEWPORTS - 1));
         if (out->bit_size == 16)
            value = nir_u2u16(b, value);
         nir_io_semantics sem = out->sem;
         nir_store_per_primitive_output(b, value, tid, nir_imm_int(b, out->offset),
                                        .base = out->base,
                                        .component = out->component,
                                        .src_type = out->type,
                                        .io_semantics = sem, .write_mask = 0x1);
      }

      nir_def *vp = load_viewport(b, viewport, 4,
                                  offsetof(struct kk_point_params, viewport),
                                  4 * sizeof(float));
      nir_def *cull_info = PARAM(b, 2, front_ccw);
      nir_def *ccw = triangle_ccw(b, pos, vp);
      nir_def *front = nir_ieq(b, ccw, nir_ine_imm(b, nir_channel(b, cull_info, 0), 0));
      nir_def *cull_mode = nir_channel(b, cull_info, 1);
      nir_def *culled = nir_bcsel(
         b, front, nir_ine_imm(b, nir_iand_imm(b, cull_mode, VK_CULL_MODE_FRONT_BIT), 0),
         nir_ine_imm(b, nir_iand_imm(b, cull_mode, VK_CULL_MODE_BACK_BIT), 0));
      store_primitive(b, nir_b2i32(b, culled), tid, VARYING_SLOT_CULL_PRIMITIVE,
                      nir_type_uint32);
      store_primitive(b, tid, tid, VARYING_SLOT_PRIMITIVE_INDICES,
                      nir_type_uint32);
      if (key->front_facing_slot)
         store_primitive(b, nir_b2i32(b, front), tid, key->front_facing_slot,
                         nir_type_uint32);
      if (key->primitive_id_slot)
         store_primitive(b, tri, tid, key->primitive_id_slot, nir_type_uint32);

      /* This corner's point: biased depth, size 1 */
      nir_def *own = nir_load_shared(b, 4, 32, nir_imul_imm(b, tid, 16),
                                     .base = state->pos_base, .align_mul = 16);
      nir_def *z_bias = depth_bias(b, state, pos, viewport);
      nir_def *z = nir_ffma(b, z_bias, nir_channel(b, own, 3),
                            nir_channel(b, own, 2));
      const struct point_output *pos_z = find_output(state, VARYING_SLOT_POS, 2);
      nir_io_semantics pos_sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
      nir_store_per_vertex_output(b, z, tid, nir_imm_int(b, 0),
                                  .base = pos_z ? pos_z->base : 0,
                                  .component = 2, .src_type = nir_type_float32,
                                  .io_semantics = pos_sem, .write_mask = 0x1);
      nir_io_semantics psize_sem = {.location = VARYING_SLOT_PSIZ, .num_slots = 1};
      nir_store_per_vertex_output(b, nir_imm_float(b, 1.0f), tid,
                                  nir_imm_int(b, 0), .base = 0, .component = 0,
                                  .src_type = nir_type_float32,
                                  .io_semantics = psize_sem, .write_mask = 0x1);
   }
   nir_pop_if(b, NULL);

   nir_push_if(b, nir_ieq_imm(b, tid, 0));
   {
      nir_def *left = nir_isub(b, triangle_count,
                               nir_imul_imm(b, nir_channel(b, group, 0), tris));
      nir_def *count = nir_imul_imm(b, nir_umin(b, left, nir_imm_int(b, tris)), 3);
      nir_set_vertex_and_primitive_count(b, count, count, nir_undef(b, 1, 32));
   }
   nir_pop_if(b, NULL);

   /* Now that the body sits under the corner's vertex, give it the vertex
    * fetch values and redirect its outputs. */
   nir_shader_intrinsics_pass(nir, replace_sysval, nir_metadata_none, &sv);
   struct rewrite_ctx rewrite = {
      .state = state,
      .tid = tid,
      .tri_local = tri_local,
      .is_provoking = is_provoking,
   };
   nir_shader_intrinsics_pass(nir, rewrite_store, nir_metadata_none, &rewrite);

   nir->info.stage = MESA_SHADER_MESH;
   nir->info.next_stage = MESA_SHADER_FRAGMENT;
   nir->info.workgroup_size[0] = threads;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   nir->info.workgroup_size_variable = false;
   nir->info.shared_size = state->flat_base + tris * state->num_flat * 4;
   nir->info.mesh.max_vertices_out = threads;
   nir->info.mesh.max_primitives_out = threads;
   nir->info.mesh.primitive_type = MESA_PRIM_POINTS;
   nir->xfb_info = NULL;
   free(state);

   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   nir_shader_gather_info(nir, impl);
   return tris;
}

/* The fragment shader of a point mesh pipeline reads the triangle's facing
 * and primitive ID as flat inputs the mesh shader writes per primitive. */
static bool
lower_fs_sysval(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct kk_point_mesh_key *key = data;
   unsigned slot;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_front_face:
      slot = key->front_facing_slot;
      break;
   case nir_intrinsic_load_primitive_id:
      slot = key->primitive_id_slot;
      break;
   default:
      return false;
   }
   if (!slot)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_io_semantics sem = {.location = slot, .num_slots = 1};
   nir_def *value = nir_load_input(b, 1, 32, nir_imm_int(b, 0), .base = 0,
                                   .component = 0, .dest_type = nir_type_uint32,
                                   .io_semantics = sem);
   if (intr->intrinsic == nir_intrinsic_load_front_face)
      value = nir_ine_imm(b, value, 0);
   nir_def_replace(&intr->def, value);
   return true;
}

bool
kk_nir_lower_fs_point_mesh(nir_shader *fs, const struct kk_point_mesh_key *key)
{
   assert(fs->info.stage == MESA_SHADER_FRAGMENT);
   bool progress = nir_shader_intrinsics_pass(fs, lower_fs_sysval,
                                              nir_metadata_control_flow,
                                              (void *)key);
   if (progress) {
      BITSET_CLEAR(fs->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      BITSET_CLEAR(fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
      nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
   }
   return progress;
}
