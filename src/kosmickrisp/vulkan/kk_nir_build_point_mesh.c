/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

/*
 * Metal has no polygon point mode, and its wireframe fill mode doesn't draw
 * the edges clipping creates. This turns the last pre-rasterization stage
 * (a vertex shader, or the rasterization vertex shader of tessellation or a
 * geometry shader) into a mesh shader that processes each triangle as
 * VK_POLYGON_MODE_POINT and VK_POLYGON_MODE_LINE require:
 *
 * 1. One thread per corner fetches its vertex (index buffer, strip and fan
 *    order, provoking vertex mode) and runs the shader. Its outputs go to
 *    threadgroup memory; outputs the fragment shader reads flat are kept for
 *    the provoking corner only.
 * 2. Each triangle is clipped against the near and far planes (when depth
 *    clipping is on) and its clip distances, Sutherland-Hodgman style, in
 *    barycentric coordinates of the triangle, so every output is
 *    interpolated linearly in clip space.
 * 3. One thread per output vertex emits, depending on the pipeline
 *    (enum kk_polygon_emit):
 *    - points: each polygon vertex as a native point of size 1, culled by
 *      the triangle's facing, which the fragment shader gets per primitive;
 *    - quads: each polygon vertex as a one-pixel quad wound like the
 *      polygon, so Metal culls it, reports front_facing and picks the stencil
 *      face like the triangle's;
 *    - lines: the triangle itself, which Metal clips and draws in wireframe
 *      fill mode, plus a sliver triangle (P, Q, Q + 1/64 pixel) for each
 *      polygon edge lying on a clip plane.
 *
 * Flat outputs, the layer, the viewport index and gl_PrimitiveID are
 * per-primitive data. Vertices created by clipping are moved a tiny step
 * towards the polygon's center so Metal keeps them. The triangle's depth bias
 * is added in the shader; the hardware bias is off for these draws.
 *
 * The point size is 1, as polygonModePointSize is not advertised.
 */

#include "kk_cmd_buffer.h"
#include "kk_private.h"
#include "kk_shader.h"

#include "nir_builder.h"
#include "util/bitset.h"
#include "util/u_dynarray.h"

/* Metal limits of a mesh threadgroup */
#define KK_MESH_MAX_VERTICES     256u
#define KK_MESH_MAX_PRIMITIVES   512u
#define KK_MESH_MAX_THREADS      1024u
#define KK_MESH_MAX_OUTPUT_BYTES 32768u
/* Threadgroup memory the polygon mesh shader may use */
#define KK_MESH_MAX_SHARED_BYTES 30720u

/* Unique scalars a Metal mesh shader may output per vertex and primitive
 * together, position included */
#define KK_MESH_MAX_SCALARS 124u

/* Step of clip-created vertices towards the polygon's center, in
 * barycentric units */
#define KK_POLYGON_NUDGE 1e-5f

/* A 32-bit component of an output written by the shader */
struct point_output {
   nir_io_semantics sem;
   unsigned base;
   unsigned offset;
   unsigned component;
   unsigned bit_size;
   nir_alu_type type;
   /* Index among the flat components, or -1 */
   int flat;
   /* Index among the per-vertex components, or -1 */
   int word;
};

struct point_state {
   const struct kk_point_mesh_key *key;
   struct point_output outputs[NUM_TOTAL_VARYING_SLOTS * 4];
   unsigned num_outputs;
   unsigned num_flat;
   unsigned num_words;
   uint64_t written;
   bool unsupported;
   /* Threadgroup memory layout */
   unsigned rec_base;
   unsigned flat_base;
};

static unsigned
out_location(const struct point_output *out)
{
   return out->sem.location + out->offset;
}

static bool
is_flat(const struct point_state *state, unsigned location)
{
   /* Metal takes the layer, the viewport index and the primitive ID per
    * primitive */
   if (location == VARYING_SLOT_LAYER || location == VARYING_SLOT_VIEWPORT ||
       location == VARYING_SLOT_PRIMITIVE_ID)
      return true;

   return location < 64 && (state->key->flat_outputs & BITFIELD64_BIT(location));
}

static struct point_output *
find_output(struct point_state *state, unsigned location, unsigned component)
{
   for (unsigned i = 0; i < state->num_outputs; ++i) {
      struct point_output *out = &state->outputs[i];
      if (out_location(out) == location && out->component == component)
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

   bool flat = is_flat(state, location);
   out = &state->outputs[state->num_outputs++];
   *out = (struct point_output){
      .sem = sem,
      .base = nir_intrinsic_base(intr),
      .offset = offset,
      .component = component,
      .bit_size = value->bit_size,
      .type = nir_intrinsic_src_type(intr),
      .flat = flat ? (int)state->num_flat++ : -1,
      .word = flat ? -1 : (int)state->num_words++,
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

/* Moves the shader's output stores to threadgroup memory: per-vertex
 * components to the corner's record, flat ones of the provoking corner to
 * the triangle's. Clip distances reach Metal from the emitting threads. */
struct rewrite_ctx {
   struct point_state *state;
   nir_def *corner_id;
   nir_def *tri_local;
   nir_def *is_provoking;
};

static nir_def *
to_word(nir_builder *b, const struct point_output *out, nir_def *value)
{
   if (out->bit_size == 32)
      return value;
   return nir_alu_type_get_base_type(out->type) == nir_type_float
             ? nir_f2f32(b, value)
             : nir_u2u32(b, value);
}

static nir_def *
from_word(nir_builder *b, const struct point_output *out, nir_def *value)
{
   if (out->bit_size == 32)
      return value;
   return nir_alu_type_get_base_type(out->type) == nir_type_float
             ? nir_f2f16(b, value)
             : nir_u2u16(b, value);
}

static bool
rewrite_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct rewrite_ctx *ctx = data;
   struct point_state *state = ctx->state;

   if (intr->intrinsic == nir_intrinsic_store_clip_distance_kk) {
      nir_instr_remove(&intr->instr);
      return true;
   }
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned location = sem.location + nir_src_as_uint(intr->src[1]);
   unsigned component = nir_intrinsic_component(intr);

   b->cursor = nir_before_instr(&intr->instr);
   if (location != VARYING_SLOT_PSIZ) {
      struct point_output *out = find_output(state, location, component);
      assert(out);
      nir_def *value = to_word(b, out, intr->src[0].ssa);

      if (out->flat >= 0) {
         nir_def *at = nir_imul_imm(
            b, nir_iadd_imm(b, nir_imul_imm(b, ctx->tri_local, state->num_flat),
                            out->flat),
            4);
         nir_push_if(b, ctx->is_provoking);
         nir_store_shared(b, value, at, .base = state->flat_base,
                          .align_mul = 4);
         nir_pop_if(b, NULL);
      } else {
         nir_def *at = nir_imul_imm(
            b, nir_iadd_imm(b, nir_imul_imm(b, ctx->corner_id, state->num_words),
                            out->word),
            4);
         nir_store_shared(b, value, at, .base = state->rec_base,
                          .align_mul = 4);
      }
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
depth_bias(nir_builder *b, const struct kk_point_mesh_key *key,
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
   if (key->z_lowered) {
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
   nir_store_per_primitive_output(
      b, value, index, nir_imm_int(b, 0), .base = 0, .component = 0,
      .src_type = type, .io_semantics = sem,
      .write_mask = nir_component_mask(value->num_components));
}

static void
store_vertex(nir_builder *b, nir_def *value, nir_def *index,
             unsigned location, unsigned component, nir_alu_type type)
{
   nir_io_semantics sem = {.location = location, .num_slots = 1};
   nir_store_per_vertex_output(b, value, index, nir_imm_int(b, 0), .base = 0,
                               .component = component, .src_type = type,
                               .io_semantics = sem, .write_mask = 0x1);
}

/* Output vertices and primitives per triangle */
static void
emit_counts(enum kk_polygon_emit emit, unsigned planes, unsigned *vertices,
            unsigned *primitives)
{
   unsigned polygon = 3 + planes;
   switch (emit) {
   case KK_POLYGON_EMIT_POINTS:
      *vertices = polygon;
      *primitives = polygon;
      break;
   case KK_POLYGON_EMIT_QUADS:
      *vertices = 4 * polygon;
      *primitives = 2 * polygon;
      break;
   case KK_POLYGON_EMIT_LINES:
      *vertices = 3 + 3 * planes;
      *primitives = 1 + planes;
      break;
   }
}

/* Bytes a vertex and a primitive of the mesh take, with Metal's record
 * alignment */
static void
output_sizes(const struct point_state *state, unsigned clip_distances,
             unsigned *vertex_B, unsigned *primitive_B)
{
   bool points = state->key->emit == KK_POLYGON_EMIT_POINTS;
   unsigned v = 4 * state->num_words + 4 * clip_distances + (points ? 4 : 0);
   unsigned p = 4 /* culled */ + 4 * state->num_flat + 4 /* indices */;
   if (points && state->key->reads_front_face)
      p += 4;
   if (state->key->reads_primitive_id)
      p += 4;
   *vertex_B = align(v, 16);
   *primitive_B = align(p, 16);
}

/* A polygon of at most max vertices, as barycentric coordinates of the
 * triangle and the clip planes each vertex lies on */
struct polygon {
   nir_variable *bary;
   nir_variable *planes;
   nir_variable *count;
   unsigned max;
};

static struct polygon
polygon_create(nir_function_impl *impl, unsigned max, const char *name)
{
   return (struct polygon){
      .bary = nir_local_variable_create(
         impl, glsl_array_type(glsl_vec_type(3), max, 0), name),
      .planes = nir_local_variable_create(
         impl, glsl_array_type(glsl_uint_type(), max, 0), name),
      .count = nir_local_variable_create(impl, glsl_uint_type(), name),
      .max = max,
   };
}

static nir_deref_instr *
element(nir_builder *b, nir_variable *array, nir_def *index)
{
   return nir_build_deref_array(b, nir_build_deref_var(b, array), index);
}

/* Appends a vertex at the dynamic position count */
static void
polygon_push(nir_builder *b, const struct polygon *p, nir_def *bary,
             nir_def *planes)
{
   nir_def *count = nir_load_var(b, p->count);
   nir_store_deref(b, element(b, p->bary, count), bary, 0x7);
   nir_store_deref(b, element(b, p->planes, count), planes, 0x1);
   nir_store_var(b, p->count, nir_iadd_imm(b, count, 1), 0x1);
}

/* Clips polygon in against the plane where dot(bary, dist) >= 0 into out */
static void
clip_polygon(nir_builder *b, const struct polygon *in, const struct polygon *out,
             nir_def *dist, unsigned plane_bit)
{
   nir_store_var(b, out->count, nir_imm_int(b, 0), 0x1);
   nir_def *n = nir_load_var(b, in->count);
   for (unsigned i = 0; i < in->max; ++i) {
      nir_push_if(b, nir_ult(b, nir_imm_int(b, i), n));
      {
         nir_def *ii = nir_imm_int(b, i);
         nir_def *next = nir_bcsel(b, nir_ieq(b, nir_iadd_imm(b, ii, 1), n),
                                   nir_imm_int(b, 0), nir_iadd_imm(b, ii, 1));
         nir_def *cur_b = nir_load_deref(b, element(b, in->bary, ii));
         nir_def *cur_p = nir_load_deref(b, element(b, in->planes, ii));
         nir_def *nxt_b = nir_load_deref(b, element(b, in->bary, next));
         nir_def *nxt_p = nir_load_deref(b, element(b, in->planes, next));
         nir_def *dc = nir_fdot(b, cur_b, dist);
         nir_def *dn = nir_fdot(b, nxt_b, dist);
         nir_def *cur_in = nir_fge_imm(b, dc, 0.0f);
         nir_def *nxt_in = nir_fge_imm(b, dn, 0.0f);

         nir_push_if(b, cur_in);
         polygon_push(b, out, cur_b, cur_p);
         nir_pop_if(b, NULL);

         nir_push_if(b, nir_ine(b, cur_in, nxt_in));
         {
            nir_def *t = nir_fdiv(b, dc, nir_fsub(b, dc, dn));
            nir_def *bary = nir_flrp(b, cur_b, nxt_b, nir_replicate(b, t, 3));
            nir_def *planes = nir_ior_imm(b, nir_iand(b, cur_p, nxt_p), plane_bit);
            polygon_push(b, out, bary, planes);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
}


/* Barycentric position of polygon vertex k; clip-created vertices step
 * towards the center so Metal keeps them */
static nir_def *
polygon_bary(nir_builder *b, const struct polygon *P, nir_def *k)
{
   nir_def *bary = nir_load_deref(b, element(b, P->bary, k));
   nir_def *planes = nir_load_deref(b, element(b, P->planes, k));
   nir_def *centroid = nir_imm_vec3(b, 1.0f / 3, 1.0f / 3, 1.0f / 3);
   nir_def *nudged = nir_flrp(b, bary, centroid,
                              nir_imm_vec3(b, KK_POLYGON_NUDGE, KK_POLYGON_NUDGE,
                                           KK_POLYGON_NUDGE));
   return nir_bcsel(b, nir_ine_imm(b, planes, 0), nudged, bary);
}

/* Clip position at barycentric position bary */
static nir_def *
bary_position(nir_builder *b, nir_def *const corner_pos[3], nir_def *bary)
{
   nir_def *p = nir_fmul(b, corner_pos[0], nir_channel(b, bary, 0));
   p = nir_ffma(b, corner_pos[1], nir_channel(b, bary, 1), p);
   return nir_ffma(b, corner_pos[2], nir_channel(b, bary, 2), p);
}

/* Position with the triangle's depth bias */
static nir_def *
biased(nir_builder *b, nir_def *pos, nir_def *z_bias)
{
   return nir_vector_insert_imm(
      b, pos, nir_ffma(b, z_bias, nir_channel(b, pos, 3), nir_channel(b, pos, 2)),
      2);
}

/* Value of a per-vertex component at barycentric position bary */
static nir_def *
interpolate(nir_builder *b, const struct point_state *state,
            const struct point_output *out, nir_def *corner_base, nir_def *bary)
{
   nir_def *v[3];
   for (unsigned c = 0; c < 3; ++c) {
      nir_def *at = nir_imul_imm(
         b, nir_iadd_imm(b, nir_imul_imm(b, nir_iadd_imm(b, corner_base, c),
                                         state->num_words),
                         out->word),
         4);
      v[c] = nir_load_shared(b, 1, 32, at, .base = state->rec_base,
                             .align_mul = 4);
   }

   if (nir_alu_type_get_base_type(out->type) == nir_type_float) {
      nir_def *r = nir_fmul(b, nir_channel(b, bary, 0), v[0]);
      r = nir_ffma(b, nir_channel(b, bary, 1), v[1], r);
      return nir_ffma(b, nir_channel(b, bary, 2), v[2], r);
   }

   /* Integers can't be interpolated; take the nearest corner's */
   nir_def *b0 = nir_channel(b, bary, 0), *b1 = nir_channel(b, bary, 1),
           *b2 = nir_channel(b, bary, 2);
   return nir_bcsel(b, nir_iand(b, nir_fge(b, b0, b1), nir_fge(b, b0, b2)), v[0],
                    nir_bcsel(b, nir_fge(b, b1, b2), v[1], v[2]));
}

/* Writes the per-vertex outputs of output vertex index at bary, at clip
 * position pos */
static void
emit_vertex(nir_builder *b, const struct point_state *state,
            nir_def *corner_base, nir_def *index, nir_def *bary, nir_def *pos,
            unsigned clip_distances)
{
   for (unsigned i = 0; i < state->num_outputs; ++i) {
      const struct point_output *out = &state->outputs[i];
      if (out->word < 0 || out_location(out) == VARYING_SLOT_POS)
         continue;
      nir_def *value = interpolate(b, state, out, corner_base, bary);
      unsigned location = out_location(out);
      store_vertex(b, from_word(b, out, value), index, location, out->component,
                   out->type);
      if (location == VARYING_SLOT_CLIP_DIST0 ||
          location == VARYING_SLOT_CLIP_DIST1) {
         unsigned d = (location - VARYING_SLOT_CLIP_DIST0) * 4 + out->component;
         if (d < clip_distances)
            nir_store_clip_distance_kk(b, value, .base = d);
      }
   }
   for (unsigned c = 0; c < 4; ++c)
      store_vertex(b, nir_channel(b, pos, c), index, VARYING_SLOT_POS, c,
                   nir_type_float32);
   if (state->key->emit == KK_POLYGON_EMIT_POINTS)
      store_vertex(b, nir_imm_float(b, 1.0f), index, VARYING_SLOT_PSIZ, 0,
                   nir_type_float32);
}

/* Writes primitive index's flat outputs and primitive ID */
static void
emit_primitive_data(nir_builder *b, const struct point_state *state,
                    nir_def *tri_local, nir_def *index, nir_def *tri,
                    bool shader_primitive_id)
{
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
      nir_store_per_primitive_output(b, from_word(b, out, value), index,
                                     nir_imm_int(b, out->offset),
                                     .base = out->base,
                                     .component = out->component,
                                     .src_type = out->type,
                                     .io_semantics = out->sem,
                                     .write_mask = 0x1);
   }
   if (state->key->reads_primitive_id && !shader_primitive_id)
      store_primitive(b, tri, index, VARYING_SLOT_PRIMITIVE_ID,
                      nir_type_uint32);
}

bool
kk_nir_build_point_mesh(nir_shader *nir, const struct kk_point_mesh_key *key,
                        struct kk_point_mesh_layout *layout)
{
   assert(nir->info.stage == MESA_SHADER_VERTEX && nir->info.io_lowered);

   NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   struct point_state *state = calloc(1, sizeof(*state));
   if (!state)
      return false;
   state->key = key;
   nir_shader_intrinsics_pass(nir, gather_output, nir_metadata_all, state);
   if (state->unsupported || !(state->written & VARYING_BIT_POS) ||
       find_output(state, VARYING_SLOT_POS, 3) == NULL) {
      free(state);
      return false;
   }
   bool shader_primitive_id = state->written & VARYING_BIT_PRIMITIVE_ID;

   unsigned clip_distances = nir->info.clip_distance_array_size;

   /* Wider interfaces take the geometry shader path, see
    * kk_nir_lower_gs_polygon() */
   bool points = key->emit == KK_POLYGON_EMIT_POINTS;
   unsigned scalars = state->num_words + clip_distances + (points ? 1 : 0) +
                      1 /* culled */ + state->num_flat +
                      (points && key->reads_front_face ? 1 : 0) +
                      (key->reads_primitive_id && !shader_primitive_id ? 1 : 0);
   if (scalars > KK_MESH_MAX_SCALARS) {
      free(state);
      return false;
   }
   unsigned planes = (key->clip_z ? 2 : 0) + clip_distances;
   unsigned max_polygon = 3 + planes;
   unsigned tri_vertices, tri_primitives;
   emit_counts(key->emit, planes, &tri_vertices, &tri_primitives);
   unsigned per_tri_threads = MAX3(tri_vertices, tri_primitives, 3);

   /* Triangles per threadgroup, within Metal's mesh and threadgroup memory
    * limits */
   unsigned vertex_B, primitive_B;
   output_sizes(state, clip_distances, &vertex_B, &primitive_B);
   unsigned per_tri_B = tri_vertices * vertex_B + tri_primitives * primitive_B;
   unsigned shared_per_tri_B = 4 * (3 * state->num_words + state->num_flat);
   unsigned tris = MIN2(KK_MESH_MAX_VERTICES / tri_vertices,
                        KK_MESH_MAX_PRIMITIVES / tri_primitives);
   tris = MIN3(tris, KK_MESH_MAX_THREADS / per_tri_threads,
               KK_MESH_MAX_OUTPUT_BYTES / per_tri_B);
   tris = MIN2(tris, KK_MESH_MAX_SHARED_BYTES / MAX2(shared_per_tri_B, 1));
   if (tris == 0) {
      free(state);
      return false;
   }
   unsigned threads = per_tri_threads * tris;
   state->rec_base = 0;
   state->flat_base = 4 * 3 * tris * state->num_words;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder bld = nir_builder_at(nir_before_impl(impl));
   nir_builder *b = &bld;

   nir_def *tid = nir_load_local_invocation_index(b);
   nir_def *group = nir_load_workgroup_id(b);
   nir_def *first_tri = nir_imul_imm(b, nir_channel(b, group, 0), tris);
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

   /* Phase 1: threads 0 .. 3 * tris - 1 run the shader, one per corner */
   nir_def *vs_tri_local = nir_udiv_imm(b, tid, 3);
   nir_def *corner = nir_isub(b, tid, nir_imul_imm(b, vs_tri_local, 3));
   nir_def *vs_tri = nir_iadd(b, first_tri, vs_tri_local);
   nir_def *vs_valid = nir_iand(b, nir_ult_imm(b, tid, 3 * tris),
                                nir_ult(b, vs_tri, triangle_count));
   nir_def *indexed = nir_ine_imm(b, index_addr, 0);
   nir_def *v = corner_vertex(b, topology, provoking_last, vs_tri, corner);

   nir_push_if(b, nir_iand(b, vs_valid, indexed));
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

   nir_push_if(b, vs_valid);
   b->cursor = nir_cf_reinsert(&body, b->cursor);
   nir_pop_if(b, NULL);

   /* Give the shader, now under its corner, the vertex fetch values and send
    * its outputs to threadgroup memory, before phase 2 adds its own. */
   nir_shader_intrinsics_pass(nir, replace_sysval, nir_metadata_none, &sv);
   struct rewrite_ctx rewrite = {
      .state = state,
      .corner_id = tid,
      .tri_local = vs_tri_local,
      .is_provoking = is_provoking,
   };
   nir_shader_intrinsics_pass(nir, rewrite_store, nir_metadata_none, &rewrite);
   b->cursor = nir_after_impl(impl);

   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);

   /* Phase 2: per_tri_threads threads per triangle clip it and emit one
    * output vertex and one primitive each */
   nir_def *tri_local = nir_udiv_imm(b, tid, per_tri_threads);
   nir_def *slot = nir_isub(b, tid, nir_imul_imm(b, tri_local, per_tri_threads));
   nir_def *tri = nir_iadd(b, first_tri, tri_local);
   nir_def *valid = nir_iand(b, nir_ult_imm(b, tid, threads),
                             nir_ult(b, tri, triangle_count));
   nir_def *corner_base = nir_imul_imm(b, tri_local, 3);
   nir_def *vtx_base = nir_imul_imm(b, tri_local, tri_vertices);
   nir_def *prim_base = nir_imul_imm(b, tri_local, tri_primitives);

   struct polygon poly[2] = {
      polygon_create(impl, max_polygon, "polygon_a"),
      polygon_create(impl, max_polygon, "polygon_b"),
   };

   nir_push_if(b, valid);
   {
      nir_def *pos[4][3];
      nir_def *corner_pos[3];
      const struct point_output *pos_out[4];
      for (unsigned c = 0; c < 4; ++c)
         pos_out[c] = find_output(state, VARYING_SLOT_POS, c);
      for (unsigned i = 0; i < 3; ++i) {
         nir_def *comp[4];
         for (unsigned c = 0; c < 4; ++c) {
            nir_def *bary = nir_imm_vec3(b, i == 0, i == 1, i == 2);
            comp[c] = pos_out[c]
                         ? interpolate(b, state, pos_out[c], corner_base, bary)
                         : nir_imm_float(b, c == 3 ? 1.0f : 0.0f);
            pos[c][i] = comp[c];
         }
         corner_pos[i] = nir_vec(b, comp, 4);
      }

      /* The viewport is the provoking vertex's */
      nir_def *viewport = nir_imm_int(b, 0);
      struct point_output *vp_out = find_output(state, VARYING_SLOT_VIEWPORT, 0);
      if (vp_out && vp_out->flat >= 0) {
         nir_def *at = nir_imul_imm(
            b, nir_iadd_imm(b, nir_imul_imm(b, tri_local, state->num_flat),
                            vp_out->flat),
            4);
         viewport = nir_umin(b, nir_load_shared(b, 1, 32, at,
                                                .base = state->flat_base,
                                                .align_mul = 4),
                             nir_imm_int(b, KK_MAX_VIEWPORTS - 1));
      }
      nir_def *vp = load_viewport(b, viewport, 4,
                                  offsetof(struct kk_point_params, viewport),
                                  4 * sizeof(float));
      nir_def *z_bias = depth_bias(b, key, pos, viewport);

      /* Clip */
      nir_store_var(b, poly[0].count, nir_imm_int(b, 0), 0x1);
      for (unsigned i = 0; i < 3; ++i)
         polygon_push(b, &poly[0], nir_imm_vec3(b, i == 0, i == 1, i == 2),
                      nir_imm_int(b, 0));
      unsigned cur = 0, plane = 0;
      if (key->clip_z) {
         nir_def *on = nir_ine_imm(b, PARAM(b, 1, clip_z), 0);
         nir_def *near = nir_vec3(b, pos[2][0], pos[2][1], pos[2][2]);
         nir_def *far = nir_vec3(b, nir_fsub(b, pos[3][0], pos[2][0]),
                                 nir_fsub(b, pos[3][1], pos[2][1]),
                                 nir_fsub(b, pos[3][2], pos[2][2]));
         nir_def *inside = nir_imm_vec3(b, 1.0f, 1.0f, 1.0f);
         clip_polygon(b, &poly[cur], &poly[cur ^ 1],
                      nir_bcsel(b, on, near, inside), BITFIELD_BIT(plane++));
         cur ^= 1;
         clip_polygon(b, &poly[cur], &poly[cur ^ 1],
                      nir_bcsel(b, on, far, inside), BITFIELD_BIT(plane++));
         cur ^= 1;
      }
      for (unsigned d = 0; d < clip_distances; ++d) {
         const struct point_output *out =
            find_output(state, VARYING_SLOT_CLIP_DIST0 + d / 4, d % 4);
         if (!out || out->word < 0)
            continue;
         nir_def *dist[3];
         for (unsigned i = 0; i < 3; ++i)
            dist[i] = interpolate(b, state, out, corner_base,
                                  nir_imm_vec3(b, i == 0, i == 1, i == 2));
         clip_polygon(b, &poly[cur], &poly[cur ^ 1], nir_vec(b, dist, 3),
                      BITFIELD_BIT(plane++));
         cur ^= 1;
      }
      const struct polygon *P = &poly[cur];
      nir_def *n = nir_load_var(b, P->count);
      /* Orientation of the visible polygon in clip space: Metal's facing of
       * any triangle with the same winding */
      nir_def *p0 = bary_position(b, corner_pos, nir_load_deref(b, element(b, P->bary, nir_imm_int(b, 0))));
      nir_def *p1 = bary_position(b, corner_pos, nir_load_deref(b, element(b, P->bary, nir_imm_int(b, 1))));
      nir_def *p2 = bary_position(b, corner_pos, nir_load_deref(b, element(b, P->bary, nir_imm_int(b, 2))));
      nir_def *ppos[4][3];
      for (unsigned c = 0; c < 4; ++c) {
         ppos[c][0] = nir_channel(b, p0, c);
         ppos[c][1] = nir_channel(b, p1, c);
         ppos[c][2] = nir_channel(b, p2, c);
      }
      nir_def *poly_ccw =
         nir_flt(b, nir_imm_float(b, 0.0f), det3(b, ppos[0], ppos[1], ppos[3]));
      nir_def *nonempty = nir_uge_imm(b, n, 3);

      nir_def *vtx_index = nir_iadd(b, vtx_base, slot);
      nir_def *prim_index = nir_iadd(b, prim_base, slot);
      nir_def *prim_live = nir_imm_false(b);

      switch (key->emit) {
      case KK_POLYGON_EMIT_POINTS: {
         nir_def *cull_info = PARAM(b, 2, front_ccw);
         nir_def *ccw = triangle_ccw(b, pos, vp);
         nir_def *front =
            nir_ieq(b, ccw, nir_ine_imm(b, nir_channel(b, cull_info, 0), 0));
         nir_def *cull_mode = nir_channel(b, cull_info, 1);
         nir_def *culled = nir_bcsel(
            b, front,
            nir_ine_imm(b, nir_iand_imm(b, cull_mode, VK_CULL_MODE_FRONT_BIT), 0),
            nir_ine_imm(b, nir_iand_imm(b, cull_mode, VK_CULL_MODE_BACK_BIT), 0));

         prim_live = nir_iand(b, nir_ult(b, slot, n), nir_inot(b, culled));
         nir_push_if(b, nir_ult(b, slot, n));
         {
            nir_def *bary = polygon_bary(b, P, slot);
            emit_vertex(b, state, corner_base, vtx_index, bary,
                        biased(b, bary_position(b, corner_pos, bary), z_bias), clip_distances);
         }
         nir_pop_if(b, NULL);
         nir_push_if(b, nir_ult_imm(b, slot, tri_primitives));
         {
            store_primitive(b, vtx_index, prim_index,
                            VARYING_SLOT_PRIMITIVE_INDICES, nir_type_uint32);
            if (key->reads_front_face)
               store_primitive(b, nir_b2i32(b, front), prim_index,
                               VARYING_SLOT_FACE, nir_type_uint32);
         }
         nir_pop_if(b, NULL);
         break;
      }

      case KK_POLYGON_EMIT_QUADS: {
         /* Vertex slot: polygon vertex slot / 4, quad corner slot % 4, in
          * counter-clockwise order in clip space */
         nir_def *q = nir_ushr_imm(b, slot, 2);
         nir_def *qc = nir_iand_imm(b, slot, 3);
         nir_push_if(b, nir_ult(b, q, n));
         {
            nir_def *bary = polygon_bary(b, P, q);
            nir_def *p = biased(b, bary_position(b, corner_pos, bary), z_bias);
            nir_def *w = nir_channel(b, p, 3);
            nir_def *hx = nir_fdiv(b, w, nir_fabs(b, nir_channel(b, vp, 2)));
            nir_def *hy = nir_fdiv(b, w, nir_fabs(b, nir_channel(b, vp, 3)));
            nir_def *sx = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, nir_iadd_imm(b, qc, 1), 2), 0),
                                    nir_fneg(b, hx), hx);
            nir_def *sy = nir_bcsel(b, nir_ult_imm(b, qc, 2), nir_fneg(b, hy), hy);
            p = nir_vec4(b, nir_fadd(b, nir_channel(b, p, 0), sx),
                         nir_fadd(b, nir_channel(b, p, 1), sy),
                         nir_channel(b, p, 2), w);
            emit_vertex(b, state, corner_base, vtx_index, bary, p,
                        clip_distances);
         }
         nir_pop_if(b, NULL);

         /* Primitive slot: quad slot / 2, half slot % 2 */
         nir_def *pq = nir_ushr_imm(b, slot, 1);
         nir_def *half = nir_iand_imm(b, slot, 1);
         prim_live = nir_iand(b, nir_ult(b, pq, n), nonempty);
         nir_push_if(b, nir_ult_imm(b, slot, tri_primitives));
         {
            nir_def *qb = nir_iadd(b, vtx_base, nir_ishl_imm(b, pq, 2));
            /* (0, 1, 2) and (0, 2, 3), reversed for clockwise polygons */
            nir_def *i1 = nir_iadd(b, qb, nir_iadd_imm(b, half, 1));
            nir_def *i2 = nir_iadd(b, qb, nir_iadd_imm(b, half, 2));
            nir_def *idx = nir_vec3(b, qb, nir_bcsel(b, poly_ccw, i1, i2),
                                    nir_bcsel(b, poly_ccw, i2, i1));
            store_primitive(b, idx, prim_index, VARYING_SLOT_PRIMITIVE_INDICES,
                            nir_type_uint32);
         }
         nir_pop_if(b, NULL);
         break;
      }

      case KK_POLYGON_EMIT_LINES: {
         /* Slots 0-2: the triangle, which Metal clips and draws in wireframe
          * fill mode, except the edges clipping creates. */
         nir_push_if(b, nir_ult_imm(b, slot, 3));
         {
            nir_def *bary = nir_vec3(b, nir_b2f32(b, nir_ieq_imm(b, slot, 0)),
                                     nir_b2f32(b, nir_ieq_imm(b, slot, 1)),
                                     nir_b2f32(b, nir_ieq_imm(b, slot, 2)));
            emit_vertex(b, state, corner_base, vtx_index, bary,
                        biased(b, bary_position(b, corner_pos, bary), z_bias), clip_distances);
         }
         nir_pop_if(b, NULL);

         /* Edge e of the polygon lying on a clip plane gets slots 3 + 3e ..
          * 3 + 3e + 2: its ends P and Q, and Q moved 1/64 pixel off the edge,
          * wound like the polygon. Find the e-th such edge. */
         nir_def *e = nir_udiv_imm(b, nir_iadd_imm(b, slot, -3), 3);
         nir_def *k = nir_isub(b, nir_iadd_imm(b, slot, -3), nir_imul_imm(b, e, 3));
         nir_def *found_j = nir_imm_int(b, 0), *found = nir_imm_false(b);
         nir_def *pslot = nir_iadd_imm(b, slot, -1);
         nir_def *edges = nir_imm_int(b, 0);
         nir_def *prim_found = nir_imm_false(b);
         for (unsigned j = 0; j < max_polygon; ++j) {
            nir_def *jj = nir_imm_int(b, j);
            nir_def *in_range = nir_ult(b, jj, n);
            nir_def *next = nir_bcsel(b, nir_ieq(b, nir_iadd_imm(b, jj, 1), n),
                                      nir_imm_int(b, 0), nir_iadd_imm(b, jj, 1));
            nir_def *pj = nir_load_deref(b, element(b, P->planes, jj));
            nir_def *pn = nir_load_deref(b, element(b, P->planes, next));
            nir_def *is_edge =
               nir_iand(b, in_range, nir_ine_imm(b, nir_iand(b, pj, pn), 0));
            nir_def *hit = nir_iand(b, is_edge, nir_ieq(b, edges, e));
            found_j = nir_bcsel(b, hit, jj, found_j);
            found = nir_ior(b, found, hit);
            prim_found = nir_ior(b, prim_found,
                                 nir_iand(b, is_edge, nir_ieq(b, edges, pslot)));
            edges = nir_iadd(b, edges, nir_b2i32(b, is_edge));
         }

         nir_push_if(b, nir_iand(b, nir_uge_imm(b, slot, 3),
                                 nir_iand(b, nir_ult_imm(b, slot, tri_vertices),
                                          found)));
         {
            nir_def *jn = nir_bcsel(b, nir_ieq(b, nir_iadd_imm(b, found_j, 1), n),
                                    nir_imm_int(b, 0), nir_iadd_imm(b, found_j, 1));
            nir_def *ba = polygon_bary(b, P, found_j);
            nir_def *bb = polygon_bary(b, P, jn);
            nir_def *pa = bary_position(b, corner_pos, ba), *pb = bary_position(b, corner_pos, bb);
            /* Q' = Q + 1/64 pixel along the edge's normal in NDC */
            nir_def *wa = nir_channel(b, pa, 3), *wb = nir_channel(b, pb, 3);
            nir_def *vw = nir_fabs(b, nir_channel(b, vp, 2));
            nir_def *vh = nir_fabs(b, nir_channel(b, vp, 3));
            nir_def *dx = nir_fmul(b, nir_fsub(b, nir_fdiv(b, nir_channel(b, pb, 0), wb),
                                               nir_fdiv(b, nir_channel(b, pa, 0), wa)),
                                   vw);
            nir_def *dy = nir_fmul(b, nir_fsub(b, nir_fdiv(b, nir_channel(b, pb, 1), wb),
                                               nir_fdiv(b, nir_channel(b, pa, 1), wa)),
                                   vh);
            nir_def *len = nir_fsqrt(b, nir_ffma(b, dx, dx, nir_fmul(b, dy, dy)));
            nir_def *inv = nir_bcsel(b, nir_flt_imm(b, len, 1e-6f), nir_imm_float(b, 0.0f),
                                     nir_frcp(b, len));
            /* Left normal, 1/64 pixel, back to clip units at Q */
            nir_def *nx = nir_fmul(b, nir_fmul(b, nir_fneg(b, dy), inv),
                                   nir_fdiv(b, nir_fmul_imm(b, wb, 2.0f / 64.0f), vw));
            nir_def *ny = nir_fmul(b, nir_fmul(b, dx, inv),
                                   nir_fdiv(b, nir_fmul_imm(b, wb, 2.0f / 64.0f), vh));
            nir_def *pq = nir_vec4(b, nir_fadd(b, nir_channel(b, pb, 0), nx),
                                   nir_fadd(b, nir_channel(b, pb, 1), ny),
                                   nir_channel(b, pb, 2), wb);
            nir_def *p = nir_bcsel(b, nir_ieq_imm(b, k, 0), pa,
                                   nir_bcsel(b, nir_ieq_imm(b, k, 1), pb, pq));
            nir_def *bary = nir_bcsel(b, nir_ieq_imm(b, k, 0), ba, bb);
            emit_vertex(b, state, corner_base, vtx_index, bary, biased(b, p, z_bias),
                        clip_distances);
         }
         nir_pop_if(b, NULL);

         /* Primitive 0 is the triangle, primitive 1 + e edge e's sliver. The
          * sliver (P, Q, Q') turns left, so reverse it for clockwise
          * polygons. */
         prim_live = nir_bcsel(b, nir_ieq_imm(b, slot, 0), nir_imm_true(b),
                               prim_found);
         nir_push_if(b, nir_ult_imm(b, slot, tri_primitives));
         {
            nir_def *sb = nir_iadd(b, vtx_base, nir_iadd_imm(b, nir_imul_imm(b, pslot, 3), 3));
            nir_def *sliver = nir_vec3(b, sb,
                                       nir_bcsel(b, poly_ccw, nir_iadd_imm(b, sb, 1),
                                                 nir_iadd_imm(b, sb, 2)),
                                       nir_bcsel(b, poly_ccw, nir_iadd_imm(b, sb, 2),
                                                 nir_iadd_imm(b, sb, 1)));
            nir_def *tri_idx = nir_vec3(b, vtx_base, nir_iadd_imm(b, vtx_base, 1),
                                        nir_iadd_imm(b, vtx_base, 2));
            store_primitive(b, nir_bcsel(b, nir_ieq_imm(b, slot, 0), tri_idx, sliver),
                            prim_index, VARYING_SLOT_PRIMITIVE_INDICES,
                            nir_type_uint32);
         }
         nir_pop_if(b, NULL);
         break;
      }
      }

      
      nir_push_if(b, nir_ult_imm(b, slot, tri_primitives));
      {
         store_primitive(b, nir_b2i32(b, nir_inot(b, nir_iand(b, prim_live, nonempty))),
                         prim_index, VARYING_SLOT_CULL_PRIMITIVE, nir_type_uint32);
         emit_primitive_data(b, state, tri_local, prim_index, tri,
                             shader_primitive_id);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   nir_push_if(b, nir_ieq_imm(b, tid, 0));
   {
      nir_def *left = nir_isub(b, triangle_count, first_tri);
      nir_def *count = nir_imul_imm(b, nir_umin(b, left, nir_imm_int(b, tris)),
                                    tri_primitives);
      nir_set_vertex_and_primitive_count(b, count, count, nir_undef(b, 1, 32));
   }
   nir_pop_if(b, NULL);


   bool triangles = key->emit != KK_POLYGON_EMIT_POINTS;
   nir->info.stage = MESA_SHADER_MESH;
   nir->info.next_stage = MESA_SHADER_FRAGMENT;
   nir->info.workgroup_size[0] = threads;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   nir->info.workgroup_size_variable = false;
   nir->info.shared_size = state->flat_base + 4 * tris * state->num_flat;
   nir->info.mesh.max_vertices_out = tris * tri_vertices;
   nir->info.mesh.max_primitives_out = tris * tri_primitives;
   nir->info.mesh.primitive_type = triangles ? MESA_PRIM_TRIANGLES
                                             : MESA_PRIM_POINTS;
   nir->xfb_info = NULL;
   free(state);

   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   /* The clipped polygon is indexed by its dynamic vertex count: keep it an
    * array Metal indexes rather than a tree of branches */
   NIR_PASS(_, nir, nir_lower_vars_to_scratch, 0,
            glsl_get_natural_size_align_bytes,
            glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   nir_shader_gather_info(nir, impl);
   nir->info.clip_distance_array_size = clip_distances;

   layout->triangles = tris;
   layout->threads = threads;
   return true;
}

/* The fragment shader of a polygon mesh pipeline reads gl_PrimitiveID, and
 * gl_FrontFacing for native points, as flat inputs the mesh shader writes
 * per primitive. */
static bool
lower_fs_sysval(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct kk_point_mesh_key *key = data;
   unsigned slot;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_front_face:
      if (key->emit != KK_POLYGON_EMIT_POINTS)
         return false;
      slot = VARYING_SLOT_FACE;
      break;
   case nir_intrinsic_load_primitive_id:
      slot = VARYING_SLOT_PRIMITIVE_ID;
      break;
   default:
      return false;
   }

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
      if (key->emit == KK_POLYGON_EMIT_POINTS)
         BITSET_CLEAR(fs->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      BITSET_CLEAR(fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
      nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
   }
   return progress;
}

/*
 * Geometry shader form of the polygon processor, for interfaces too wide
 * for a mesh shader: Metal counts the position against a mesh's 124 output
 * scalars, but not against a vertex shader's. The geometry shader (the
 * application's, or a passthrough built by kk_nir_polygon_passthrough_gs())
 * is lowered so each triangle it emits is clipped and replaced by one-pixel
 * quads (POINT) or by itself plus slivers for the clip-created edges (LINE),
 * which poly's geometry shader emulation then draws with a vertex shader.
 */

struct gs_slot {
   nir_io_semantics sem;
   unsigned base;
   unsigned offset;
   unsigned bit_size;
   unsigned num_components;
   uint8_t mask;
   nir_alu_type types[4];
   bool flat;
   nir_variable *records[3];
};

struct gs_state {
   const struct kk_point_mesh_key *key;
   BITSET_DECLARE(written, NUM_TOTAL_VARYING_SLOTS);
   struct gs_slot slots[NUM_TOTAL_VARYING_SLOTS];
   nir_variable *count;
   struct polygon poly[2];
   unsigned planes;
   unsigned clip_distances;
   bool unsupported;
};

static bool
gs_gather_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct gs_state *state = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   nir_def *value = intr->src[0].ssa;
   if (!nir_src_is_const(intr->src[1]) || sem.gs_streams ||
       value->num_components != 1 ||
       (value->bit_size != 16 && value->bit_size != 32)) {
      state->unsupported = true;
      return false;
   }

   unsigned offset = nir_src_as_uint(intr->src[1]);
   unsigned location = sem.location + offset;
   unsigned component = nir_intrinsic_component(intr);
   if (location >= NUM_TOTAL_VARYING_SLOTS || component >= 4) {
      state->unsupported = true;
      return false;
   }

   struct gs_slot *slot = &state->slots[location];
   if (!BITSET_TEST(state->written, location)) {
      BITSET_SET(state->written, location);
      slot->sem = sem;
      slot->base = nir_intrinsic_base(intr);
      slot->offset = offset;
      slot->bit_size = value->bit_size;
      slot->flat = location == VARYING_SLOT_LAYER ||
                   location == VARYING_SLOT_VIEWPORT ||
                   location == VARYING_SLOT_PRIMITIVE_ID ||
                   (location < 64 &&
                    (state->key->flat_outputs & BITFIELD64_BIT(location)));
   } else if (slot->bit_size != value->bit_size) {
      state->unsupported = true;
      return false;
   }

   slot->num_components = MAX2(slot->num_components, component + 1);
   slot->mask |= BITFIELD_BIT(component);
   slot->types[component] = nir_intrinsic_src_type(intr);
   return false;
}

static nir_def *
gs_record(nir_builder *b, const struct gs_slot *slot, nir_def *record)
{
   /* record is 0, 1 or 2 */
   return nir_bcsel(b, nir_ieq_imm(b, record, 0), nir_load_var(b, slot->records[0]),
                    nir_bcsel(b, nir_ieq_imm(b, record, 1),
                              nir_load_var(b, slot->records[1]),
                              nir_load_var(b, slot->records[2])));
}

/* Component c of slot at barycentric position bary over the triangle's
 * corners, which are records corner[0..2] */
static nir_def *
gs_interpolate(nir_builder *b, const struct gs_slot *slot, unsigned c,
               nir_def *const corner[3], nir_def *bary, nir_def *provoking)
{
   if (slot->flat)
      return nir_channel(b, gs_record(b, slot, provoking), c);

   nir_def *v[3];
   for (unsigned i = 0; i < 3; ++i)
      v[i] = nir_channel(b, gs_record(b, slot, corner[i]), c);

   if (nir_alu_type_get_base_type(slot->types[c]) == nir_type_float) {
      nir_def *bb = slot->bit_size == 16 ? nir_f2f16(b, bary) : bary;
      nir_def *r = nir_fmul(b, nir_channel(b, bb, 0), v[0]);
      r = nir_ffma(b, nir_channel(b, bb, 1), v[1], r);
      return nir_ffma(b, nir_channel(b, bb, 2), v[2], r);
   }

   nir_def *b0 = nir_channel(b, bary, 0), *b1 = nir_channel(b, bary, 1),
           *b2 = nir_channel(b, bary, 2);
   return nir_bcsel(b, nir_iand(b, nir_fge(b, b0, b1), nir_fge(b, b0, b2)), v[0],
                    nir_bcsel(b, nir_fge(b, b1, b2), v[1], v[2]));
}

/* Writes every output at bary, the position pos, and emits the vertex */
static void
gs_emit(nir_builder *b, const struct gs_state *state, nir_def *const corner[3],
        nir_def *bary, nir_def *provoking, nir_def *pos)
{
   unsigned location;
   BITSET_FOREACH_SET(location, state->written, NUM_TOTAL_VARYING_SLOTS) {
      const struct gs_slot *slot = &state->slots[location];
      u_foreach_bit(c, slot->mask) {
         nir_def *value = location == VARYING_SLOT_POS
                             ? nir_channel(b, pos, c)
                             : gs_interpolate(b, slot, c, corner, bary, provoking);
         nir_store_output(b, value, nir_imm_int(b, slot->offset),
                          .base = slot->base, .component = c,
                          .src_type = slot->types[c], .io_semantics = slot->sem);
      }
   }
   nir_emit_vertex(b, 0);
}

static void
gs_process_triangle(nir_builder *b, struct gs_state *state)
{
   const struct kk_point_mesh_key *key = state->key;
   const struct gs_slot *pos_slot = &state->slots[VARYING_SLOT_POS];

   /* Strip triangle k is (k, k + 1, k + 2), or (k, k + 2, k + 1) for odd k
    * to keep the winding; its provoking vertex is k or k + 2 */
   nir_def *count = nir_load_var(b, state->count);
   nir_def *odd = nir_i2b(b, nir_iand_imm(b, count, 1));
   nir_def *corner[3] = {
      nir_imm_int(b, 0),
      nir_bcsel(b, odd, nir_imm_int(b, 2), nir_imm_int(b, 1)),
      nir_bcsel(b, odd, nir_imm_int(b, 1), nir_imm_int(b, 2)),
   };
   nir_def *provoking = nir_bcsel(b, nir_i2b(b, nir_load_provoking_last(b)),
                                  nir_imm_int(b, 2), nir_imm_int(b, 0));

   nir_def *pos[4][3], *corner_pos[3];
   for (unsigned i = 0; i < 3; ++i) {
      corner_pos[i] = gs_record(b, pos_slot, corner[i]);
      for (unsigned c = 0; c < 4; ++c)
         pos[c][i] = nir_channel(b, corner_pos[i], c);
   }

   nir_def *viewport = nir_imm_int(b, 0);
   if (BITSET_TEST(state->written, VARYING_SLOT_VIEWPORT))
      viewport = nir_umin(b, nir_channel(b, gs_record(b, &state->slots[VARYING_SLOT_VIEWPORT],
                                                      provoking), 0),
                          nir_imm_int(b, KK_MAX_VIEWPORTS - 1));
   nir_def *vp = load_viewport(b, viewport, 4,
                               offsetof(struct kk_point_params, viewport),
                               4 * sizeof(float));
   nir_def *z_bias = depth_bias(b, key, pos, viewport);

   /* Clip */
   const struct polygon *in = &state->poly[0];
   nir_store_var(b, in->count, nir_imm_int(b, 0), 0x1);
   for (unsigned i = 0; i < 3; ++i)
      polygon_push(b, in, nir_imm_vec3(b, i == 0, i == 1, i == 2),
                   nir_imm_int(b, 0));
   unsigned cur = 0, plane = 0;
   if (key->clip_z) {
      nir_def *on = nir_ine_imm(b, PARAM(b, 1, clip_z), 0);
      nir_def *near = nir_vec3(b, pos[2][0], pos[2][1], pos[2][2]);
      nir_def *far = nir_vec3(b, nir_fsub(b, pos[3][0], pos[2][0]),
                              nir_fsub(b, pos[3][1], pos[2][1]),
                              nir_fsub(b, pos[3][2], pos[2][2]));
      nir_def *inside = nir_imm_vec3(b, 1.0f, 1.0f, 1.0f);
      clip_polygon(b, &state->poly[cur], &state->poly[cur ^ 1],
                   nir_bcsel(b, on, near, inside), BITFIELD_BIT(plane++));
      cur ^= 1;
      clip_polygon(b, &state->poly[cur], &state->poly[cur ^ 1],
                   nir_bcsel(b, on, far, inside), BITFIELD_BIT(plane++));
      cur ^= 1;
   }
   for (unsigned d = 0; d < state->clip_distances; ++d) {
      unsigned location = VARYING_SLOT_CLIP_DIST0 + d / 4;
      if (!BITSET_TEST(state->written, location))
         continue;
      nir_def *dist[3];
      for (unsigned i = 0; i < 3; ++i)
         dist[i] = nir_channel(b, gs_record(b, &state->slots[location], corner[i]),
                               d % 4);
      clip_polygon(b, &state->poly[cur], &state->poly[cur ^ 1], nir_vec(b, dist, 3),
                   BITFIELD_BIT(plane++));
      cur ^= 1;
   }
   const struct polygon *P = &state->poly[cur];
   nir_def *n = nir_load_var(b, P->count);

   nir_push_if(b, nir_uge_imm(b, n, 3));
   {
      nir_def *pp[3];
      nir_def *ppos[4][3];
      for (unsigned i = 0; i < 3; ++i) {
         pp[i] = bary_position(b, corner_pos,
                               nir_load_deref(b, element(b, P->bary, nir_imm_int(b, i))));
         for (unsigned c = 0; c < 4; ++c)
            ppos[c][i] = nir_channel(b, pp[i], c);
      }
      nir_def *ccw =
         nir_flt(b, nir_imm_float(b, 0.0f), det3(b, ppos[0], ppos[1], ppos[3]));
      nir_def *vw = nir_fabs(b, nir_channel(b, vp, 2));
      nir_def *vh = nir_fabs(b, nir_channel(b, vp, 3));

      /* Unrolled over the largest polygon: poly's geometry shader lowering
       * counts the vertices each emit_vertex may produce statically */
      for (unsigned ki = 0; ki < P->max; ++ki) {
         nir_def *k = nir_imm_int(b, ki);
         nir_push_if(b, nir_ult(b, k, n));

         nir_def *bary = polygon_bary(b, P, k);
         nir_def *p = biased(b, bary_position(b, corner_pos, bary), z_bias);

         if (key->emit == KK_POLYGON_EMIT_LINES) {
            /* Polygon edges lying on a clip plane get a sliver: P, Q, and Q
             * moved 1/64 pixel to the left of P -> Q, wound like the
             * polygon. */
            nir_def *next = nir_bcsel(b, nir_ieq(b, nir_iadd_imm(b, k, 1), n),
                                      nir_imm_int(b, 0), nir_iadd_imm(b, k, 1));
            nir_def *pk = nir_load_deref(b, element(b, P->planes, k));
            nir_def *pn = nir_load_deref(b, element(b, P->planes, next));
            nir_push_if(b, nir_ine_imm(b, nir_iand(b, pk, pn), 0));
            {
               nir_def *bq = polygon_bary(b, P, next);
               nir_def *q = biased(b, bary_position(b, corner_pos, bq), z_bias);
               nir_def *wa = nir_channel(b, p, 3), *wb = nir_channel(b, q, 3);
               nir_def *dx = nir_fmul(b, nir_fsub(b, nir_fdiv(b, nir_channel(b, q, 0), wb),
                                                  nir_fdiv(b, nir_channel(b, p, 0), wa)),
                                      vw);
               nir_def *dy = nir_fmul(b, nir_fsub(b, nir_fdiv(b, nir_channel(b, q, 1), wb),
                                                  nir_fdiv(b, nir_channel(b, p, 1), wa)),
                                      vh);
               nir_def *len = nir_fsqrt(b, nir_ffma(b, dx, dx, nir_fmul(b, dy, dy)));
               nir_def *inv = nir_bcsel(b, nir_flt_imm(b, len, 1e-6f),
                                        nir_imm_float(b, 0.0f), nir_frcp(b, len));
               nir_def *nx = nir_fmul(b, nir_fmul(b, nir_fneg(b, dy), inv),
                                      nir_fdiv(b, nir_fmul_imm(b, wb, 2.0f / 64.0f), vw));
               nir_def *ny = nir_fmul(b, nir_fmul(b, dx, inv),
                                      nir_fdiv(b, nir_fmul_imm(b, wb, 2.0f / 64.0f), vh));
               nir_def *q2 = nir_vec4(b, nir_fadd(b, nir_channel(b, q, 0), nx),
                                      nir_fadd(b, nir_channel(b, q, 1), ny),
                                      nir_channel(b, q, 2), wb);
               gs_emit(b, state, corner, bary, provoking, p);
               nir_push_if(b, ccw);
               {
                  gs_emit(b, state, corner, bq, provoking, q);
                  gs_emit(b, state, corner, bq, provoking, q2);
               }
               nir_push_else(b, NULL);
               {
                  gs_emit(b, state, corner, bq, provoking, q2);
                  gs_emit(b, state, corner, bq, provoking, q);
               }
               nir_pop_if(b, NULL);
               nir_end_primitive(b, 0);
            }
            nir_pop_if(b, NULL);
         } else {
            /* A one-pixel quad as a strip: (-,-) (+,-) (-,+) (+,+) is
             * counter-clockwise; swap the middle two for clockwise */
            nir_def *w = nir_channel(b, p, 3);
            nir_def *hx = nir_fdiv(b, w, vw), *hy = nir_fdiv(b, w, vh);
            nir_def *x = nir_channel(b, p, 0), *y = nir_channel(b, p, 1);
            nir_def *z = nir_channel(b, p, 2);
            nir_def *c0 = nir_vec4(b, nir_fsub(b, x, hx), nir_fsub(b, y, hy), z, w);
            nir_def *c1 = nir_vec4(b, nir_fadd(b, x, hx), nir_fsub(b, y, hy), z, w);
            nir_def *c2 = nir_vec4(b, nir_fsub(b, x, hx), nir_fadd(b, y, hy), z, w);
            nir_def *c3 = nir_vec4(b, nir_fadd(b, x, hx), nir_fadd(b, y, hy), z, w);
            gs_emit(b, state, corner, bary, provoking, c0);
            gs_emit(b, state, corner, bary, provoking, nir_bcsel(b, ccw, c1, c2));
            gs_emit(b, state, corner, bary, provoking, nir_bcsel(b, ccw, c2, c1));
            gs_emit(b, state, corner, bary, provoking, c3);
            nir_end_primitive(b, 0);
         }

         nir_pop_if(b, NULL);
      }

      /* LINE: the triangle itself, which the rasterizer clips and draws in
       * wireframe fill mode */
      if (key->emit == KK_POLYGON_EMIT_LINES) {
         for (unsigned i = 0; i < 3; ++i) {
            nir_def *bary = nir_imm_vec3(b, i == 0, i == 1, i == 2);
            gs_emit(b, state, corner, bary, provoking,
                    biased(b, corner_pos[i], z_bias));
         }
         nir_end_primitive(b, 0);
      }
   }
   nir_pop_if(b, NULL);
}

static void
gs_lower_store(nir_builder *b, struct gs_state *state, nir_intrinsic_instr *intr)
{
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned location = sem.location + nir_src_as_uint(intr->src[1]);
   unsigned component = nir_intrinsic_component(intr);
   const struct gs_slot *slot = &state->slots[location];
   nir_def *value = nir_vector_insert_imm(
      b, nir_undef(b, slot->num_components, slot->bit_size), intr->src[0].ssa,
      component);
   nir_store_var(b, slot->records[2], value, BITFIELD_BIT(component));
}

static void
gs_lower_emit(nir_builder *b, struct gs_state *state)
{
   nir_def *count = nir_load_var(b, state->count);
   nir_push_if(b, nir_uge_imm(b, count, 2));
   gs_process_triangle(b, state);
   nir_pop_if(b, NULL);

   unsigned location;
   BITSET_FOREACH_SET(location, state->written, NUM_TOTAL_VARYING_SLOTS) {
      const struct gs_slot *slot = &state->slots[location];
      for (unsigned i = 0; i < 2; ++i)
         nir_store_var(b, slot->records[i], nir_load_var(b, slot->records[i + 1]),
                       nir_component_mask(slot->num_components));
   }
   nir_store_var(b, state->count, nir_iadd_imm(b, count, 1), 0x1);
}

bool
kk_nir_lower_gs_polygon(nir_shader *gs, const struct kk_point_mesh_key *key)
{
   assert(gs->info.stage == MESA_SHADER_GEOMETRY && gs->info.io_lowered);
   if (gs->info.gs.output_primitive != MESA_PRIM_TRIANGLE_STRIP ||
       gs->info.gs.active_stream_mask > 0x1 || gs->info.gs.vertices_out < 3)
      return false;

   NIR_PASS(_, gs, nir_lower_io_to_scalar, nir_var_shader_out, NULL, NULL);
   NIR_PASS(_, gs, nir_opt_constant_folding);

   struct gs_state *state = calloc(1, sizeof(*state));
   if (!state)
      return false;
   state->key = key;
   nir_shader_intrinsics_pass(gs, gs_gather_output, nir_metadata_all, state);
   if (state->unsupported || !BITSET_TEST(state->written, VARYING_SLOT_POS) ||
       state->slots[VARYING_SLOT_POS].bit_size != 32 ||
       state->slots[VARYING_SLOT_POS].num_components != 4) {
      free(state);
      return false;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   unsigned location;
   BITSET_FOREACH_SET(location, state->written, NUM_TOTAL_VARYING_SLOTS) {
      struct gs_slot *slot = &state->slots[location];
      const struct glsl_type *type = glsl_vector_type(
         slot->bit_size == 16 ? GLSL_TYPE_UINT16 : GLSL_TYPE_UINT,
         slot->num_components);
      for (unsigned i = 0; i < 3; ++i)
         slot->records[i] = nir_local_variable_create(impl, type, "record");
   }
   state->count = nir_local_variable_create(impl, glsl_uint_type(), "count");
   state->clip_distances = gs->info.clip_distance_array_size;
   state->planes = (key->clip_z ? 2 : 0) + state->clip_distances;
   state->poly[0] = polygon_create(impl, 3 + state->planes, "polygon_a");
   state->poly[1] = polygon_create(impl, 3 + state->planes, "polygon_b");

   struct util_dynarray intrinsics;
   util_dynarray_init(&intrinsics, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_output ||
             intr->intrinsic == nir_intrinsic_emit_vertex ||
             intr->intrinsic == nir_intrinsic_end_primitive)
            util_dynarray_append(&intrinsics, intr);
      }
   }

   nir_builder bld = nir_builder_at(nir_before_impl(impl));
   nir_builder *b = &bld;
   nir_store_var(b, state->count, nir_imm_int(b, 0), 0x1);

   util_dynarray_foreach(&intrinsics, nir_intrinsic_instr *, it) {
      nir_intrinsic_instr *intr = *it;
      b->cursor = nir_before_instr(&intr->instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_store_output:
         gs_lower_store(b, state, intr);
         break;
      case nir_intrinsic_emit_vertex:
         gs_lower_emit(b, state);
         break;
      case nir_intrinsic_end_primitive:
         nir_store_var(b, state->count, nir_imm_int(b, 0), 0x1);
         break;
      default:
         UNREACHABLE("collected above");
      }
      nir_instr_remove(&intr->instr);
   }
   util_dynarray_fini(&intrinsics);

   unsigned polygon = 3 + state->planes;
   unsigned per_triangle = key->emit == KK_POLYGON_EMIT_LINES
                              ? 3 + 3 * state->planes
                              : 4 * polygon;
   gs->info.gs.vertices_out = per_triangle * (gs->info.gs.vertices_out - 2);
   free(state);

   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, gs, nir_lower_vars_to_ssa);
   NIR_PASS(_, gs, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp, UINT32_MAX);
   NIR_PASS(_, gs, nir_lower_vars_to_ssa);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, gs, nir_opt_constant_folding);
      NIR_PASS(progress, gs, nir_opt_dead_cf);
      NIR_PASS(progress, gs, nir_opt_cse);
      NIR_PASS(progress, gs, nir_opt_dce);
   } while (progress);
   nir_shader_gather_info(gs, impl);
   return true;
}

static bool
gather_passthrough_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct poly_passthrough_gs_key *key = data;
   if (intr->intrinsic != nir_intrinsic_store_output ||
       !nir_src_is_const(intr->src[1]))
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned location = sem.location + nir_src_as_uint(intr->src[1]);
   if (location >= 64)
      return false;

   unsigned components =
      nir_intrinsic_component(intr) + intr->src[0].ssa->num_components;
   key->outputs |= BITFIELD64_BIT(location);
   key->output_types[location] = nir_intrinsic_src_type(intr);
   key->output_components[location] =
      MAX2(key->output_components[location], components);
   return false;
}

static bool
store_passthrough_primitive_id(nir_builder *b, nir_intrinsic_instr *intr,
                               UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_emit_vertex)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_store_output(b, nir_load_primitive_id(b), nir_imm_int(b, 0),
                    .src_type = nir_type_uint32,
                    .io_semantics.location = VARYING_SLOT_PRIMITIVE_ID,
                    .io_semantics.num_slots = 1);
   return true;
}

nir_shader *
kk_nir_polygon_passthrough_gs(const nir_shader *src,
                              const nir_shader_compiler_options *options)
{
   size_t key_size = poly_passthrough_gs_key_size(0);
   struct poly_passthrough_gs_key *key = calloc(1, key_size);
   if (!key)
      return NULL;

   key->prim = MESA_PRIM_TRIANGLES;
   key->clip_distance_array_size = src->info.clip_distance_array_size;
   key->cull_distance_array_size = src->info.cull_distance_array_size;
   nir_shader_intrinsics_pass((nir_shader *)src, gather_passthrough_output,
                              nir_metadata_all, key);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, options,
                                                  "kk_polygon");
   poly_nir_passthrough_gs(&b, key);
   free(key);

   nir_shader *gs = b.shader;
   gs->info.io_lowered = true;
   if (!(gs->info.outputs_written & VARYING_BIT_PRIMITIVE_ID))
      nir_shader_intrinsics_pass(gs, store_passthrough_primitive_id,
                                 nir_metadata_control_flow, NULL);
   nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
   return gs;
}
