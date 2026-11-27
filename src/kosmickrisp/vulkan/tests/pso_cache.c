/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

#define mtl_new_render_pipeline test_render_pipeline
#define mtl_specialize_render_pipeline test_specialize_pipeline
#define mtl_release test_release
#define mtl_retain test_retain
#include "../kk_pso_cache.c"
#undef mtl_retain
#undef mtl_release
#undef mtl_specialize_render_pipeline
#undef mtl_new_render_pipeline

void *mtl_retain(void *object);
void mtl_release(void *object);

#include <stdio.h>
#include <stdlib.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

enum kk_debug kk_mesa_debug_flags = 0;

static int base_pipelines[16];
static int spec_pipelines[16];

static struct {
   mtx_t lock;
   cnd_t ready;
   bool entered;
   bool release;
   bool fail;
   unsigned calls;
} producer;

static struct {
   mtx_t lock;
   cnd_t ready;
   bool fail;
   unsigned calls;
} specializer;

static bool
is_fake_handle(void *object)
{
   return ((int *)object >= base_pipelines &&
           (int *)object < base_pipelines + ARRAY_SIZE(base_pipelines)) ||
          ((int *)object >= spec_pipelines &&
           (int *)object < spec_pipelines + ARRAY_SIZE(spec_pipelines));
}

mtl_render_pipeline_state *
test_render_pipeline(mtl_compiler *compiler, mtl_render_pass_descriptor *desc)
{
   mtx_lock(&producer.lock);
   unsigned call = producer.calls++;
   producer.entered = true;
   cnd_broadcast(&producer.ready);
   while (!producer.release)
      cnd_wait(&producer.ready, &producer.lock);
   bool fail = producer.fail;
   mtx_unlock(&producer.lock);

   return fail ? NULL
               : (mtl_render_pipeline_state *)&base_pipelines[call % 16];
}

mtl_render_pipeline_state *
test_specialize_pipeline(mtl_compiler *compiler,
                         mtl_render_pipeline_descriptor *desc,
                         mtl_render_pipeline_state *base)
{
   mtx_lock(&specializer.lock);
   unsigned call = specializer.calls++;
   bool fail = specializer.fail;
   mtx_unlock(&specializer.lock);

   if (fail || (int *)base < base_pipelines ||
       (int *)base >= base_pipelines + ARRAY_SIZE(base_pipelines))
      return NULL;

   return (mtl_render_pipeline_state *)&spec_pipelines[call % 16];
}

void *
test_retain(void *object)
{
   if (object && !is_fake_handle(object))
      return mtl_retain(object);
   return object;
}

void
test_release(void *object)
{
   if (object && !is_fake_handle(object))
      mtl_release(object);
}

static void
reset_mocks(bool release, bool fail_prod, bool fail_spec)
{
   mtx_lock(&producer.lock);
   producer.entered = false;
   producer.release = release;
   producer.fail = fail_prod;
   producer.calls = 0;
   mtx_unlock(&producer.lock);

   mtx_lock(&specializer.lock);
   specializer.fail = fail_spec;
   specializer.calls = 0;
   mtx_unlock(&specializer.lock);
}

static void
make_color_key(struct kk_pso_key *key, enum mtl_pixel_format fmt,
               bool blend_enable, uint8_t write_mask)
{
   kk_pso_key_init(key);
   key->rast[0] = 0x11;
   key->fs[0] = 0x22;
   key->topology_class = MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE;
   key->rt_formats[0] = fmt;
   key->blend[0].enable = blend_enable;
   key->blend[0].write_mask = write_mask;
}

static void
test_shared_base_and_hits(void)
{
   struct kk_device dev = {0};
   CHECK(kk_pso_cache_init(&dev.pso_cache));
   reset_mocks(true, false, false);

   struct kk_pso_key k1, k2;
   make_color_key(&k1, MTL_PIXEL_FORMAT_R8G8B8A8_UNORM, false, 0xf);
   make_color_key(&k2, MTL_PIXEL_FORMAT_B8G8R8A8_UNORM, true, 0x7);

   /* First color PSO compiles 1 unspecialized base + 1 specialization. */
   struct kk_pso_result r1 = kk_pso_cache_get(&dev, &k1, NULL, NULL, NULL);
   CHECK(r1.status == VK_SUCCESS && r1.pso != NULL);
   CHECK(producer.calls == 1 && specializer.calls == 1);

   /* Repeat lookup hits cache with zero extra calls. */
   struct kk_pso_result r1_hit = kk_pso_cache_get(&dev, &k1, NULL, NULL, NULL);
   CHECK(r1_hit.status == VK_SUCCESS && r1_hit.pso == r1.pso);
   CHECK(producer.calls == 1 && specializer.calls == 1);

   /* Second RT format / blend variant reuses cached unspecialized base! */
   struct kk_pso_result r2 = kk_pso_cache_get(&dev, &k2, NULL, NULL, NULL);
   CHECK(r2.status == VK_SUCCESS && r2.pso != NULL && r2.pso != r1.pso);
   CHECK(producer.calls == 1 && specializer.calls == 2);

   /* lookup_only on a third RT format succeeds immediately via specialization! */
   struct kk_pso_key k3;
   make_color_key(&k3, MTL_PIXEL_FORMAT_R16G16B16A16_FLOAT, false, 0xf);
   struct kk_pso_request lookup = { .lookup_only = true };
   struct kk_pso_result r3 = kk_pso_cache_get(&dev, &k3, NULL, NULL, &lookup);
   CHECK(r3.status == VK_SUCCESS && r3.pso != NULL);
   CHECK(producer.calls == 1 && specializer.calls == 3);

   kk_pso_cache_finish(&dev.pso_cache);
}

static void
test_specialize_fallback_and_primitive_id(void)
{
   struct kk_device dev = {0};
   CHECK(kk_pso_cache_init(&dev.pso_cache));

   /* When specialization fails, fallback compiles exact PSO directly. */
   reset_mocks(true, false, true);
   struct kk_pso_key k1;
   make_color_key(&k1, MTL_PIXEL_FORMAT_R8G8B8A8_UNORM, false, 0xf);
   struct kk_pso_result r1 = kk_pso_cache_get(&dev, &k1, NULL, NULL, NULL);
   CHECK(r1.status == VK_SUCCESS && r1.pso != NULL);
   CHECK(producer.calls == 2 && specializer.calls == 1);

   /* native_primitive_id bypasses base template creation & specialization. */
   reset_mocks(true, false, false);
   struct kk_pso_key k2;
   make_color_key(&k2, MTL_PIXEL_FORMAT_B8G8R8A8_UNORM, false, 0xf);
   k2.fs[0] = 0x99;
   struct kk_pso_request req = { .native_primitive_id = true };
   struct kk_pso_result r2 = kk_pso_cache_get(&dev, &k2, NULL, NULL, &req);
   CHECK(r2.status == VK_SUCCESS && r2.pso != NULL);
   CHECK(producer.calls == 1 && specializer.calls == 0);

   kk_pso_cache_finish(&dev.pso_cache);
}

struct waiter_ctx {
   struct kk_device *dev;
   struct kk_pso_key key;
   struct kk_pso_result result;
};

static int
waiter_thread(void *arg)
{
   struct waiter_ctx *ctx = arg;
   ctx->result = kk_pso_cache_get(ctx->dev, &ctx->key, NULL, NULL, NULL);
   return 0;
}

static void
test_concurrent_waiters_and_lookup_only(void)
{
   struct kk_device dev = {0};
   CHECK(kk_pso_cache_init(&dev.pso_cache));
   reset_mocks(false, false, false);

   /* Depth-only key (not specializable) exercises direct in-flight wait. */
   struct kk_pso_key key;
   kk_pso_key_init(&key);
   key.rast[0] = 0x44;
   key.fs[0] = 0x55;

   struct waiter_ctx w1 = { .dev = &dev, .key = key };
   struct waiter_ctx w2 = { .dev = &dev, .key = key };
   thrd_t t1, t2;
   CHECK(thrd_create(&t1, waiter_thread, &w1) == thrd_success);

   mtx_lock(&producer.lock);
   while (!producer.entered)
      cnd_wait(&producer.ready, &producer.lock);
   mtx_unlock(&producer.lock);

   /* Second blocking thread waits on same entry; lookup_only returns NOT_READY. */
   CHECK(thrd_create(&t2, waiter_thread, &w2) == thrd_success);
   struct kk_pso_request lookup = { .lookup_only = true };
   struct kk_pso_result miss = kk_pso_cache_get(&dev, &key, NULL, NULL, &lookup);
   CHECK(miss.status == VK_NOT_READY && miss.pso == NULL);

   mtx_lock(&producer.lock);
   producer.release = true;
   cnd_broadcast(&producer.ready);
   mtx_unlock(&producer.lock);

   CHECK(thrd_join(t1, NULL) == thrd_success);
   CHECK(thrd_join(t2, NULL) == thrd_success);
   CHECK(w1.result.status == VK_SUCCESS && w1.result.pso != NULL);
   CHECK(w2.result.status == VK_SUCCESS && w2.result.pso == w1.result.pso);
   CHECK(producer.calls == 1);

   kk_pso_cache_finish(&dev.pso_cache);
}

static void
test_bounded_retry_and_vi_prolog_isolation(void)
{
   struct kk_device dev = {0};
   CHECK(kk_pso_cache_init(&dev.pso_cache));
   reset_mocks(true, true, false);

   struct kk_pso_key key;
   kk_pso_key_init(&key);
   key.rast[0] = 0x77;

   /* Attempt 1 fails; entry remains retryable once. */
   struct kk_pso_result r1 = kk_pso_cache_get(&dev, &key, NULL, NULL, NULL);
   CHECK(r1.status == VK_ERROR_UNKNOWN && r1.pso == NULL);
   struct kk_pso_request lookup = { .lookup_only = true };
   struct kk_pso_result rl1 = kk_pso_cache_get(&dev, &key, NULL, NULL, &lookup);
   CHECK(rl1.status == VK_NOT_READY);

   /* Attempt 2 also fails -> terminal failure (no further retries). */
   struct kk_pso_result r2 = kk_pso_cache_get(&dev, &key, NULL, NULL, NULL);
   CHECK(r2.status == VK_ERROR_UNKNOWN && r2.pso == NULL);
   CHECK(producer.calls == 2);
   struct kk_pso_result rl2 = kk_pso_cache_get(&dev, &key, NULL, NULL, &lookup);
   CHECK(rl2.status == VK_ERROR_UNKNOWN);

   reset_mocks(true, false, false);
   struct kk_pso_result r3 = kk_pso_cache_get(&dev, &key, NULL, NULL, NULL);
   CHECK(r3.status == VK_ERROR_UNKNOWN && producer.calls == 0);

   /* Distinct vi_prolog hashes isolate entries cleanly while specializing. */
   struct kk_pso_key kp1, kp2;
   make_color_key(&kp1, MTL_PIXEL_FORMAT_R8G8B8A8_UNORM, false, 0xf);
   kp1.vi_prolog[0] = 1;
   kp2 = kp1;
   kp2.vi_prolog[0] = 2;
   CHECK(kk_pso_cache_get(&dev, &kp1, NULL, NULL, NULL).pso !=
         kk_pso_cache_get(&dev, &kp2, NULL, NULL, NULL).pso);

   kk_pso_cache_finish(&dev.pso_cache);
}

int
main(void)
{
   CHECK(mtx_init(&producer.lock, mtx_plain) == thrd_success);
   CHECK(cnd_init(&producer.ready) == thrd_success);
   CHECK(mtx_init(&specializer.lock, mtx_plain) == thrd_success);
   CHECK(cnd_init(&specializer.ready) == thrd_success);

   test_shared_base_and_hits();
   test_specialize_fallback_and_primitive_id();
   test_concurrent_waiters_and_lookup_only();
   test_bounded_retry_and_vi_prolog_isolation();

   cnd_destroy(&specializer.ready);
   mtx_destroy(&specializer.lock);
   cnd_destroy(&producer.ready);
   mtx_destroy(&producer.lock);
   return 0;
}
