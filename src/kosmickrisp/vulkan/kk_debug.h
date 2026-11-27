/*
 * Copyright 2025 LunarG, Inc.
 * SPDX-License-Identifier: MIT
 */
#ifndef KK_DEBUG_H
#define KK_DEBUG_H 1

enum kk_debug {
   /* Print out the NIR from the compiler */
   KK_DEBUG_NIR = 1ull << 0,
   /* Print out the generated MSL source code from the compiler */
   KK_DEBUG_MSL = 1ull << 1,
   /* Forces robustness for all shaders */
   KK_DEBUG_FORCE_ROBUSTNESS = 1ull << 2,
   /* Wait for a new vertex input layout's pipeline instead of drawing with
    * the generic one while it compiles */
   KK_DEBUG_VI_PROLOG_SYNC = 1ull << 3,
   /* Always draw dynamic vertex input with the generic pipeline */
   KK_DEBUG_VI_PROLOG_GENERIC = 1ull << 4,
   /* Log render pipeline cache hits and compilations */
   KK_DEBUG_PSO = 1ull << 5,
   /* Force dynamic vertex input prologs on all vertex shaders */
   KK_DEBUG_DYNAMIC_VI = 1ull << 6,
   /* Force separate shader compilation for monolithic pipelines */
   KK_DEBUG_PARTITION = 1ull << 7,
};

extern enum kk_debug kk_mesa_debug_flags;

#define KK_DEBUG(flag) unlikely(kk_mesa_debug_flags &KK_DEBUG_##flag)

enum kk_experimental {
   /* Advertise custom border features */
   KK_EXPERIMENTAL_CUSTOM_BORDER = 1ull << 0,
   /* Advertise image view min LOD feature */
   KK_EXPERIMENTAL_IMAGE_VIEW_MIN_LOD = 1ull << 1,
   /* Using allowGPUOptimizedContents for this format causes
    * vkCmdCopyImage() tests in CTS to fail, but it is otherwise usable */
   KK_EXPERIMENTAL_OPTIMIZE_E5B9G9R9 = 1ull << 2,
};

extern enum kk_experimental kk_mesa_experimental_flags;

#define KK_EXPERIMENTAL(flag)                                                  \
   unlikely(kk_mesa_experimental_flags &KK_EXPERIMENTAL_##flag)

extern void kk_process_debug_variable(void);

#endif /* KK_DEBUG_H */
