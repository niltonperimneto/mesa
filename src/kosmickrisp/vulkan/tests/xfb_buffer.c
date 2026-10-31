/*
 * Copyright 2026 Nilton Perim Neto
 * SPDX-License-Identifier: MIT
 */

#include "poly/geometry.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition)                                                       \
   do {                                                                        \
      if (!(condition)) {                                                      \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

int
main(void)
{
   CHECK(poly_xfb_buffer_primitives(0, 16, 16, 0, 1) == 0);
   CHECK(poly_xfb_buffer_primitives(48, 16, 16, 0, 3) == 1);
   CHECK(poly_xfb_buffer_primitives(47, 16, 16, 0, 3) == 0);
   CHECK(poly_xfb_buffer_primitives(48, 16, 16, 49, 3) == 0);
   CHECK(poly_xfb_buffer_primitives(48, 16, 16, 16, 1) == 2);
   CHECK(poly_xfb_buffer_primitives(0x7fffffffu, 16, 16, 0, 1) == 134217727u);
   CHECK(poly_xfb_buffer_primitives(0x80000000u, 16, 16, 0, 1) == 134217728u);
   CHECK(poly_xfb_buffer_primitives(0x80001000u, 16, 16, 0, 1) == 134217984u);
   CHECK(poly_xfb_buffer_primitives(UINT32_MAX, 16, 16, 0, 1) == 268435455u);
   CHECK(poly_xfb_buffer_primitives(UINT32_MAX, 16, 16, UINT32_MAX, 1) == 0);
   CHECK(poly_xfb_buffer_primitives(0, 16, 32, UINT32_MAX, 1) == 0);
   return 0;
}