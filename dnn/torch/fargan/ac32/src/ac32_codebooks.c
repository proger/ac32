/* Fallback AC32 codebooks. Real AC32 training emits strong definitions in
   ceps_codebooks.c, which override these weak zero tables. */

#include <stdio.h>

#include "lpcnet_private.h"

#if defined(__GNUC__)
#define AC32_WEAK __attribute__((weak))
#else
#define AC32_WEAK
#endif

AC32_WEAK float ac32_codebook1[AC32_CODEBOOK1_SIZE*AC32_CODEBOOK1_DIM] = {0};
AC32_WEAK float ac32_codebook2[AC32_CODEBOOK2_SIZE*AC32_CODEBOOK2_DIM] = {0};
