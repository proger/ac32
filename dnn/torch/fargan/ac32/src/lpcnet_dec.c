/* Copyright (c) 2017-2019 Mozilla */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "kiss_fft.h"
#include "common.h"
#include <math.h>
#include "freq.h"
#include "pitch.h"
#include "arch.h"
#include "celt_lpc.h"
#include <assert.h>
#include "lpcnet_private.h"
#include "lpcnet.h"


typedef struct {
    int byte_pos;
    int bit_pos;
    int max_bytes;
    const unsigned char *chars;
} unpacker;

void bits_unpacker_init(unpacker *bits, const unsigned char *buf, int size) {
  bits->byte_pos = 0;
  bits->bit_pos = 0;
  bits->max_bytes = size;
  bits->chars = buf;
}

unsigned int bits_unpack(unpacker *bits, int nb_bits) {
  unsigned int d=0;
  while(nb_bits)
  {
    if (bits->byte_pos == bits->max_bytes) {
      fprintf(stderr, "something went horribly wrong\n");
      return 0;
    }
    d<<=1;
    d |= (bits->chars[bits->byte_pos]>>(BITS_PER_CHAR-1 - bits->bit_pos))&1;
    bits->bit_pos++;
    if (bits->bit_pos==BITS_PER_CHAR)
    {
      bits->bit_pos=0;
      bits->byte_pos++;
    }
    nb_bits--;
  }
  return d;
}

static void ac32_decode_spectral(float *cepstrum, int spectral_vq)
{
  int i;
  int id0 = spectral_vq >> AC32_CODEBOOK2_BITS;
  int id1 = spectral_vq & (AC32_CODEBOOK2_SIZE - 1);
  for (i=0; i<AC32_CODEBOOK1_DIM; i++) cepstrum[i+1] = ac32_codebook1[id0*AC32_CODEBOOK1_DIM + i];
  for (i=0; i<AC32_CODEBOOK2_DIM; i++) cepstrum[AC32_CODEBOOK1_DIM+i+1] = ac32_codebook2[id1*AC32_CODEBOOK2_DIM + i];
}

static void ac32_apply_mode(float features[4][NB_TOTAL_FEATURES], const float *mem, int mode)
{
  int i;
  float curr[NB_BANDS];
  RNN_COPY(curr, features[3], NB_BANDS);
  for (i=0; i<NB_BANDS; i++) {
    switch (mode) {
      case 0:
        features[0][i] = curr[i];
        features[1][i] = curr[i];
        features[2][i] = curr[i];
        features[3][i] = curr[i];
        break;
      case 2:
        features[0][i] = mem[i];
        features[1][i] = .25f*mem[i] + .75f*curr[i];
        features[2][i] = curr[i];
        features[3][i] = curr[i];
        break;
      case 1:
      default:
        features[0][i] = .75f*mem[i] + .25f*curr[i];
        features[1][i] = .50f*mem[i] + .50f*curr[i];
        features[2][i] = .25f*mem[i] + .75f*curr[i];
        features[3][i] = curr[i];
        break;
    }
  }
}

void decode_packet(float features[4][NB_TOTAL_FEATURES], float *vq_mem, const unsigned char buf[LPCNET_COMPRESSED_SIZE])
{
  int c0_id;
  int pitch_period;
  int pitch_mod;
  int corr_id;
  int spectral_vq;
  int mode;
  
  int i;
  int sub;
  float frame_corr;
  ;
  unpacker bits;
  
  bits_unpacker_init(&bits, buf, LPCNET_COMPRESSED_SIZE);
  pitch_period = bits_unpack(&bits, 5);
  pitch_mod = bits_unpack(&bits, 2);
  corr_id = bits_unpack(&bits, 2);
  c0_id = bits_unpack(&bits, 6);
  spectral_vq = bits_unpack(&bits, 15);
  mode = bits_unpack(&bits, 2);

  
  for (i=0;i<4;i++) RNN_CLEAR(&features[i][0], NB_TOTAL_FEATURES);

  frame_corr = corr_id/3.f;
  for (sub=0;sub<4;sub++) {
    float slope;
    float p = AC32_PITCH_STORE_MIN_PERIOD*pow((float)AC32_PITCH_STORE_MAX_PERIOD/AC32_PITCH_STORE_MIN_PERIOD, pitch_period/(float)(AC32_PITCH_STORE_LEVELS-1));
    slope = pitch_mod == 1 ? -1.f/32.f : pitch_mod == 2 ? 1.f/32.f : 0;
    p *= 1 + slope*(2*sub-3);
    features[sub][2*NB_BANDS] = .02*(p-100);
    features[sub][2*NB_BANDS + 1] = frame_corr-.5;
  }
  
  features[3][0] = (c0_id-32)/4.;
  ac32_decode_spectral(features[3], spectral_vq);
  ac32_apply_mode(features, vq_mem, mode);

  RNN_COPY(vq_mem, &features[3][0], NB_BANDS);
}
