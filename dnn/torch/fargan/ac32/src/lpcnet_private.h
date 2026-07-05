#ifndef LPCNET_PRIVATE_H
#define LPCNET_PRIVATE_H

#include "common.h"
#include "freq.h"
#include "lpcnet.h"
#include "nnet_data.h"
#include "celt_lpc.h"

#define BITS_PER_CHAR 8

#define PITCH_MIN_PERIOD 20
#define PITCH_MAX_PERIOD 256

#define AC32_PITCH_SEARCH_MIN_PERIOD 20
#define AC32_PITCH_SEARCH_MAX_PERIOD 160
#define AC32_PITCH_STORE_MIN_PERIOD 32
#define AC32_PITCH_STORE_MAX_PERIOD 160
#define AC32_PITCH_STORE_BITS 5
#define AC32_PITCH_STORE_LEVELS (1 << AC32_PITCH_STORE_BITS)

#define PITCH_FRAME_SIZE 320
#define PITCH_BUF_SIZE (PITCH_MAX_PERIOD+PITCH_FRAME_SIZE)

#define AC32_CODEBOOK1_BITS 8
#define AC32_CODEBOOK2_BITS 7
#define AC32_CODEBOOK1_SIZE (1 << AC32_CODEBOOK1_BITS)
#define AC32_CODEBOOK2_SIZE (1 << AC32_CODEBOOK2_BITS)
#define AC32_CODEBOOK1_DIM ((NB_BANDS_1 + 1)/2)
#define AC32_CODEBOOK2_DIM (NB_BANDS_1 - AC32_CODEBOOK1_DIM)

#define FORBIDDEN_INTERP 7

#define FEATURES_DELAY (FEATURE_CONV1_DELAY + FEATURE_CONV2_DELAY)

struct LPCNetState {
    NNetState nnet;
    int last_exc;
    float last_sig[LPC_ORDER];
    float old_input[FEATURES_DELAY][FEATURE_CONV2_OUT_SIZE];
    float old_lpc[FEATURES_DELAY][LPC_ORDER];
    float old_gain[FEATURES_DELAY];
    int frame_count;
    float deemph_mem;
};

struct LPCNetDecState {
    LPCNetState lpcnet_state;
    float vq_mem[NB_BANDS];
};

struct LPCNetEncState{
  float analysis_mem[OVERLAP_SIZE];
  float mem_preemph;
  int pcount;
  float pitch_mem[LPC_ORDER];
  float pitch_filt;
  float xc[10][PITCH_MAX_PERIOD+1];
  float frame_weight[10];
  float exc_buf[PITCH_BUF_SIZE];
  float pitch_max_path[2][PITCH_MAX_PERIOD];
  float pitch_max_path_all;
  int best_i;
  float last_gain;
  int last_period;
  float lpc[LPC_ORDER];
  float vq_mem[NB_BANDS];
  float features[4][NB_TOTAL_FEATURES];
  float sig_mem[LPC_ORDER];
  int exc_mem;
};


extern float ac32_codebook1[];
extern float ac32_codebook2[];

void preemphasis(float *y, float *mem, const float *x, float coef, int N);

void process_superframe(LPCNetEncState *st, unsigned char *buf, FILE *ffeat, int encode, int quantize);

void compute_frame_features(LPCNetEncState *st, const float *in);

void decode_packet(float features[4][NB_TOTAL_FEATURES], float *vq_mem, const unsigned char buf[LPCNET_COMPRESSED_SIZE]);

#endif
