/* Copyright (c) 2026 */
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

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "arch.h"
#include "fargan.h"
#include "freq.h"
#include "lpcnet.h"
#include "os_support.h"

#ifdef USE_WEIGHTS_FILE
# if __unix__
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
static void *load_blob(const char *filename, int *len)
{
    int fd;
    void *data;
    struct stat st;
    if (stat(filename, &st)) {
        *len = 0;
        return NULL;
    }
    *len = st.st_size;
    fd = open(filename, O_RDONLY);
    if (fd < 0) {
        *len = 0;
        return NULL;
    }
    data = mmap(NULL, *len, PROT_READ, MAP_SHARED, fd, 0);
    if (data == MAP_FAILED) {
        *len = 0;
        data = NULL;
    }
    close(fd);
    return data;
}
static void free_blob(void *blob, int len)
{
    if (blob) munmap(blob, len);
    (void)len;
}
# else
static void *load_blob(const char *filename, int *len)
{
    FILE *file;
    void *data;
    file = fopen(filename, "rb");
    if (file == NULL) {
        *len = 0;
        return NULL;
    }
    fseek(file, 0L, SEEK_END);
    *len = ftell(file);
    fseek(file, 0L, SEEK_SET);
    if (*len <= 0) {
        fclose(file);
        *len = 0;
        return NULL;
    }
    data = malloc(*len);
    if (data == NULL) {
        fclose(file);
        *len = 0;
        return NULL;
    }
    *len = fread(data, 1, *len, file);
    fclose(file);
    return data;
}
static void free_blob(void *blob, int len)
{
    free(blob);
    (void)len;
}
# endif
#endif

static void usage(const char *argv0)
{
    fprintf(stderr, "usage: %s <features.f32> [seconds]\n", argv0);
    fprintf(stderr, "       seconds defaults to 10.0\n");
    exit(1);
}

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9*ts.tv_nsec;
}

static float *load_features(const char *filename, int *nb_frames)
{
    FILE *file;
    long size;
    size_t ret;
    float *features;

    file = fopen(filename, "rb");
    if (file == NULL) {
        fprintf(stderr, "Can't open %s: %s\n", filename, strerror(errno));
        exit(1);
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fprintf(stderr, "Can't seek %s\n", filename);
        exit(1);
    }
    size = ftell(file);
    if (size < 0) {
        fprintf(stderr, "Can't determine size of %s\n", filename);
        exit(1);
    }
    rewind(file);
    if (size % (long)(NB_FEATURES*sizeof(float)) != 0) {
        fprintf(stderr, "%s is not a whole number of %d-float feature frames\n", filename, NB_FEATURES);
        exit(1);
    }
    *nb_frames = size/(NB_FEATURES*sizeof(float));
    if (*nb_frames < 1) {
        fprintf(stderr, "%s contains no feature frames\n", filename);
        exit(1);
    }
    features = malloc((size_t)size);
    if (features == NULL) {
        fprintf(stderr, "out of memory loading %s\n", filename);
        exit(1);
    }
    ret = fread(features, 1, (size_t)size, file);
    fclose(file);
    if (ret != (size_t)size) {
        fprintf(stderr, "short read from %s\n", filename);
        exit(1);
    }
    return features;
}

int main(int argc, char **argv)
{
    FARGANState fargan;
    float *features;
    float cont_features[5*NB_FEATURES];
    float zeros[FARGAN_CONT_SAMPLES] = {0};
    float pcm[FARGAN_FRAME_SIZE];
    double audio_seconds = 10.0;
    double sample_rate;
    double target_samples;
    double elapsed;
    double start;
    int nb_frames;
    int frames_to_synthesize;
    int i;

#ifdef USE_WEIGHTS_FILE
    int len;
    void *data;
#endif

    if (argc != 2 && argc != 3) usage(argv[0]);
    if (argc == 3) {
        char *endptr;
        audio_seconds = strtod(argv[2], &endptr);
        if (*endptr != '\0' || audio_seconds <= 0) usage(argv[0]);
    }

    features = load_features(argv[1], &nb_frames);
    fargan_init(&fargan);
#ifdef USE_WEIGHTS_FILE
    data = load_blob("weights_blob.bin", &len);
    if (data == NULL) {
        fprintf(stderr, "Can't open blob file weights_blob.bin\n");
        exit(1);
    }
    if (fargan_load_model(&fargan, data, len) != 0) {
        fprintf(stderr, "failed to load FARGAN model from weights_blob.bin\n");
        exit(1);
    }
#endif

    for (i = 0; i < 5; i++) {
        OPUS_COPY(&cont_features[i*NB_FEATURES], &features[(i % nb_frames)*NB_FEATURES], NB_FEATURES);
    }
    fargan_cont(&fargan, zeros, cont_features);

    sample_rate = 100.0*FARGAN_FRAME_SIZE;
    target_samples = audio_seconds*sample_rate;
    frames_to_synthesize = (int)ceil(target_samples/FARGAN_FRAME_SIZE);

    start = now_seconds();
    for (i = 0; i < frames_to_synthesize; i++) {
        const float *frame_features = &features[(i % nb_frames)*NB_FEATURES];
        fargan_synthesize(&fargan, pcm, frame_features);
    }
    elapsed = now_seconds() - start;

    printf("frames: %d\n", frames_to_synthesize);
    printf("samples: %d\n", frames_to_synthesize*FARGAN_FRAME_SIZE);
    printf("audio_seconds: %.6f\n", frames_to_synthesize*FARGAN_FRAME_SIZE/sample_rate);
    printf("elapsed_seconds: %.6f\n", elapsed);
    printf("real_time_factor: %.6f\n", elapsed/(frames_to_synthesize*FARGAN_FRAME_SIZE/sample_rate));

#ifdef USE_WEIGHTS_FILE
    free_blob(data, len);
#endif
    free(features);
    return 0;
}
