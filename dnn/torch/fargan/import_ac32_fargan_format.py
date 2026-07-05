#!/usr/bin/env python3
import argparse
import os

import numpy as np


def ulaw2lin(u):
    u = u.astype(np.float32) - 128
    s = np.sign(u)
    u = np.abs(u)
    return s * (32768.0 / 255.0) * (np.exp(u / 128.0 * np.log(256.0)) - 1)


def period_to_fargan_feature(period):
    period = np.clip(period.astype(np.float32), 32, 160)
    return np.log2(256.0 / period) - 1.5


def convert(ac32_features, ac32_data, output_prefix, chunk_frames):
    raw_features = np.memmap(ac32_features, dtype=np.float32, mode='r')
    if len(raw_features) % 55 != 0:
        raise ValueError(f'feature file length is not divisible by 55 floats: {ac32_features}')
    raw_features = raw_features.reshape((-1, 55))

    raw_data = np.memmap(ac32_data, dtype=np.uint8, mode='r')
    if len(raw_data) % (4 * 80) != 0:
        raise ValueError(f'data file length is not divisible by 4*80 bytes: {ac32_data}')
    raw_data = raw_data.reshape((-1, 4))

    num_frames = min(len(raw_features), len(raw_data) // 80)
    if num_frames <= 0:
        raise ValueError('no complete AC32 frames found')

    feature_path = output_prefix + '_features.f32'
    target_path = output_prefix + '_target.s16'
    os.makedirs(os.path.dirname(os.path.abspath(feature_path)), exist_ok=True)

    out_features = np.memmap(feature_path, dtype=np.float32, mode='w+', shape=(num_frames, 20))
    out_target = np.memmap(target_path, dtype=np.int16, mode='w+', shape=(num_frames * 80,))

    for start in range(0, num_frames, chunk_frames):
        stop = min(start + chunk_frames, num_frames)
        features = raw_features[start:stop]
        out_features[start:stop, :18] = features[:, :18]
        periods = np.round(0.1 + 50 * features[:, 36] + 100)
        out_features[start:stop, 18] = period_to_fargan_feature(periods)
        out_features[start:stop, 19] = features[:, 37]

        sample_start = start * 80
        sample_stop = stop * 80
        samples = raw_data[sample_start:sample_stop]
        prediction = ulaw2lin(samples[:, 1])
        excitation = ulaw2lin(samples[:, 3])
        out_target[sample_start:sample_stop] = np.round(np.clip(prediction + excitation, -32768, 32767)).astype(np.int16)

    out_features.flush()
    out_target.flush()
    print(f'frames: {num_frames}')
    print(f'features: {feature_path}')
    print(f'target: {target_path}')


def main():
    parser = argparse.ArgumentParser(description='Import AC32 LPCNet training data into FARGAN-friendly 8 kHz format.')
    parser.add_argument('ac32_features', help='AC32 feature file: 55 float32 values per 10 ms frame')
    parser.add_argument('ac32_data', help='AC32 data.u8 file: signal, prediction, in_exc, out_exc streams')
    parser.add_argument('output_prefix', help='output prefix for *_features.f32 and *_target.s16')
    parser.add_argument('--chunk-frames', type=int, default=200000, help='conversion chunk size in frames')
    args = parser.parse_args()
    convert(args.ac32_features, args.ac32_data, args.output_prefix, args.chunk_frames)


if __name__ == '__main__':
    main()
