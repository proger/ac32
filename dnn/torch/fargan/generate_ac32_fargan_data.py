#!/usr/bin/env python3
import argparse
import os
import subprocess


def generate(raw_pcm, output_prefix, dump_data, mode, train_frames):
    feature_path = output_prefix + '_features.f32'
    target_path = output_prefix + '_target.s16'
    output_dir = os.path.dirname(os.path.abspath(feature_path)) or os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    env = os.environ.copy()
    if train_frames is not None:
        env['LPCNET_TRAIN_FRAMES'] = str(train_frames)

    subprocess.run([dump_data, mode, raw_pcm, feature_path, target_path], check=True, env=env)
    print(f'features: {feature_path}')
    print(f'target: {target_path}')


def main():
    parser = argparse.ArgumentParser(description='Generate FARGAN-friendly AC32 training files directly from raw 8 kHz PCM.')
    parser.add_argument('raw_pcm', help='raw/headerless signed 16-bit mono PCM at 8 kHz')
    parser.add_argument('output_prefix', help='output prefix for *_features.f32 and *_target.s16')
    parser.add_argument('--dump-data', default='./ac32/dump_data', help='path to AC32 dump_data executable')
    parser.add_argument('--mode', choices=['-qfargan-train', '-fargan-train'], default='-qfargan-train', help='AC32 dump_data FARGAN mode, default: -qfargan-train')
    parser.add_argument('--train-frames', type=int, default=None, help='optional LPCNET_TRAIN_FRAMES limit for bounded generation')
    args = parser.parse_args()

    generate(args.raw_pcm, args.output_prefix, args.dump_data, args.mode, args.train_frames)


if __name__ == '__main__':
    main()
