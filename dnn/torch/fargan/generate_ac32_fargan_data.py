#!/usr/bin/env python3
import argparse
import os
import subprocess
import tempfile

from import_ac32_fargan_format import convert


def generate(raw_pcm, output_prefix, dump_data, mode, train_frames, chunk_frames, keep_temp):
    output_dir = os.path.dirname(os.path.abspath(output_prefix)) or os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    temp_context = tempfile.TemporaryDirectory(prefix='.ac32_fargan_', dir=output_dir)
    temp_dir = temp_context.name
    tmp_features = os.path.join(temp_dir, 'ac32_features.f32')
    tmp_data = os.path.join(temp_dir, 'ac32_data.u8')

    env = os.environ.copy()
    if train_frames is not None:
        env['LPCNET_TRAIN_FRAMES'] = str(train_frames)

    try:
        subprocess.run([dump_data, mode, raw_pcm, tmp_features, tmp_data], check=True, env=env)
        convert(tmp_features, tmp_data, output_prefix, chunk_frames)
        if keep_temp:
            kept_features = output_prefix + '_ac32_55f.f32'
            kept_data = output_prefix + '_ac32_data.u8'
            os.replace(tmp_features, kept_features)
            os.replace(tmp_data, kept_data)
            print(f'ac32_features: {kept_features}')
            print(f'ac32_data: {kept_data}')
    finally:
        if keep_temp:
            temp_context.cleanup()
        else:
            temp_context.cleanup()


def main():
    parser = argparse.ArgumentParser(description='Generate FARGAN-friendly AC32 training files directly from raw 8 kHz PCM.')
    parser.add_argument('raw_pcm', help='raw/headerless signed 16-bit mono PCM at 8 kHz')
    parser.add_argument('output_prefix', help='output prefix for *_features.f32 and *_target.s16')
    parser.add_argument('--dump-data', default='./ac32/dump_data', help='path to AC32 dump_data executable')
    parser.add_argument('--mode', choices=['-qtrain', '-train'], default='-qtrain', help='AC32 dump_data mode, default: -qtrain')
    parser.add_argument('--train-frames', type=int, default=None, help='optional LPCNET_TRAIN_FRAMES limit for bounded generation')
    parser.add_argument('--chunk-frames', type=int, default=200000, help='conversion chunk size in frames')
    parser.add_argument('--keep-temp', action='store_true', help='also keep intermediate AC32 55-float/u8 files')
    args = parser.parse_args()

    generate(args.raw_pcm, args.output_prefix, args.dump_data, args.mode, args.train_frames, args.chunk_frames, args.keep_temp)


if __name__ == '__main__':
    main()
