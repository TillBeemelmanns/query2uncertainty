"""Convert a checkpoint trained without spectral normalization for a model with it.

The spectral-norm model of the given config (use_spectral_norm=True) stores the normalized
weights as ``<module>.parametrizations.weight.original``. This script builds that model, finds
these keys and renames the matching ``<module>.weight`` entries of the input checkpoint, so the
conversion always matches the modules the detector actually normalizes. The power-iteration
buffers (``_u``, ``_v``) are not in the input and are initialized when the model is built.
The output (a plain state dict) is the load_from of the spectral-norm training.

Usage:
  python tools/spectral_norm_from_config.py <sn_config> <input.pth> <output.pth>
"""
import argparse

import torch
from mmengine.config import Config

from mmdet3d.registry import MODELS
from mmdet3d.utils import register_all_modules

SUFFIX = '.parametrizations.weight.original'


def main():
    parser = argparse.ArgumentParser(description='Rename weights for a spectral-norm model')
    parser.add_argument('config', help='config of the spectral-norm model (use_spectral_norm=True)')
    parser.add_argument('input_path', help='checkpoint without spectral normalization')
    parser.add_argument('output_path', help='converted state dict')
    args = parser.parse_args()

    register_all_modules()
    cfg = Config.fromfile(args.config)  # also runs custom_imports
    sn_keys = [k for k in MODELS.build(cfg.model).state_dict() if k.endswith(SUFFIX)]

    ckpt = torch.load(args.input_path, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)

    for new_key in sn_keys:
        old_key = new_key[:-len(SUFFIX)] + '.weight'
        if old_key not in state_dict:
            raise KeyError(f'{old_key} not in {args.input_path}')
        state_dict[new_key] = state_dict.pop(old_key)
        print(f'  {old_key} -> {new_key}')

    print(f'Renamed {len(sn_keys)} weights, saving to {args.output_path}')
    torch.save(state_dict, args.output_path)


if __name__ == '__main__':
    main()
