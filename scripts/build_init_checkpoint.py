"""
Build the initialization checkpoint of the SDForcer shape VAE from the official TRELLIS.2 shape VAE.

Mapping:
    - every trunk tensor with the same name and shape is copied;
    - encoder input_layer.weight: the 6 O-Voxel input columns are copied, the 8 corner-UDF input columns keep
      their random initialization;
    - decoder intersected_head <- official output_layer rows 3:6 (intersection logits);
    - the official dual-vertex / split-weight rows of output_layer are not used; the SDF field, context and
      ovoxel heads keep their random initialization.

The outputs are complete state dicts that can be used as `finetune_ckpt` in the training config.

Usage:
    python scripts/build_init_checkpoint.py \
        --config configs/scvae/sdforcer_shape_vae_f16c32_512.json \
        --output_dir results/pretrained/sdforcer_shape_vae_init
"""
import os
import sys
import json
import argparse
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sdforcer import models


def load_source(path: str) -> dict:
    """Load a safetensors state dict from a local file or a Hugging Face path `<user>/<repo>/<file>`."""
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        parts = path.split('/')
        path = hf_hub_download(f'{parts[0]}/{parts[1]}', '/'.join(parts[2:]))
    return load_file(path, device='cpu')


def build(model_config: dict, source: dict, seed: int, component: str) -> dict:
    torch.manual_seed(seed)
    model = getattr(models, model_config['name'])(**model_config['args'])
    target = {k: v.detach().clone() for k, v in model.state_dict().items()}

    copied, skipped = [], []
    for key, value in source.items():
        if key in target and target[key].shape == value.shape:
            target[key].copy_(value.to(target[key].dtype))
            copied.append(key)
        elif component == 'encoder' and key == 'input_layer.weight':
            num_source_channels = value.shape[1]
            target[key][:, :num_source_channels].copy_(value.to(target[key].dtype))
            copied.append(f'{key}[:, :{num_source_channels}]')
        else:
            skipped.append(key)

    if component == 'decoder':
        target['intersected_head.weight'].copy_(source['output_layer.weight'][3:6].to(target['intersected_head.weight'].dtype))
        target['intersected_head.bias'].copy_(source['output_layer.bias'][3:6].to(target['intersected_head.bias'].dtype))
        copied.append('intersected_head <- output_layer[3:6]')

    print(f'{component}: {len(target)} target tensors, {len(copied)} initialized from source, '
          f'skipped source tensors: {skipped}')
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/scvae/sdforcer_shape_vae_f16c32_512.json')
    parser.add_argument('--source_encoder', type=str, default='microsoft/TRELLIS.2-4B/ckpts/shape_enc_next_dc_f16c32_fp16.safetensors')
    parser.add_argument('--source_decoder', type=str, default='microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16.safetensors')
    parser.add_argument('--output_dir', type=str, default='results/pretrained/sdforcer_shape_vae_init')
    parser.add_argument('--seed', type=int, default=0, help='seed of the random initialization (decoder uses seed + 1)')
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)
    os.makedirs(args.output_dir, exist_ok=True)
    for i, (component, source_path) in enumerate([('encoder', args.source_encoder), ('decoder', args.source_decoder)]):
        state_dict = build(config['models'][component], load_source(source_path), args.seed + i, component)
        torch.save(state_dict, os.path.join(args.output_dir, f'{component}.pt'))
    print(f'saved to {args.output_dir}')


if __name__ == '__main__':
    main()
