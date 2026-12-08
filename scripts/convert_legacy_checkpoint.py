"""
Convert SDForcer shape VAE checkpoints saved with the legacy module layout into the key layout of
`SDForcerShapeEncoder` / `SDForcerShapeDecoder`.

The encoder layout is unchanged. Decoder modules were renamed, and constant buffers that are rebuilt
at construction time are dropped.

Usage:
    python scripts/convert_legacy_checkpoint.py --src <legacy_decoder>.pt --dst decoder.pt
"""
import argparse
import torch

DECODER_RENAMES = (
    ('implicit_sdf_head.feature_expand.', 'sdf_field.corner_proj.'),
    ('implicit_sdf_head.pos_pre_mlp.', 'sdf_field.pos_proj.'),
    ('implicit_sdf_head.shared_mlp.', 'sdf_field.shared_mlp.'),
    ('implicit_sdf_head.sdf_head.', 'sdf_field.sdf_out.'),
    ('dual_context_conv.', 'context_conv.'),
    ('dual_context_proj.', 'context_proj.'),
    ('linked_ovoxel_head.', 'ovoxel_head.'),
    ('hidden_intersected_head.', 'intersected_head.'),
)

DROPPED_BUFFERS = {
    'mc_corner_coords01',
    'mc_edge_corner_idx',
    'implicit_sdf_head.query_coords',
    'implicit_sdf_head.mc_to_triposf_corner_idx',
    'implicit_sdf_head.pos_encoder.freq_bands',
}


def convert_state_dict(state_dict: dict) -> dict:
    out = {}
    for key, value in state_dict.items():
        if key in DROPPED_BUFFERS:
            continue
        for old, new in DECODER_RENAMES:
            if key.startswith(old):
                key = new + key[len(old):]
                break
        out[key] = value
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='legacy checkpoint (.pt state dict)')
    parser.add_argument('--dst', required=True, help='output path (.pt or .safetensors)')
    args = parser.parse_args()

    state_dict = torch.load(args.src, map_location='cpu', weights_only=True)
    state_dict = convert_state_dict(state_dict)
    if args.dst.endswith('.safetensors'):
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in state_dict.items()}, args.dst)
    else:
        torch.save(state_dict, args.dst)
    print(f'saved {len(state_dict)} tensors to {args.dst}')


if __name__ == '__main__':
    main()
