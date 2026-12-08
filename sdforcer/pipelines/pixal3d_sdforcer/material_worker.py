"""
Material prediction worker: albedo / metallic-roughness maps of several RGBA images with the SUPRA-Tex Qwen-Image
material adapter, loading the VAE, the text encoder and the DiT once. Per image the computation is that of
SUPRA-Tex `deployment/runtime/qwen/examples/qwen_image_21/pbr/infer.py` (native path); the outputs are packed as
`supratex.frontend.qwen_image.run` does (albedo RGB; MRA = R metallic, G roughness, B input coverage).

Run by `material.MaterialPredictor` in the SUPRA-Tex runtime environment (cwd = runtime, PYTHONPATH = runtime:deps):
  python material_worker.py --runtime R --checkpoint C --model-root M --inputs a.png b.png --outputs outA outB
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--model-root', type=Path, required=True)
    p.add_argument('--inputs', type=Path, nargs='+', required=True)
    p.add_argument('--outputs', type=Path, nargs='+', required=True)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    assert len(args.inputs) == len(args.outputs)
    sys.path.insert(0, str(args.runtime / 'examples' / 'qwen_image_21' / 'pbr'))
    import torch
    from PIL import Image
    import infer as I
    from inference_utils import PROMPT, build_model, checkpoint_component, explicit_load

    t0 = time.perf_counter()
    cfg, weights, step = I.load_checkpoint(args.checkpoint)
    os.environ['DIFFSYNTH_ATTENTION_IMPLEMENTATION'] = cfg['attention_backend']
    os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
    if cfg['deterministic_algorithms']:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(cfg['deterministic_algorithms'])
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    model_root = Path(os.path.abspath(args.model_root))
    res = cfg['resolution']
    prepared = [I.prepare_image(path, res) for path in args.inputs]

    # conditions (infer.native_conditions with the VAE / text encoder loaded once)
    from transformers import AutoProcessor
    from diffsynth.models.qwen_image_21_vae import QwenImage21VAE
    from diffsynth.models.qwen_image_21_text_encoder import QwenImage21TextEncoder
    from diffsynth.pipelines.qwen_image_21 import QwenImage21Pipeline, QwenImage21Unit_EditImageEmbedder, QwenImage21Unit_PromptEmbedder
    from diffsynth.utils.state_dict_converters.qwen_image_21_text_encoder import QwenImage21TextEncoderStateDictConverter
    processor = AutoProcessor.from_pretrained(str(model_root / 'processor'), local_files_only=True)
    processor.image_processor.size = {'shortest_edge': res ** 2, 'longest_edge': res ** 2}
    pipe = QwenImage21Pipeline(device=device, torch_dtype=torch.bfloat16)
    pipe.processor = processor
    vae = explicit_load(QwenImage21VAE, checkpoint_component(model_root, 'vae'), device, torch.bfloat16)
    pipe.vae = vae
    encoder = explicit_load(QwenImage21TextEncoder, checkpoint_component(model_root, 'text_encoder'), device,
                            torch.bfloat16, QwenImage21TextEncoderStateDictConverter)
    pipe.text_encoder = encoder
    t_load_cond = time.perf_counter()
    conditions = []
    for original, square, transform in prepared:
        with torch.inference_mode():
            edited = QwenImage21Unit_EditImageEmbedder().process(pipe, edit_image=[square], height=res, width=res,
                                                             tiled=False, tile_size=256, tile_stride=192)
            if edited['edit_image'][0].size != square.size:
                raise ValueError('native edit path changed dimensions')
            rgb = edited['edit_latents'][0]
            values = QwenImage21Unit_PromptEmbedder().process(pipe, prompt=PROMPT, edit_image=[square])
        conditions.append(I.canonical_conditions(dict(values, rgb=rgb), res))
    pipe.text_encoder = None
    del encoder, pipe
    gc.collect(); torch.cuda.empty_cache()
    t_cond = time.perf_counter()

    model = build_model(cfg | {'model_root': str(model_root)}, device)
    I.strict_load_adapter(model, weights)
    del weights
    t_dit = time.perf_counter()
    for (original, square, transform), cond, out in zip(prepared, conditions, args.outputs):
        latent, decoded = I.predict_and_decode(model, vae, cond, cfg)
        maps, _ = I.output_maps(decoded, square, original, transform, False)
        coverage = square.getchannel('A')
        if maps[1].getchannel('B').getextrema() != (255, 255):
            raise ValueError('Qwen native MR.B must be the constant 255 placeholder')
        out.mkdir(parents=True, exist_ok=True)
        maps[0].convert('RGB').save(out / 'albedo.png')
        Image.merge('RGB', (maps[1].getchannel('R'), maps[1].getchannel('G'), coverage)).save(out / 'mra.png')
    t_end = time.perf_counter()
    print(json.dumps(dict(status='complete', images=len(args.inputs), checkpoint_step=step,
                          seconds=dict(load_vae_text_encoder=round(t_load_cond - t0, 1),
                                       conditions=round(t_cond - t_load_cond, 1),
                                       load_dit=round(t_dit - t_cond, 1),
                                       predict_decode=round(t_end - t_dit, 1),
                                       total=round(t_end - t0, 1)))), flush=True)


if __name__ == '__main__':
    main()
