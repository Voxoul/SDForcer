"""
Structured latent flow model of the Pixal3D-SDForcer pipeline: SLatFlowModel (projection conditioning) with
optional extra inputs. Each extra input enters through added weights that are zero when finetuning starts from a
Pixal3D checkpoint, so the initial model reproduces Pixal3D exactly.

- base_in_channels: the input layer takes extra concat channels (texture observations) after the Pixal3D inputs.
- base_proj_in_channels: the projection layer of every block takes extra channels (cascade visibility) after the
  Pixal3D projection features; proj_in_channels = base_proj_in_channels + extra.
- ml_in_channels: multi-layer DINOv3 features (cond['proj_ml']) are added to the first `ml_target_channels`
  projection channels (the low-resolution DINOv3 features) through `ml_adapter`.

The pretrained columns of a widened layer are evaluated in a separate GEMM (`split_linear`).
"""
from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from .structured_latent_flow import SLatFlowModel
from .sparse_elastic_mixin import SparseTransformerElasticMixin
from ..modules import sparse as sp


def split_linear(weight: torch.Tensor, bias: Optional[torch.Tensor], x: torch.Tensor, base: Optional[int]) -> torch.Tensor:
    """
    F.linear(x, weight, bias) computed as linear(x[..., :base]) + linear(x[..., base:]) (bias on the first part).
    The first GEMM has the shape of the pretrained layer, so while the added columns are zero the output is
    bit-identical to the pretrained model.
    """
    if base is None or base >= weight.shape[1]:
        return F.linear(x, weight, bias)
    return F.linear(x[..., :base], weight[:, :base], bias) + F.linear(x[..., base:], weight[:, base:])


class SplitLinear(nn.Linear):
    """nn.Linear whose first `base_in_features` input columns are the pretrained layer."""
    def __init__(self, in_features, out_features, bias=True, base_in_features: Optional[int] = None):
        super().__init__(in_features, out_features, bias)
        self.base_in_features = base_in_features

    def forward(self, input):
        return split_linear(self.weight, self.bias, input, self.base_in_features)


class SplitSparseLinear(sp.SparseLinear):
    """SparseLinear whose first `base_in_features` input columns are the pretrained layer."""
    def __init__(self, in_features, out_features, bias=True, base_in_features: Optional[int] = None):
        super().__init__(in_features, out_features, bias)
        self.base_in_features = base_in_features

    def forward(self, input):
        return input.replace(split_linear(self.weight, self.bias, input.feats, self.base_in_features))


def widen_linear(old: nn.Linear, new_in: int, cls=SplitLinear) -> nn.Linear:
    """Copy of `old` with `new_in` inputs; the added columns are zero and evaluated separately."""
    new = cls(new_in, old.out_features, bias=old.bias is not None, base_in_features=old.in_features)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :old.in_features] = old.weight
        if old.bias is not None:
            new.bias.copy_(old.bias)
    return new.to(device=old.weight.device, dtype=old.weight.dtype)


class Pixal3DSDForcerSLatFlowModel(SLatFlowModel):
    def __init__(self, *args,
                 base_in_channels: Optional[int] = None,
                 base_proj_in_channels: Optional[int] = None,
                 ml_in_channels: int = 0,
                 ml_target_channels: int = 1024,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.base_in_channels = base_in_channels
        self.base_proj_in_channels = base_proj_in_channels
        if base_in_channels is not None and base_in_channels < self.in_channels:
            old = self.input_layer
            narrow = sp.SparseLinear(base_in_channels, old.out_features).to(device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                narrow.weight.copy_(old.weight[:, :base_in_channels])
                narrow.bias.copy_(old.bias)
            self.input_layer = widen_linear(narrow, self.in_channels, cls=SplitSparseLinear)
        if base_proj_in_channels is not None and base_proj_in_channels < self.proj_in_channels:
            for block in self.blocks:
                old = block.cross_attn.proj_linear
                narrow = nn.Linear(base_proj_in_channels, old.out_features).to(device=old.weight.device, dtype=old.weight.dtype)
                with torch.no_grad():
                    narrow.weight.copy_(old.weight[:, :base_proj_in_channels])
                    narrow.bias.copy_(old.bias)
                block.cross_attn.proj_linear = widen_linear(narrow, self.proj_in_channels)
        self.ml_in_channels = ml_in_channels
        self.ml_target_channels = ml_target_channels
        self.ml_adapter = None
        if ml_in_channels > 0:
            self.ml_adapter = nn.Linear(ml_in_channels, ml_target_channels)
            nn.init.zeros_(self.ml_adapter.weight)
            nn.init.zeros_(self.ml_adapter.bias)

    def forward(self, x, t, cond, concat_cond=None, **kwargs):
        if isinstance(cond, dict) and 'proj_ml' in cond:
            cond = dict(cond)
            ml = cond.pop('proj_ml')
            if self.ml_adapter is not None:
                proj = cond['proj']
                feats = proj.feats if isinstance(proj, sp.SparseTensor) else proj
                ml = ml.feats if isinstance(ml, sp.SparseTensor) else ml
                L = self.ml_target_channels
                delta = self.ml_adapter(ml.float())
                feats = torch.cat([feats[:, :L] + delta.to(feats.dtype), feats[:, L:]], dim=-1)
                cond['proj'] = proj.replace(feats) if isinstance(proj, sp.SparseTensor) else feats
        return super().forward(x, t, cond, concat_cond=concat_cond, **kwargs)


class Pixal3DSDForcerElasticSLatFlowModel(SparseTransformerElasticMixin, Pixal3DSDForcerSLatFlowModel):
    """Pixal3DSDForcerSLatFlowModel with elastic memory management (as ElasticSLatFlowModel)."""
    pass
