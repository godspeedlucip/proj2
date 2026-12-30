"""PIDA acts inside the first three RSTAR residual blocks, before each skip."""

import torch
from torch import nn

from rstar4d.models import attach_stam
from rstar4d.models.official_stage2 import myUNet

from .attention import DeformableAttention, recompute
from .features import PriorPyramid
from .match import match
from .paths import SAM

STAM = dict(mode="joint", z_chunk_size=4, activation_checkpointing=False)


class Attention(DeformableAttention):
    def transfer(self, value, f, mapping):
        centers, probability = mapping
        result = recompute(self._transfer, value, f, centers)
        return (result * probability.reshape(-1, 1, *f.shape[-2:])).to(f.dtype)

    def forward(self, query, key, value, features):
        return self.transfer(value, features, match(query, key, self.query_chunk))


def pyramid():
    p = PriorPyramid(plane_batch=8)
    for name, layer in list(p.da.items()):
        d, v = layer.kernel.shape[:2]
        p.da[name] = Attention(v, d)
    return p


class EncoderRSTAR(myUNet):
    """DA on residual features at the input to conv2/3/4 and on their skips."""

    def forward(self, source):
        features = self.da.encode(source)
        x = source
        skips = []
        for i, enc in enumerate(reversed(features), 1):
            name = f"conv{i}"
            x = getattr(self, name)(x)
            x = getattr(self, name + "_3")(getattr(self, name + "_2")(x)) + x
            x = x + self.da(name, enc, x)
            skips.append(x)
        x = self.conv4(x)
        x = self.stam(self.conv4_3(self.conv4_2(x)) + x)
        for i, skip in enumerate(reversed(skips), 5):
            name = f"conv{i}"
            x = getattr(self, name)(x)
            x = getattr(self, name + "_3")(getattr(self, name + "_2")(torch.cat([x, skip], dim=1))) + x
        return self.conv8(x)


def encoder_host(pretrained=False):
    host = EncoderRSTAR()
    host.stage = 2
    host.profile = "official_v1"
    attach_stam(host, dict(**STAM, sam_checkpoint=str(SAM)), load_sam=pretrained)
    host.da = pyramid()
    # Reuse the original pyramid in fine-to-coarse order. Keep parameter
    # initialization order and state_dict names identical to encscratch.
    layers = host.da.da
    host.da.da = nn.ModuleDict({f"conv{i}": layers[f"conv{8 - i}"] for i in range(1, 4)})
    for layer in host.da.da.values():
        nn.init.zeros_(layer.kernel)
    if pretrained:
        host.da.load_imagenet()
    return host
