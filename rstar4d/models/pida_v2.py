"""Multi-scale PIDA (paper Fig. 2/3, Eq. 3–7) adapted to same-scan 4D prior data.

Independent, trainable Q/K/V encoders replace the mismatched, frozen v1 feature
space. Matching, bilinear modulated sampling and confidence weighting preserve
DA's structure. Geometric bias and local fine-scale candidates are explicit
adaptations for already coregistered same-scan references.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .pida_da import modulated_sample

# (decoder XY downsample, host channels, DA channels, Q/K channels, V channels,
# search radius (0 = global), geometric sigma, maximum residual offset).
SCALES = ((4, 64, 24, 16, 16, 0, 3., 10.),
          (2, 32, 16, 12, 12, 4, 2.5, 5.),
          (1, 16, 8, 8, 8, 3, 2., 3.))


def calibrated_match(query, key, *, radius, temperature, sigma, query_chunk_size=256):
    """Top-1 index and its probability using *one* score for both operations.

    Radius zero is a full-plane search; nonzero radius uses valid local keys.
    Gaussian position logits express proximity, not a hard identity warp. All
    cosine/softmax work is float32, including under mixed precision. The
    discrete index is non-differentiable but its selected probability is not.
    """
    if query.shape != key.shape or query.ndim != 4:
        raise ValueError('Q/K must share N,C,H,W')
    n, c, h, w = query.shape
    if radius < 0 or temperature <= 0 or sigma <= 0:
        raise ValueError('Invalid calibration/search parameters')
    with torch.autocast(device_type=query.device.type, enabled=False):
        q = F.normalize(query.float(), dim=1, eps=1e-6)
        k = F.normalize(key.float(), dim=1, eps=1e-6)
        pos = torch.arange(h*w, device=q.device)
        y, x = pos//w, pos%w
        if radius:
            d = torch.arange(-radius, radius+1, device=q.device)
            dy, dx = torch.meshgrid(d, d, indexing='ij')
            dy, dx = dy.reshape(-1), dx.reshape(-1)
            points = len(dy)
            # [N,C,K,H*W]; no full-resolution HW x HW matrix.
            keys = F.unfold(k, kernel_size=2*radius+1, padding=radius).reshape(n,c,points,h*w)
            logits = (q.reshape(n,c,1,h*w)*keys).sum(1)*temperature
            logits = logits - ((dy.square()+dx.square()).float()/(2*sigma*sigma))[None,:,None]
            yy, xx = y[None,:]+dy[:,None], x[None,:]+dx[:,None]
            valid = (yy>=0)&(yy<h)&(xx>=0)&(xx<w)
            logits = logits.masked_fill(~valid[None], float('-inf'))
            local = logits.argmax(1, keepdim=True)
            strength = logits.softmax(1).gather(1,local).squeeze(1)
            indices = (yy*w+xx).unsqueeze(0).expand(n,-1,-1).gather(1,local).squeeze(1)
            return indices, strength
        q = q.flatten(2).transpose(1,2)
        k = k.flatten(2)
        indices, strengths = [], []
        chunk = query_chunk_size or h*w
        for start in range(0,h*w,chunk):
            stop = min(start+chunk,h*w)
            dist = (y[start:stop,None]-y[None,:]).square() + (x[start:stop,None]-x[None,:]).square()
            logits = (q[:,start:stop]@k)*temperature - dist.float()[None]/(2*sigma*sigma)
            best = logits.argmax(-1,keepdim=True)
            indices.append(best.squeeze(-1))
            strengths.append(logits.softmax(-1).gather(-1,best).squeeze(-1))
        return torch.cat(indices,1), torch.cat(strengths,1)


def _encoder(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels,out_channels,3,padding=1),
                         nn.LeakyReLU(.1), nn.Conv2d(out_channels,out_channels,3,padding=1))


class PriorAttentionScale(nn.Module):
    def __init__(self, spec, temperature, query_chunk_size):
        super().__init__()
        _, channels, out_ch, match_ch, value_ch, self.radius, self.sigma, self.offset_scale = spec
        self.temperature = temperature
        self.query_chunk_size = query_chunk_size
        self.q_encoder = _encoder(1,match_ch)
        # Equal initial coordinates, independent parameters thereafter.
        self.k_encoder = copy.deepcopy(self.q_encoder)
        self.q_context = nn.Conv2d(channels,match_ch,1)
        nn.init.zeros_(self.q_context.weight); nn.init.zeros_(self.q_context.bias)
        # Keep the actual prior intensity as one value channel, plus learned textures.
        self.v_encoder = _encoder(1,value_ch-1)
        self.offset = nn.Conv2d(channels+value_ch,18,3,padding=1)
        self.mask = nn.Conv2d(channels+value_ch,9,3,padding=1)
        nn.init.zeros_(self.offset.weight); nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.mask.weight); nn.init.zeros_(self.mask.bias)
        self.kernel = nn.Parameter(torch.empty(out_ch,value_ch,3,3))
        nn.init.kaiming_uniform_(self.kernel,a=math.sqrt(5))
        self.out_channels = out_ch

    def forward(self, target, prior, features):
        q = self.q_encoder(target) + self.q_context(features)
        k = self.k_encoder(prior)
        v = torch.cat((prior.to(features.dtype), self.v_encoder(prior)),dim=1)
        centers, strength = calibrated_match(q,k,radius=self.radius,temperature=self.temperature,
                                              sigma=self.sigma,query_chunk_size=self.query_chunk_size)
        coarse = v.flatten(2).gather(2,centers.unsqueeze(1).expand(-1,v.shape[1],-1)).reshape_as(v)
        context = torch.cat((coarse,features),dim=1)
        offsets = self.offset_scale*self.offset(context).tanh()
        masks = self.mask(context).sigmoid()
        result = modulated_sample(v,centers,offsets,masks,self.kernel)
        return (result.float()*strength.reshape(-1,1,*result.shape[-2:])).to(result.dtype)


class PyramidPIDA(nn.Module):
    """Three decoder scales; F already carries STAM's cross-phase context."""
    version = 2
    fusion = 'concat'

    def __init__(self, temperature=12., query_chunk_size=256, plane_batch_size=4):
        super().__init__()
        self.query_chunk_size = query_chunk_size
        self.plane_batch_size = plane_batch_size
        self.scales = nn.ModuleDict({str(spec[0]):PriorAttentionScale(spec,temperature,query_chunk_size)
                                     for spec in SCALES})

    def forward_scale(self, source, features, scale):
        block = self.scales[str(scale)]
        b,c,t,z,h,w = features.shape
        # The host downsamples Z by two at conv1; physical source grid is shared.
        target = F.avg_pool3d(source[:,0], (2,scale,scale))
        prior = F.avg_pool3d(source[:,1,0:1], (2,scale,scale)).expand(-1,t,-1,-1,-1)
        if target.shape != (b,t,z,h,w) or prior.shape != target.shape:
            raise ValueError('PIDA pyramid shape differs from host decoder')
        targets = target.reshape(-1,1,h,w)
        priors = prior.reshape(-1,1,h,w)
        fs = features.permute(0,2,3,1,4,5).reshape(-1,c,h,w)
        block.query_chunk_size = self.query_chunk_size
        group = self.plane_batch_size or len(fs)
        use_ckpt = self.training and torch.is_grad_enabled()
        out = []
        for inputs in zip(targets.split(group),priors.split(group),fs.split(group)):
            if use_ckpt:
                out.append(checkpoint(block,*inputs,use_reentrant=False,preserve_rng_state=False))
            else:
                out.append(block(*inputs))
        return torch.cat(out).reshape(b,t,z,block.out_channels,h,w).permute(0,3,1,2,4,5).contiguous()
