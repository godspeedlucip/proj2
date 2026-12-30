"""Junyun SP and SPM models, including the original ablation arms."""

import hashlib

import torch
from torch import nn

from rstar4d.models import attach_stam, create_model
from rstar4d.utils.io import read_json, sha256

from .context import FACTOR, STEPS, sample
from .encoder import STAM, encoder_host
from .marvel import ANISO_FACTOR, FUSION, OPTIONS, ImageMarvel, _delta, coordinates
from .paths import BASELINE, OUT, SAM


def _digest(items):
    h = hashlib.sha256()
    for name, x in items:
        h.update(name.encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


PARENTS = {"S": None, "P": None, "SP": None, "M": "R", "SPM": "SP"}
BATCH = 10
RATES = {"rstar": 1e-4, "stam": 2e-5, "pida": 5e-5}


def source(kind, digest):
    if kind is None:
        return None
    if kind == "R":
        assert read_json(BASELINE / "data_snapshot.json")["source"] == digest
        assert read_json(BASELINE / "status.json") == {"status": "complete", "stage": 2}
        assert read_json(BASELINE.parent / "logs/full_verify.json")["stages"][1]["epochs"] == 350
        path = BASELINE / "stage2/checkpoints/final.pt"
        checksum = sha256(path)
        assert checksum in (BASELINE.parent / "logs/weights.sha256").read_text()
        epoch = 350
    else:
        assert kind == "SP"
        folder = OUT / "full/SP"
        end = read_json(folder / "complete.json")
        assert end["converged"] and end["signature"]["data"] == digest and not end["smoke"]
        path, epoch, checksum = folder / "final.pt", end["epoch"], end["sha256"]
        assert sha256(path) == checksum
    return dict(kind=kind, path=str(path), epoch=epoch, sha256=checksum)


def host_for(kind, pretrained=False):
    if kind == "R":
        return create_model(2)
    if kind == "S":
        host = create_model(2)
        attach_stam(host, dict(**STAM, sam_checkpoint=str(SAM)), load_sam=pretrained)
        return host
    assert kind in ("SP", "P")
    # Use the encoder implementation unchanged. For the P-only arm remove STAM.
    host = encoder_host(pretrained=pretrained and kind == "SP")
    if kind == "P":
        host.stam = nn.Identity()
        if pretrained:
            host.da.load_imagenet()
    return host


def load_parent(info, digest):
    assert info == source(info["kind"], digest)
    ck = torch.load(info["path"], map_location="cpu", weights_only=True)
    model = host_for(info["kind"])
    if info["kind"] == "R":
        assert (
            ck["stage"] == 2 and ck["completed_epoch"] == 350 and ck["data_snapshot"]["source"] == digest
        )
        assert (
            ck["config"]["no_validation"]
            and ck["run_id"] == read_json(BASELINE / "run_identity.json")["run_id"]
        )
        state = ck["state_dict"]
    else:
        sig = ck["signature"]
        assert sig["job"] == "SP" and sig["data"] == digest and not ck["smoke"] and sig["parent"] is None
        assert ck["epoch"] == info["epoch"] and ck["converged"] and ck["step"] == ck["epoch"] * STEPS
        assert all(k.startswith("host.") for k in ck["model"])
        state = {k[5:]: v for k, v in ck["model"].items()}
    model.load_state_dict(state, strict=True)
    assert all(
        torch.isfinite(p).all() and torch.equal(p, state[k]) for k, p in model.state_dict().items()
    )
    return model.requires_grad_(False).eval()


class TenPhaseMarvel(ImageMarvel):
    """Keep activations for all three native patch sizes on the 48 GiB A6000."""

    def _predict(self, group, h, f, p, coords, spacing=None):
        assert len(h) == self.target_batch == 10
        pairs = list(zip(group.models, group.weights)) if group is not self.coarse else [(group, 1.0)]
        return sum(w * _delta(net, h, f, p, coords, list(range(len(h))), spacing) for net, w in pairs)


class Study(nn.Module):
    def __init__(self, job, info=None, digest=None):
        super().__init__()
        self.job = job
        self.marvel = None
        if PARENTS[job] is None:
            assert info is None
            self.host = host_for(job, pretrained=digest is not None)
        else:
            self.host = load_parent(info, digest) if info is not None else host_for(PARENTS[job])
            self.host.requires_grad_(False)
            torch.manual_seed(2026)
            self.marvel = TenPhaseMarvel(FUSION, target_batch=BATCH)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.marvel is not None:
            self.host.eval()
        else:
            if "S" in self.job:
                self.host.stam.sam.eval()
            if "P" in self.job:
                self.host.da.value.eval()
        return self

    @staticmethod
    def category(k):
        if k.startswith(("da.value.", "stam.sam.")):
            return "constant"
        if k.startswith("da."):
            return "pida"
        if k.startswith("stam."):
            return "stam"
        return "rstar"

    def groups(self):
        if self.marvel is not None:
            m = self.marvel
            for i, net in enumerate([*m.fine.models, m.coarse, *m.aniso.models]):
                yield f"marvel_{i + 1}", list(net.parameters()), OPTIONS[i]["lr"] * 0.1
        else:
            for name, rate in RATES.items():
                params = [p for k, p in self.host.named_parameters() if self.category(k) == name]
                if params:
                    yield name, params, rate

    def optimizer(self):
        groups = [dict(name=k, params=p, base_lr=rate, lr=rate) for k, p, rate in self.groups()]
        actual = [id(p) for g in groups for p in g["params"]]
        assert len(set(actual)) == len(actual) and set(actual) == {
            id(p) for p in self.parameters() if p.requires_grad
        }
        if self.marvel is not None:
            assert all(not m.training for m in self.host.modules())
            assert not any(p.requires_grad for p in self.host.parameters())
            assert set(actual) == {id(p) for p in self.marvel.parameters()}
        return torch.optim.AdamW(groups, weight_decay=1.0e-5, fused=next(self.parameters()).is_cuda)

    def hashes(self):
        if self.marvel is not None:
            return dict(
                parent=_digest(self.host.state_dict().items()),
                **{
                    k: _digest((str(i), v) for i, v in enumerate(params))
                    for k, params, _ in self.groups()
                },
            )
        state = self.host.state_dict()
        return {
            g: _digest((k, v) for k, v in state.items() if self.category(k) == g)
            for g in sorted({self.category(k) for k in state})
        }

    @torch.no_grad()
    def pooled(self, low):
        assert self.marvel is not None and not self.host.training
        f, p = low[:10], low[10]
        return self.host(torch.stack((f, p.expand_as(f)))[None])[0, 0].float()

    def forward(self, x, spacing=None, origin=None, full=None, low=None, h=None):
        if self.marvel is None:
            return self.host(x)[:, 0].float(), None
        with torch.no_grad():
            local = self.host(x)[0, 0].float()
            if h is None:
                h = self.pooled(low)
        f, p = x[0, 0], x[0, 1, 0]
        # Same native fine patch and downsampled whole-scan paths as fast_forward.
        # Both passes already include encoder PIDA in SPM.
        m = self.marvel
        shape = tuple(p.shape)
        reg = tuple(slice(o, o + k) for o, k in zip(origin, shape))
        coords = torch.as_tensor(coordinates(reg, full), device=x.device)
        coarse = m._context(h, low[:10], low[10], False)
        aniso = m._context(h, low[:10], low[10], True)
        fine = m._predict(m.fine, local, f, p, coords, spacing)
        a, b, c = m.cfg["base_scales"]
        d = (
            a * fine
            + b * sample(coarse, origin, shape, tuple(k * 4 for k in FACTOR))
            + c * sample(aniso, origin, shape, tuple(k * n for k, n in zip(FACTOR, ANISO_FACTOR)))
        )
        alpha = m.cfg["local_phase_filter"]
        prev, nxt = torch.cat([d[:1], d[:-1]]), torch.cat([d[1:], d[-1:]])
        return (local + ((1 - alpha) * d + (alpha * 0.25) * (prev + 2 * d + nxt)))[None], local[None]

    @classmethod
    def restore(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        sig = ck["signature"]
        if sig.get("marvel") and (sig["fusion"] != FUSION or sig["options"] != OPTIONS):
            raise ValueError("Checkpoint uses a different MARVEL configuration")
        net = cls(sig["job"])
        net.load_state_dict(ck["model"], strict=True)
        assert net.hashes() == ck["hashes"]
        return net.requires_grad_(False).eval()
