"""Matched supervised and adversarial fine-tunes. Outputs use the original network's state_dict."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import tifffile as tf
from alignment import Critic, prior_features, alignment_loss, critic_step, prior_only_optimizer
from study import (SOURCE, PUBLIC_REL, REAL, SIM, CASE, TEST_Z, HCase, get_network, fingerprint,
                   normalized, patch)


def run(args, weight, tag, cases, targets):
    torch.manual_seed(args.seed)
    supervised_rng, domain_rng = [np.random.default_rng(s) for s in (args.seed, args.seed+1)]
    path = args.code / PUBLIC_REL if args.public else args.checkpoint
    net, norm, loss_cfg = get_network(args.code, path, args.public, args.device)
    from rstar4d.models.model import forward_volume
    from rstar4d.training.losses import compute_loss
    opt, hook = prior_only_optimizer(net, args.lr)
    w = net.conv1.conv1.weight
    initial = {n: v.detach().cpu().clone() for n,v in net.state_dict().items()}
    critic = Critic(size=args.side).to(args.device)
    opt_d = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, betas=(0.,.9))
    record = []

    def random_feature_pair():
        def one(volumes):
            patches = []
            for _ in range(args.domain_batch):
                v = volumes[int(domain_rng.integers(len(volumes)))]
                sl = patch(v.shape, domain_rng, args.depth, args.side)
                patches.append(v[sl])
            return prior_features(net, normalized(np.stack(patches), norm, args.device))
        return one([c.prior for c in cases]), one(targets)

    def magnitude(loss):
        return torch.autograd.grad(loss, w, retain_graph=True)[0][:,1].norm().item()

    for i in range(1, args.steps+1):
        log = dict(step=i)
        diagnostic = i in (1,args.steps) or not i%20
        if weight:
            for _ in range(args.ncritic):
                with torch.no_grad():
                    s, r = random_feature_pair()
                gap, gp = critic_step(critic, opt_d, s, r, args.gp)
            log.update(critic_gap=gap.item(), gp=gp.item())
        opt.zero_grad(set_to_none=True)
        c = cases[int(supervised_rng.integers(len(cases)))]
        sl = patch(c.prior.shape, supervised_rng, args.depth, args.side)
        x, gt, mask = c.batch(sl, norm, args.device)
        y = forward_volume(net, x)
        recon = compute_loss(y, gt, mask, 2, loss_cfg)["total"]
        log.update(case=c.name, zyx=[a.start for a in sl], recon=recon.item())
        loss = recon
        if weight:
            align = alignment_loss(critic, *random_feature_pair())
            loss = recon + weight*align
            log["align"] = align.item()
            if diagnostic:
                log.update(grad_recon=magnitude(recon), grad_align_weighted=magnitude(weight*align))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training objective")
        loss.backward()
        if not torch.isfinite(w.grad).all() or w.grad[:,0].count_nonzero().item():
            raise FloatingPointError("Invalid or unmasked gradient")
        opt.step()
        record.append(log)
        if diagnostic:
            print(tag, log, flush=True)
    hook.remove()
    key = "conv1.conv1.weight"
    after = {n:v.detach().cpu() for n,v in net.state_dict().items()}
    changed = [n for n,v in after.items() if not torch.equal(initial[n], v)]
    if changed != [key] or not torch.equal(initial[key][:,0],after[key][:,0]):
        raise AssertionError("Unexpected state change: "+repr(changed))
    # Save a standard inference checkpoint, without inherited optimizer/EMA state.
    export = dict(schema_version=1, checkpoint_kind="weights", state_dict=after, stage=2,
                  model_profile=net.profile, normalization=norm,
                  intensity_domain="mu", config={"loss":loss_cfg})
    if not args.public:
        original = torch.load(path, map_location="cpu", weights_only=True)
        for k in ("config","stam","pida_da","initialization","calibration_application",
                  "split","temporal_topologies"):
            if k in original:
                export[k] = original[k]
    export["adaptation"] = dict(base_sha256=fingerprint(path), public=args.public, weight=weight,
                                steps=args.steps, seed=args.seed, changed=changed, input_channel=1)
    torch.save(export, args.out / f"{tag}.pt")
    (args.out / f"{tag}.json").write_text(json.dumps(record, indent=2,allow_nan=False),encoding="utf-8")
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--public", action="store_true", help="Explicitly use respiratory Stage II")
    group.add_argument("--checkpoint", type=Path, help="Versioned Stage II model")
    p.add_argument("--code", type=Path, default=SOURCE)
    p.add_argument("--source", type=Path, default=SIM)
    p.add_argument("--cases", nargs="+", default=[CASE] if CASE else None,
                   required=not CASE, help="Relative paths below h_pair")
    p.add_argument("--target", nargs="+", type=Path, default=[REAL], help="Unique unpaired ZYX priors")
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=1e-4)
    p.add_argument("--ncritic", type=int, default=5)
    p.add_argument("--gp", type=float, default=10.)
    p.add_argument("--weight", type=float, default=.01)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--side", type=int, default=64)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--domain-batch", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (min(args.depth,args.steps,args.ncritic,args.domain_batch,args.gp,args.weight) <= 0
            or args.depth%2 or args.side%8 or not 16 <= args.side <= 256):
        p.error("Invalid patch or training parameters")
    if args.out.exists() and any(args.out.iterdir()):
        p.error("Use a new output directory")
    torch.set_num_threads(4)
    cases = [HCase(args.source, k) for k in args.cases]
    targets = [tf.imread(p) for p in args.target]
    if any(p.shape != (256,288,288) or p.dtype != np.float32 or not np.isfinite(p).all()
           for p in targets+[v.prior for v in cases]):
        p.error("Expected finite float32 ZYX 256x288x288 in inverse mm")
    import hashlib
    if len({hashlib.sha256(v.tobytes()).digest() for v in targets}) != len(targets):
        p.error("Duplicate target Prior")
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), test_z0=TEST_Z, torch=str(torch.__version__),
                  checkpoint_sha256=fingerprint(args.code / PUBLIC_REL if args.public else args.checkpoint))
    (args.out/"settings.json").write_text(json.dumps(config, default=str, indent=2,ensure_ascii=False),encoding="utf-8")
    a = run(args, 0., "supervised", cases, targets)
    b = run(args, args.weight, "aligned", cases, targets)
    if any((x["case"],x["zyx"]) != (y["case"],y["zyx"]) for x,y in zip(a,b)):
        raise AssertionError("Mismatched supervised patches")


if __name__ == "__main__":
    main()
