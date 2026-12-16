"""Train RSTAR4D and the FDA critic together on paired simulations and unpaired priors."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import tifffile as tf
import torch

from alignment import RSTARFDA, critic_step
from domains import intensity_report, read_phases, sample_domains
from rstar4d.models.model import model_from_checkpoint
from rstar4d.training.checkpoint import atomic_save
from rstar4d.utils.io import atomic_json
from study import (PUBLIC, REAL, SIM, CASE, TEST_Z, HCase, fingerprint, get_network,
                   patch, starts_for_train)


def settings(args):
    # No tensors or Path objects in the JSON file or in the resume arguments.
    return json.loads(json.dumps(vars(args), default=str))


def initialize(args, resume):
    if resume is not None:
        metadata = resume["weights"].copy()
        net = model_from_checkpoint(metadata).to(args.device)
        metadata.pop("state_dict")
        return net, metadata
    path = PUBLIC if args.public else args.checkpoint
    net, norm, loss = get_network(path, args.public, args.device)
    metadata = dict(schema_version=1, checkpoint_kind="weights", stage=2, model_profile=net.profile,
                    normalization=norm, intensity_domain="mu", config={"loss": loss})
    if args.checkpoint:
        original = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("config", "stam", "pida_da", "initialization", "calibration_application",
                    "split", "temporal_topologies"):
            if key in original:
                metadata[key] = original[key]
    return net, metadata


def run(args, weight, tag, cases, targets, resume=None, target_phases=None):
    torch.manual_seed(args.seed)
    supervised_rng = np.random.default_rng(args.seed)
    domain_rng = np.random.default_rng(args.seed + 1)
    phase_rng = np.random.default_rng(args.seed + 2)
    device = torch.device(args.device)
    net, metadata = initialize(args, resume)
    norm = metadata["normalization"]
    if not weight or args.mode == "joint":
        report = intensity_report(cases, targets, target_phases, args.depth, norm, args.sim_input)
        atomic_json(args.out / "intensity_audit.json", report)
    loss_cfg = dict(metadata["config"]["loss"], normalization_scale=norm["scale"],
                    normalization_offset=norm["offset"])
    model = RSTARFDA(net, args.side).to(device)
    opt, opt_d, hook = model.optimizers(args.lr, args.critic_lr, args.scope)
    stem = net.conv1.conv1.weight
    initial = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    record = []
    if resume is not None:
        model.critic.load_state_dict(resume["critic"])
        opt.load_state_dict(resume["optimizer"])
        opt_d.load_state_dict(resume["critic_optimizer"])
        supervised_rng.bit_generator.state = resume["supervised_rng"]
        domain_rng.bit_generator.state = resume["domain_rng"]
        if "phase_rng" in resume:
            phase_rng.bit_generator.state = resume["phase_rng"]
        torch.set_rng_state(resume["torch_rng"])
        if device.type == "cuda" and resume["cuda_rng"] is not None:
            torch.cuda.set_rng_state(resume["cuda_rng"], device)
        record = list(resume["history"])
    print(f"{tag} / {args.scope}: RSTAR trainable elements = "
          f"{stem[:, 1].numel() if hook else sum(p.numel() for p in net.parameters() if p.requires_grad)}, "
          f"critic = {sum(p.numel() for p in model.critic.parameters()) if weight else 0}", flush=True)

    def draw_domains():
        return sample_domains(cases, targets, target_phases, args, norm, device, domain_rng, phase_rng)

    def save_training_state():
        # The discriminator and both Adam states only appear in the resume file.
        atomic_save(args.out / f"{tag}.last.pt", dict(
            format="rstar-fda-v1", tag=tag, step=len(record), settings=settings(args),
            weights=dict(metadata, state_dict=net.state_dict()), critic=model.critic.state_dict(),
            optimizer=opt.state_dict(), critic_optimizer=opt_d.state_dict(), history=record,
            supervised_rng=supervised_rng.bit_generator.state, domain_rng=domain_rng.bit_generator.state,
            phase_rng=phase_rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))

    def magnitude(loss):
        gradient = torch.autograd.grad(loss, stem, retain_graph=True)[0]
        return [gradient[:, i].norm().item() for i in (0, 1)]

    for i in range(len(record) + 1, args.steps + 1):
        log = dict(step=i)
        diagnostic = i in (1, args.steps) or i % 20 == 0
        opt.zero_grad(set_to_none=True)
        # Maximize the domain gap minus the gradient penalty. No RSTAR graph here.
        if weight:
            for _ in range(args.ncritic):
                with torch.no_grad():
                    sim, real = model.features(*draw_domains())
                gap, gp = critic_step(model.critic, opt_d, sim, real, args.gp)
            log.update(critic_gap=gap.item(), gp=gp.item())

        # Minimize the combined objective, retaining both paths to the shared stem.
        case = cases[int(supervised_rng.integers(len(cases)))]
        sl = patch(case.prior.shape, supervised_rng, args.depth, args.side)
        batch = case.batch(sl, norm, device)
        terms = model.objectives(batch, loss_cfg, draw_domains() if weight else None, weight)
        log.update(case=case.name, zyx=[a.start for a in sl], **{k: v.item() for k, v in terms.items()})
        if not torch.isfinite(terms["total"]):
            raise FloatingPointError("Non-finite training objective")
        if diagnostic and weight:
            r0, r1 = magnitude(terms["recon"])
            a0, a1 = magnitude(weight * terms["align"])
            log.update(grad_recon=r1, grad_align_weighted=a1,
                       phase_grad_recon=r0, phase_grad_align_weighted=a0)
        terms["total"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
        if stem.grad is None or (hook and stem.grad[:, 0].count_nonzero().item()):
            raise FloatingPointError("Missing stem gradient or unmasked phase gradient")
        log["grad_norm"] = grad_norm.item()
        opt.step()
        record.append(log)
        if diagnostic:
            print(tag, log, flush=True)
        if i % args.save_every == 0 or i == args.steps:
            save_training_state()

    if hook:
        hook.remove()
    after = {n: v.detach().cpu() for n, v in net.state_dict().items()}
    changed = [n for n, v in after.items() if not torch.equal(initial[n], v)]
    key = "conv1.conv1.weight"
    if args.scope == "prior-only":
        if changed != [key] or not torch.equal(initial[key][:, 0], after[key][:, 0]):
            raise AssertionError("Unexpected parameter changes: " + repr(changed))
    elif not changed:
        raise AssertionError("No RSTAR parameters changed")
    adaptation = dict(base_sha256=args.checkpoint_sha256, public=args.public, scope=args.scope,
                      sim_input=args.sim_input, fda_input=("phase_prior" if target_phases else "prior") if weight else None,
                      weight=weight, steps=args.steps, seed=args.seed, changed=changed,
                      input_channel=1 if args.scope == "prior-only" else None)
    atomic_save(args.out / f"{tag}.pt", dict(metadata, state_dict=after, adaptation=adaptation))
    atomic_json(args.out / f"{tag}.json", record)
    return record


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # Resume a single arm to a new directory without requiring its original weight file.
    if "--resume" in argv or any(arg.startswith("--resume=") for arg in argv):
        p.add_argument("--resume", type=Path, required=True)
        p.add_argument("--steps", type=int, required=True, help="New total steps")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--device")
        opts = p.parse_args(argv)
        saved = torch.load(opts.resume, map_location="cpu", weights_only=True)
        if saved.get("format") != "rstar-fda-v1" or saved.get("tag") not in ("aligned", "supervised"):
            p.error("Expected an FDA training state (*.last.pt)")
        if opts.steps <= saved["step"] or saved["step"] != len(saved["history"]):
            p.error("Check saved step count and increase --steps")
        args = argparse.Namespace(**saved["settings"])
        args.sim_input = getattr(args, "sim_input", "native")
        args.target_fdk = [Path(v) for v in getattr(args, "target_fdk", [])]
        args.source = Path(args.source)
        args.target = [Path(v) for v in args.target]
        args.checkpoint = Path(args.checkpoint) if args.checkpoint else None
        args.mode = "joint" if saved["tag"] == "aligned" else "supervised"
        args.steps, args.out, args.device = opts.steps, opts.out, opts.device or args.device
        args.resumed_from = str(opts.resume.resolve())
        return args, saved

    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--public", action="store_true", help="Start from the bundled respiratory Stage II weights")
    group.add_argument("--checkpoint", type=Path, help="Start from a versioned Stage II checkpoint")
    group.add_argument("--scratch", action="store_true", help="Randomly initialize pig_ordered_v1")
    group.add_argument("--resume", type=Path, help="Use --resume FILE --steps TOTAL --out NEW_DIR [--device DEVICE]")
    p.add_argument("--mode", choices=("joint", "supervised", "paired"), default="joint",
                   help="FDA only run, supervised control, or both matched runs")
    p.add_argument("--scope", choices=("full", "prior-only"), default="full",
                   help="Train the full reconstructor or reproduce the 144-coefficient pilot")
    p.add_argument("--source", type=Path, default=SIM)
    ids = p.add_mutually_exclusive_group()
    ids.add_argument("--cases", nargs="+", help="Relative series paths under h_pair")
    ids.add_argument("--case-list", type=Path, help="UTF-8 file, one relative series path per line")
    p.add_argument("--target", nargs="+", type=Path, help="Unpaired real ZYX prior TIFFs")
    p.add_argument("--target-fdk", nargs="+", type=Path,
                   help="One co-registered phase directory per target for two-channel feature alignment")
    p.add_argument("--sim-input", choices=("native", "nonnegative"), default="native",
                   help="Optional lower bound at zero for simulated FDK and Prior, in physical units")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=200, help="Optimizer steps per arm")
    p.add_argument("--save-every", type=int, default=100, help="Interval between resumable saves")
    p.add_argument("--lr", type=float, default=1e-4, help="RSTAR learning rate")
    p.add_argument("--critic-lr", type=float, default=1e-4, help="FDA critic learning rate")
    p.add_argument("--ncritic", type=int, default=5, help="Critic updates per RSTAR step")
    p.add_argument("--gp", type=float, default=10., help="Gradient penalty")
    p.add_argument("--weight", type=float, default=.01, help="FDA loss multiplier")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--side", type=int, default=64)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--domain-batch", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.case_list:
        lines = args.case_list.read_text(encoding="utf-8-sig").splitlines()
        args.cases = [line.strip() for line in lines if line.strip()]
    elif not args.cases and CASE:
        args.cases = [CASE]
    if not args.cases:
        p.error("Supply --cases or --case-list")
    if args.scratch and args.scope != "full":
        p.error("A randomly initialized decoder requires --scope full")
    positive = (args.depth, args.steps, args.save_every, args.ncritic, args.domain_batch,
                args.gp, args.weight, args.lr, args.critic_lr)
    if (not all(math.isfinite(x) and x > 0 for x in positive) or args.seed < 0 or
            args.depth % 2 or args.side % 8 or args.side < 16):
        p.error("Check learning rates, weights, number of steps and patch dimensions")
    args.source = args.source.resolve()
    args.target = [] if args.mode == "supervised" else [v.resolve() for v in args.target or [REAL]]
    args.target_fdk = [p.resolve() for p in args.target_fdk or []]
    if args.target_fdk and (len(args.target_fdk) != len(args.target) or args.scope != "full"):
        p.error("--target-fdk requires --scope full and one directory per real Prior")
    if args.checkpoint:
        args.checkpoint = args.checkpoint.resolve()
    args.checkpoint_sha256 = None if args.scratch else fingerprint(PUBLIC if args.public else args.checkpoint)
    return args, None


def main(argv=None):
    args, resume = parse(sys.argv[1:] if argv is None else argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Use a new output directory")
    torch.set_num_threads(4)
    cases = [HCase(args.source, k, args.sim_input) for k in args.cases]
    targets = [tf.imread(p) for p in args.target]
    target_phases = [read_phases(folder, prior) for folder, prior in zip(args.target_fdk, targets)]
    for v in targets + [case.prior for case in cases]:
        if v.ndim != 3 or v.dtype != np.float32 or not np.isfinite(v).all():
            raise ValueError("Expected finite float32 ZYX priors in inverse mm")
        if min(v.shape[1:]) < args.side + 32 or not starts_for_train(v.shape[0], args.depth):
            raise ValueError(f"Volume {v.shape} too small for this patch, margin and held-out slabs")
    if len({hashlib.sha256(v.tobytes()).digest() for v in targets}) != len(targets):
        raise ValueError("Duplicate target Prior")
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out / "settings.json", dict(settings(args), test_z0=TEST_Z, torch=str(torch.__version__)))
    if args.mode in ("supervised", "paired"):
        a = run(args, 0., "supervised", cases, targets, resume, target_phases)
    if args.mode in ("joint", "paired"):
        b = run(args, args.weight, "aligned", cases, targets, resume, target_phases)
    if args.mode == "paired" and any((x["case"], x["zyx"]) != (y["case"], y["zyx"]) for x, y in zip(a, b)):
        raise AssertionError("Mismatched supervised patches")


if __name__ == "__main__":
    main()
