"""One job on one GPU. Commit a restorable checkpoint after every completed epoch."""

import argparse
import fcntl
import json
import os
import time
import traceback
from pathlib import Path
from statistics import mean

import torch

from rstar4d.training.checkpoint import atomic_save, checkpoint_alias
from rstar4d.utils.io import atomic_json, canonical_hash, read_json, sha256

from .check_reader import queue, ready
from .common import loss_fn, now, prepare, update
from .context import PATCHES, PatchData
from .model import BATCH, FUSION, OPTIONS, PARENTS, RATES, STEPS, Study, source
from .paths import LOW, OUT
from .schedule import Plateau, inspect

DEVICE = torch.device("cuda:0")


def configuration(job, index):
    root = Path(__file__).resolve().parents[1]
    files = sorted(
        p.relative_to(root).as_posix()
        for package in ("rstar_total", "rstar4d")
        for p in (root / package).rglob("*")
        if p.suffix in (".py", ".json")
    )
    code = {s: sha256(root / s) for s in files}
    ready = read_json(OUT / "preflight/ready.json")
    assert ready["data"] == index["digest"] and ready["contexts"] == sha256(LOW / "index.json")
    is_head = PARENTS[job] is not None
    return dict(
        job=job,
        seed=2026,
        parent=source(PARENTS[job], index["digest"]),
        data=index["digest"],
        contexts=ready["contexts"],
        train=47,
        heldout=13,
        testing=False,
        validation=False,
        steps=STEPS,
        patches=list(map(list, PATCHES)),
        precision="BF16",
        save_every=1,
        schedule="E5" if is_head else "train_plateau_v1",
        warmup=10 if is_head else 32,
        loss="L1 + 3*MSE + 0.1*(1-SSIM_phys) + 0.05*temporal_L1",
        phases=10,
        freeze="all_parent" if is_head else "SAM and VGG19 only",
        scratch=not is_head,
        rates=RATES,
        initialization=ready["initialization"][job],
        encoder_da=["conv1", "conv2", "conv3"] if "P" in job else [],
        stam="S" in job,
        marvel=is_head,
        target_batch=BATCH,
        options=OPTIONS,
        fusion=FUSION,
        code=code,
        training_sha256=canonical_hash(code),
    )


class Contexts:
    """Cache only deterministic inputs and the frozen low-resolution parent output."""

    def __init__(self, model, index):
        self.model = model
        self.rows = {r["case_id"]: r for r in index["train"]}
        self.pool = {}
        if model.marvel is not None:
            patches = PatchData(self.rows, index["split"]["train"], index["digest"], LOW)
            self.low = {k: v.cuda() for k, v in patches.low.items()}
            self.pitch = {
                k: torch.tensor(v["pitch_zyx_mm"], device=DEVICE) for k, v in self.rows.items()
            }

    def __call__(self, x, cid, origin):
        if self.model.marvel is None:
            return self.model(x)
        if cid not in self.pool:
            h = self.model.pooled(self.low[cid])
            assert (
                h.shape == self.low[cid][:10].shape and torch.isfinite(h).all() and not h.requires_grad
            )
            self.pool[cid] = h
        return self.model(
            x, self.pitch[cid], origin, tuple(self.rows[cid]["shape"][1:]), self.low[cid], self.pool[cid]
        )


def summarize(rows):
    return dict(
        scans=len({r["series"] for r in rows}), steps=len(rows), loss=mean(r["loss"] for r in rows)
    )


def verify_saved(model, opt, path, sig, epoch, hashes):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["epoch"] == epoch and saved["signature"] == sig and saved["hashes"] == hashes
    assert all(
        torch.isfinite(v).all() and torch.equal(v, saved["model"][k])
        for k, t in model.state_dict().items()
        for v in [t.cpu()]
    )
    assert len(saved["optimizer"]["state"]) == len(opt.state) > 0
    assert all(int(s["step"]) == saved["optimizer_step"] for s in saved["optimizer"]["state"].values())
    return sha256(path)


def run(args, out, log):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu.isdigit() and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    torch.cuda.set_device(DEVICE)
    index, cfg = ready()
    assert read_json(OUT / "preflight/reader.json")["source"] == index["digest"]
    job = args.job
    sig = configuration(job, index)
    if not args.smoke:
        probe = read_json(OUT / "smoke" / job / "complete.json")
        assert probe["signature"] == sig and probe["tested_shapes"] == sig["patches"] and probe["passed"]
    torch.manual_seed(sig["seed"])
    model = Study(job, sig["parent"], sig["data"]).cuda().train()
    initial = model.hashes()
    is_head = sig["marvel"]
    if not args.smoke:
        assert initial == probe["initial"]
    if not is_head:
        assert initial == sig["initialization"]
    else:
        assert {k: v for k, v in initial.items() if k != "parent"} == sig["initialization"]
    cfg.update(device="cuda", draws=[512, STEPS])
    ctx = Contexts(model, index)
    epoch = 0
    recent = []
    controller = Plateau()
    opt = model.optimizer()
    last = out / "last.pt"
    if args.resume:
        assert not args.smoke and last.is_file()
        state = torch.load(last, weights_only=True, map_location="cpu")
        assert (
            state["signature"] == sig == read_json(out / "config.json") and state["initial"] == initial
        )
        epoch = state["epoch"]
        assert not state["smoke"] and state["step"] == epoch * STEPS
        assert last.samefile(out / f"epoch_{epoch:06}.pt")
        model.load_state_dict(state["model"], strict=True)
        assert model.hashes() == state["hashes"]
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        recent = state["recent"]
        controller = Plateau(**state["plateau"])
        if state["converged"] or (is_head and epoch == 5):
            checkpoint_alias(last, out / "final.pt")
            atomic_json(
                out / "complete.json",
                dict(
                    state["summary"],
                    sha256=sha256(last),
                    signature=sig,
                    passed=True,
                    smoke=False,
                    tested_shapes=sig["patches"],
                ),
            )
            return
        del state
    else:
        atomic_json(out / "config.json", sig)
    log(
        "start",
        pid=os.getpid(),
        gpu=gpu,
        job=job,
        smoke=args.smoke,
        completed=epoch * STEPS,
        parent=sig["parent"],
        initial=initial,
        device=torch.cuda.get_device_name(0),
    )
    before = model.hashes()
    with queue(index, cfg, DEVICE) as loader:
        while True:
            epoch += 1
            start = time.monotonic()
            rows = []
            seen = set()
            names = sorted(g["name"] for g in opt.param_groups)
            grad_max = {k: 0.0 for k in names}
            for draw, batch in enumerate(loader.start(epoch), 1):
                shape = tuple(batch["arrays"][0].shape[-3:])
                if args.smoke and shape in seen:
                    continue
                seen.add(shape)
                x, y, valid, pick, meta = prepare(batch, ctx.rows, epoch, draw, DEVICE)
                i = len(rows) + 1
                step = (epoch - 1) * (3 if args.smoke else STEPS) + i
                opt_step = step
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * controller.factor * min(opt_step / sig["warmup"], 1.0)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred, parent = ctx(x, batch["case_id"][0], meta["origin"])
                assert pred.shape == y.shape and torch.isfinite(pred).all()
                if is_head:
                    assert not parent.requires_grad and parent.shape == y.shape
                    if step == 1:
                        assert torch.equal(pred, parent)
                loss, parts = loss_fn(pred, y, valid)
                norms = update(model, opt, loss)
                if args.smoke or i == 1:
                    assert all((p.grad is not None) == p.requires_grad for p in model.parameters())
                for k, v in norms.items():
                    grad_max[k] = max(grad_max[k], v)
                row = dict(step=step, epoch=epoch, draw=draw, loss=float(loss.detach()), **meta)
                rows.append(row)
                log(
                    "update",
                    **row,
                    grad=norms,
                    parts=parts,
                    lr=[g["lr"] for g in opt.param_groups],
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    elapsed_s=time.monotonic() - start,
                )
                del loss, pred, parent, x, y, valid, batch
                if args.smoke and len(seen) == len(PATCHES):
                    break
            assert seen == set(PATCHES) and len(rows) == (3 if args.smoke else STEPS)
            assert all(v > 0 for v in grad_max.values())
            current = model.hashes()
            changed = sorted(k for k in current if current[k] != before[k])
            assert changed == names, (changed, names)
            if not is_head:
                assert current["constant"] == initial["constant"]
            else:
                assert current["parent"] == initial["parent"] and not model.host.training
            before = current
            result = summarize(rows)
            recent = (recent + rows)[-3 * STEPS :]
            converged = not args.smoke and not is_head and controller.observe(result["loss"])
            draw_hash = canonical_hash(
                [[r[k] for k in ("series", "origin", "shape", "train_z")] for r in rows]
            )
            summary = dict(
                epoch=epoch,
                step=step,
                job=job,
                epoch_metrics=result,
                window_metrics=summarize(recent),
                draw_hash=draw_hash,
                changed=changed,
                initial=initial,
                hashes=current,
                plateau=inspect(controller),
                converged=converged,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                seconds=time.monotonic() - start,
                time=now(),
            )
            path = out / f"epoch_{epoch:06}.pt"
            payload = dict(
                signature=sig,
                epoch=epoch,
                step=step,
                smoke=args.smoke,
                converged=converged,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                optimizer_step=opt_step,
                cpu_rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state(),
                recent=recent,
                plateau=vars(controller),
                initial=initial,
                hashes=current,
                summary=summary,
            )
            atomic_save(path, payload)
            del payload
            checksum = verify_saved(model, opt, path, sig, epoch, current)
            checkpoint_alias(path, last)
            summary.update(sha256=checksum, file=path.name)
            atomic_json(out / "checkpoint.json", summary)
            log("epoch", **summary)
            if converged or args.smoke or (is_head and epoch == 5):
                checkpoint_alias(path, out / "final.pt")
                assert sha256(out / "final.pt") == checksum
                atomic_json(
                    out / "complete.json",
                    dict(
                        summary,
                        signature=sig,
                        passed=True,
                        smoke=args.smoke,
                        tested_shapes=sig["patches"],
                    ),
                )
                log("complete", epoch=epoch, step=step, converged=converged, sha256=checksum)
                return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=PARENTS)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    out = OUT / ("smoke" if args.smoke else "full") / args.job
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (out / "complete.json").exists() and args.resume == (out / "last.pt").is_file()
        (out / "pid").write_text(str(os.getpid()) + "\n")
        with (out / "metrics.jsonl").open("a") as stream:

            def log(event, **fields):
                item = dict(time=now(), event=event)
                item.update(fields)
                stream.write(json.dumps(item, allow_nan=False) + "\n")
                stream.flush()
                if event != "update" or args.smoke or fields["step"] % 32 == 0:
                    print(item, flush=True)

            try:
                run(args, out, log)
            except Exception:
                log("failure", details=traceback.format_exc())
                raise


if __name__ == "__main__":
    main()
