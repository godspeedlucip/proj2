"""Stage II sampling defaults from the gt_direct_no profile."""

PROFILES = {
    "gt_direct_no": {
        "stage1_patch": [1, 256, 256],
        "stage2_patches": [[16, 128, 128], [32, 96, 96], [64, 64, 64]],
        "draws": [512, 256],
        "epochs": [37, 0],
        "max_attempts": 32,
    }
}


def local_batch(cfg, stage, world):
    return 2 if cfg["h50"] and stage == 1 and world == 1 else 1


def budget(cfg, stage, world):
    batch = local_batch(cfg, stage, world)
    draws = cfg["draws"][stage - 1]
    if cfg["h50"] and stage == 1 and world > 1 and world % 2:
        raise ValueError("H50 Stage I requires 1 GPU or an even world size for paired crops")
    if draws <= 0 or draws % (world * batch):
        raise ValueError(
            f"Stage {stage}: {draws} global draws must divide evenly across ranks and batches"
        )
    return draws // (world * batch)


def settings(
    profile,
    world,
    *,
    smoke=False,
    updates=16,
    epochs=None,
    draws=None,
    accumulation=1,
    amp=True,
    reader="auto",
    stages=(1, 2),
):
    h50 = profile.startswith("h50_")
    if reader == "auto":
        reader = "cache" if h50 else "memmap"
    if reader not in (("cache",) if h50 else ("memmap", "hdf5")):
        raise ValueError(f"Unsupported reader {reader} for {profile}")
    if min(world, updates, accumulation) < 1:
        raise ValueError("world, updates and accumulation must be positive")
    cfg = dict(
        PROFILES[profile],
        profile=profile,
        h50=h50,
        reader=reader,
        smoke=smoke,
        stages=list(stages),
        seed=2026,
        model_profile="official_v1",
        world_size=world,
        amp=amp,
        initial_scale=512.0 if smoke or h50 else 65536.0,
        learning_rate=1.5e-4,
        betas=[0.9, 0.999],
        weight_decay=0.0,
        scheduler="multistep",
        milestones={"1": [20, 30, 40], "2": [10, 20, 25]},
        gamma=0.5,
        accumulation=accumulation,
        normalization=dict(scale=0.02, offset=0.0),
        loss=dict(kind="public_code", ssim_weight=0.1),
        temporal_roll=False,
        min_valid_fraction=0.5,
        small_volume="error",
        validation_samples_per_case=2,
    )
    if smoke:
        cfg["epochs"] = [1, 1]
        cfg["draws"] = [updates * world * local_batch(cfg, s, world) * accumulation for s in (1, 2)]
    if epochs is not None:
        cfg["epochs"] = list(epochs)
    if draws is not None:
        cfg["draws"] = list(draws)
    if cfg["epochs"][0] < 1 or cfg["epochs"][1] < 0 or (smoke and not cfg["epochs"][1]):
        raise ValueError(
            "Stage I requires positive epochs. Stage II zero selects convergence for full runs only."
        )
    for s in stages:
        budget(cfg, s, world)
    return cfg
