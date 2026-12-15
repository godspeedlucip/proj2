"""Generate mixed Prior and phase-specific sparse FDK from registered AHFP noncontrast CT."""
from pathlib import Path

if __package__:
    from .noncontrast_pipeline import run
else:
    from noncontrast_pipeline import run


def main(argv=None):
    return run("recon", argv)


def reconstruct_without_contrast(round_root, output_root, series, *, with_gt=True,
                                 settings_csv=None, calibration_csv=None, cycle_csv=None,
                                 output_format="tif", workers=8, overwrite=False, allow_review=False):
    """Generate a single full relative Without series and return its output directory.

    As in the CLI, round_root is the AHFP-Round-N directory. A full key avoids
    ambiguity between the back and stomach scans of the same animal.
    """
    key = str(series).replace("\\", "/")
    if Path(key).name not in ("Heart_without_contrast_back", "Heart_without_contrast_stomach"):
        raise ValueError("Pass a full relative Heart_without_contrast series path")
    argv = ["--round-root", str(round_root), "--output-root", str(output_root),
            "--series", key, "--output-format", output_format, "--workers", str(workers)]
    for flag, value in (("--settings-csv", settings_csv), ("--calibration-csv", calibration_csv),
                        ("--cycle-csv", cycle_csv)):
        if value is not None:
            argv.extend([flag, str(value)])
    for flag, enabled in (("--with-gt", with_gt), ("--overwrite", overwrite),
                          ("--allow-review", allow_review)):
        if enabled:
            argv.append(flag)
    if main(argv):
        raise RuntimeError(f"NC reconstruction failed. See {Path(output_root)/'noncontrast_recon_manifest.json'}")
    return Path(output_root).resolve()/key


if __name__ == "__main__":
    raise SystemExit(main())
