"""Common-window orthogonal views, cine films, fixed physical profiles and plots."""
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image, ImageDraw, ImageFont

from .io import save_csv, temporary
from .operators import index_to_world


def profile(x, grid, ends, n=200):
    endpoints = np.asarray(ends, dtype=float)
    world = np.linspace(*endpoints, n)
    origins = np.array([a[0] for a in index_to_world(grid)])
    coordinates = ((world-origins) / np.asarray(grid["spacing_mm"])).T
    out = map_coordinates(x, coordinates, order=1, prefilter=False, mode="constant", cval=np.nan)
    if not np.isfinite(out).all():
        raise ValueError("profile intersects the boundary of the output grid")
    return np.linspace(0, np.linalg.norm(endpoints[1]-endpoints[0]), n), out


def _font():
    try:
        return ImageFont.truetype("msyh.ttc", 15), True
    except OSError:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", 15), False
        except OSError:
            return ImageDraw.ImageDraw(Image.new("L", (1, 1))).getfont(), False


def montage(volumes, case, roi, phase):
    grid = case["output_grid"]
    axes = index_to_world(grid)
    centers = [int(np.argmin(abs(axis - s))) for axis, s in zip(axes, roi["slice_zyx_mm"])]
    window = float(roi["window_width"])
    lo = float(roi["window_center"]) - window / 2
    if window <= 0:
        raise ValueError("window width must be positive")
    font, has_cjk = _font()
    size = 200
    image = Image.new("RGB", (100 + 3*size, 47 + size*len(volumes)), "white")
    draw = ImageDraw.Draw(image)
    title = ("实采投影／假设相位" if has_cjk else "Real projections / assumed phases"
             ) if case["mapping_is_simulation_assumption"] else case["kind"]
    draw.text((8, 4), f"{title} | Phase {phase:02d} | fixed window", font=font, fill="black")
    for j, name in enumerate(("Axial (Y/X)", "Coronal (Z/X)", "Sagittal (Z/Y)")):
        draw.text((100 + j*size + 5, 25), name, font=font, fill="black")
    for row, (name, volume) in enumerate(volumes.items()):
        draw.text((8, 47 + row*size + size//2), name, font=font, fill="black")
        for dim, idx in enumerate(centers):
            sl = np.flipud(np.take(volume, idx, axis=dim))
            gray = np.asarray(np.clip((sl-lo)/window, 0, 1)*255, dtype=np.uint8)
            panel = Image.fromarray(gray)
            dims = [v for v in range(3) if v != dim]
            dy, dx = (sl.shape[j] * grid["spacing_mm"][d] for j, d in enumerate(dims))
            m = max(dx, dy)
            panel = panel.resize((max(1, round((size-4)*dx/m)), max(1, round((size-4)*dy/m))),
                                 Image.Resampling.BILINEAR)
            left = 100 + dim*size + (size-panel.width)//2
            top = 47 + row*size + (size-panel.height)//2
            image.paste(panel.convert("RGB"), (left, top))
    return image


def write_phase(out, volumes, case, roi, phase, label):
    out = Path(out)
    image = montage(volumes, case, roi, phase)
    with temporary(out / f"phase_{phase:02d}.png") as tmp:
        image.save(tmp)
    all_rows = []
    for method, volume in volumes.items():
        distance, values = profile(volume, case["output_grid"], roi["profile_zyx_mm"])
        all_rows.extend(dict(case_label=label, phase=phase, method=method, distance_mm=float(d),
                             value=float(v)) for d, v in zip(distance, values))
    save_csv(out / f"phase_{phase:02d}_profile.csv", all_rows)
    return image, all_rows


def cine(out, frames):
    with temporary(Path(out) / "cine.gif") as tmp:
        frames[0].save(tmp, save_all=True, append_images=frames[1:], duration=240, loop=0)


def _plot(out, rows, x, y, group, ylabel, title, xlabel=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
    for key in dict.fromkeys(r[group] for r in rows):
        series = [(r[x], r[y]) for r in rows if r[group] == key and r[y] is not None]
        if series:
            a, b = zip(*series)
            ax.plot(a, b, label=str(key))
    ax.set(xlabel=xlabel or x, ylabel=ylabel, title=title)
    if ax.lines:
        ax.legend()
    ax.grid(alpha=.25)
    try:
        with temporary(out) as tmp:
            fig.savefig(tmp, dpi=145)
    finally:
        plt.close(fig)


def profile_plot(out, rows, phase, title):
    _plot(Path(out) / f"phase_{phase:02d}_profile.png", rows, "distance_mm", "value",
          "method", "Reconstructed attenuation (mm⁻¹)", title, "Distance (mm)")


def alpha_plots(out, rows):
    rows = [r for r in rows if r["region"] == "heart"]
    _plot(Path(out) / "alpha_error.png", rows, "alpha", "rrmse_percent", "phase", "rRMSE (%)",
          "Round 5 | fixed heart ROI")
    _plot(Path(out) / "alpha_noise.png", rows, "alpha", "noise_sd", "phase", "Sample SD (mm⁻¹)",
          "Round 5 | fixed uniform ROI")
