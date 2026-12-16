"""Input boundaries for Wang et al., pp. 4–6 and 8."""

from torch import Tensor


def check_slice(x: Tensor, y0: Tensor | None) -> None:
    """Validate one condition and, when supplied, its corresponding target."""
    for name, image in (("x", x), ("y0", y0)):
        if name == "y0" and image is None:
            continue
        if not isinstance(image, Tensor) or image.shape != (256, 256):
            shape = tuple(image.shape) if isinstance(image, Tensor) else None
            raise ValueError(f"{name} requires a (256, 256) tensor, got {shape}")


def check_training_pair(x: Tensor, y0: Tensor) -> None:
    """Check an already paired and normalized example, without modifying it."""
    if y0 is None:
        raise ValueError("training requires paired y0")
    check_slice(x, y0)
    for name, image in (("x", x), ("y0", y0)):
        if not ((image >= -1) & (image <= 1)).all():
            raise ValueError(f"training {name} must be in [-1, 1]")


def check_views(groups: list[tuple[int, int]]) -> None:
    """Validate (projection count, geometry count) for each complete scan subset."""
    if len(groups) != 10:
        raise ValueError(f"expected 10 phases, got {len(groups)}")
    for phase, (views, records) in enumerate(groups):
        if type(views) is not int or views <= 0:
            raise ValueError(f"phase index {phase} needs a positive count of projections")
        if type(records) is not int or records != views:
            raise ValueError(f"phase index {phase}: {views} projections, {records} geometries")
