"""Generate nearest-neighbour annotated phase masks from registered AHFP noncontrast CT."""
if __package__:
    from .noncontrast_pipeline import run
else:
    from noncontrast_pipeline import run


def main(argv=None):
    return run("mask", argv)


if __name__ == "__main__":
    raise SystemExit(main())
