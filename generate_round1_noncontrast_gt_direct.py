"""Generate directly resampled CT ground truth without projection from registered AHFP noncontrast CT."""
if __package__:
    from .noncontrast_pipeline import run
else:
    from noncontrast_pipeline import run


def main(argv=None):
    return run("direct", argv)


if __name__ == "__main__":
    raise SystemExit(main())
