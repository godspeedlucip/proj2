import argparse
from pathlib import Path
from .config import load_config
from .data.synthetic import make_synthetic_dataset


def main(argv=None):
    p = argparse.ArgumentParser(description='Generate synthetic contract fixtures (not CT projections).')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--motion', choices=['2d', '3d'])
    args = p.parse_args(argv)
    try:
        c = load_config(args.config)
        output = args.output_dir or Path(c.data.manifest).parent
        result = make_synthetic_dataset(output, seed=c.training.seed, k=c.model.k,
                                         shape=c.data.shape, motion=args.motion or c.data.synthetic_motion)
        print(str(result))
        return 0
    except (ValueError, OSError) as exc: p.exit(2, f'error: {exc}\n')


if __name__ == '__main__': raise SystemExit(main())
