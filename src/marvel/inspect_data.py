import argparse
from pathlib import Path
import json
from .data.inventory import inspect_pig_dataset, write_inventory


def main(argv=None):
    parser = argparse.ArgumentParser(description='Read-only pig CT headers and metadata issues; does not generate SPAR.')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = inspect_pig_dataset(args.root)
        write_inventory(report, args.output_dir)
        print(json.dumps(report['counts']))
        return 0
    except (ValueError, OSError) as exc: parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__': raise SystemExit(main())
