"""Render a verified MiniBench analysis as an offline HTML report."""

import argparse
from pathlib import Path
import sys

from reporting.builder import render


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--format", choices=("auto", "standalone", "bundle"), default="auto")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--aoe-judge-report", type=Path, help="Verified exploratory AOE report directory")
    parser.add_argument("--input-root", action="append", default=[], metavar="NAME=PATH",
                        help="Relocate a verified experiment, dataset, or evaluation input")
    args = parser.parse_args(argv)
    try:
        roots = {}
        for override in args.input_root:
            name, sep, path = override.partition("=")
            if not sep or not name or not path or name in roots:
                raise ValueError(f"invalid input root override: {override}")
            roots[name] = Path(path).resolve()
        kind, size = render(args.analysis, args.output, args.format, args.summary_only, roots, judge_report=args.aoe_judge_report)
        print(f"Report written to {args.output / 'report.html'} ({kind}, {size:,} bytes)")
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, AttributeError) as error:
        print(f"report: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
