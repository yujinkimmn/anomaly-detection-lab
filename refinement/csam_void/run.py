#!/usr/bin/env python3
import sys

from refinement.config import resolve
from refinement.runner import run

if __name__ == "__main__":
    try:
        config, destination = resolve()
        sys.exit(run(config, destination))
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        print(f"Input/run error: {error}", file=sys.stderr)
        sys.exit(1)
