"""Allow running via `python -m potagent`."""

import sys

from potagent.cli import main

if __name__ == "__main__":
    sys.exit(main())
