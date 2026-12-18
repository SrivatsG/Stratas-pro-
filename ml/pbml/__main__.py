import sys

from .cli import main

if __name__ == "__main__":  # the guard matters: DataLoader workers re-import this module on Windows
    sys.exit(main())
