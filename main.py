"""Open the MedMNIST64 folder in VS Code and press F5 to run this file."""

import sys

from medaug.cli import main

# Change this line to switch datasets. Dataset names are case-insensitive.
DATASET = "DermaMNIST"

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(DATASET)
