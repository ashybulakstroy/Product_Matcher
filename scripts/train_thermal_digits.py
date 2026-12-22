"""Command-line entry point for App.train.thermal_digits."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from App.train.thermal_digits import main

    main()
