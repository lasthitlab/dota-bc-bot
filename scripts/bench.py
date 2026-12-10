#!/usr/bin/env python3
"""Zero-data synthetic microbenchmarks (data gather/expand, forward, train_step) for CPU / GPU / TPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotabc.training.bench import main

if __name__ == "__main__":
    main()
