"""Train the BC policy and export it (see dotabc.training.train).

    python scripts/train.py --config configs/w64.json --data DIR --steps 20000 --out out/model.txt --metrics out/m.json

The JSON config fills the arguments; flags given after it override them.
"""
from dotabc.training.train import main

if __name__ == "__main__":
    main()
