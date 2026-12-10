"""Convert a text weight file (model.txt) to its bf16 binary form (see dotabc.training.export).

    python scripts/export.py out/model.txt out/model.bin
"""
import argparse

from dotabc.training.export import convert_bf16


def main() -> None:
    """Parse IN and OUT and convert."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="the text weight file")
    ap.add_argument("dest", help="the binary file to write")
    a = ap.parse_args()
    convert_bf16(a.src, a.dest)


if __name__ == "__main__":
    main()
