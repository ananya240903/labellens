"""Command line entry point:  labellens <command>

    labellens scan path/to/photo.jpg            read a label photo, print the ingredients
    labellens scan photo.jpg --engine easyocr
    labellens scan photo.jpg --json
"""

from __future__ import annotations

import argparse
import json
import sys


def cmd_scan(args: argparse.Namespace) -> int:
    from labellens.ocr.extract import scan

    extraction = scan(args.image, engine=args.engine)
    if args.json:
        print(json.dumps(extraction.to_dict(), indent=2, ensure_ascii=False))
    elif extraction.status == "ok":
        confidence = f"{extraction.ocr_confidence:.2f}" if extraction.ocr_confidence is not None else "n/a"
        print(f"Ingredients ({extraction.n_ingredients} items, OCR confidence {confidence}, "
              f"engine {extraction.engine}):")
        print(extraction.ingredients)
    else:
        print(f"Could not read label: {extraction.reason}. Please retake the photo "
              "(flat, well lit, ingredient list filling the frame).")
    # Exit code 2 = ran fine but the label was unreadable; scripts can tell the difference.
    return 0 if extraction.status == "ok" else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="labellens", description="LabelLens command line")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="read the ingredient list from a label photo")
    scan.add_argument("image", help="path to a photo of the label")
    scan.add_argument("--engine", default="rapidocr", choices=["rapidocr", "paddle", "easyocr", "tesseract"])
    scan.add_argument("--json", action="store_true", help="print the full result as JSON")
    scan.set_defaults(func=cmd_scan)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
