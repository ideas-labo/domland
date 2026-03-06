
from __future__ import annotations

import argparse
from pathlib import Path


OLD_PREFIX = "HC_option_"
NEW_PREFIX = "HC_option_anova_"


def rename_under(root: Path, dry_run: bool = True) -> tuple[int, int]:
    """
    Rename files under root recursively:
      HC_option_*.npz  ->  HC_option_anova_*.npz
    Skips files already starting with HC_option_anova_.
    Returns (renamed_count, skipped_count).
    """
    renamed = 0
    skipped = 0

    for p in root.rglob("*.npz"):
        name = p.name

        # already renamed
        if name.startswith(NEW_PREFIX):
            skipped += 1
            continue

        # only rename those that start with HC_option_
        if not name.startswith(OLD_PREFIX):
            skipped += 1
            continue

        new_name = NEW_PREFIX + name[len(OLD_PREFIX):]
        new_path = p.with_name(new_name)

        if new_path.exists():
            raise FileExistsError(
                f"Target already exists, abort to avoid overwrite:\n"
                f"  src: {p}\n  dst: {new_path}"
            )

        print(f"{'[DRY]' if dry_run else '[REN]'} {p} -> {new_path}")

        if not dry_run:
            p.rename(new_path)
        renamed += 1

    return renamed, skipped


def main():
    parser = argparse.ArgumentParser(
        description="Rename HC_option_*.npz to HC_option_anova_*.npz under HC_option_anova/ recursively."
    )
    parser.add_argument(
        "--root",
        type=str,
        default="HC_option_anova",
        help="Root folder to process (default: HC_option_anova).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Actually rename files. Without --yes, it's a dry-run.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Root folder not found or not a directory: {root}")

    renamed, skipped = rename_under(root, dry_run=not args.yes)
    print(f"\nDone. Renamed: {renamed}, Skipped: {skipped}")
    if not args.yes:
        print("This was a dry-run. Re-run with --yes to apply changes.")


if __name__ == "__main__":
    main()