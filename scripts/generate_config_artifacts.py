from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TASKS = ("train", "resume", "tokenizer", "prepare")


def main() -> int:
    from decoderlab.config_schema import configuration_json_schema, render_template

    parser = argparse.ArgumentParser(
        description="Generate standard YAML templates and their JSON Schema."
    )
    parser.add_argument(
        "--task",
        choices=("all", *TASKS),
        default="all",
        help="Generate all task templates or just one (the schema is always generated).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT,
        help="Output root; artifacts are written under configs/ and schemas/.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if generated files are missing or out of date; do not write files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting generated filenames in a non-project output directory.",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    selected_tasks = TASKS if args.task == "all" else (args.task,)
    artifacts = {
        Path("schemas") / "config.schema.json": json.dumps(
            configuration_json_schema(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    }
    artifacts.update(
        {
            Path("configs") / f"{task}.yaml": render_template(task)
            for task in selected_tasks
        }
    )

    if args.check:
        stale = [
            relative_path
            for relative_path, generated in artifacts.items()
            if not (output_dir / relative_path).is_file()
            or (output_dir / relative_path).read_text(encoding="utf-8") != generated
        ]
        if stale:
            print(
                "Missing or out-of-date generated files: "
                + ", ".join(str(path) for path in stale)
            )
            return 1
        print(f"Generated config artifacts are current in {output_dir}.")
        return 0

    if output_dir != ROOT and not args.force:
        existing = [
            relative_path
            for relative_path in artifacts
            if (output_dir / relative_path).exists()
        ]
        if existing:
            parser.error(
                "refusing to overwrite files in a non-project output directory; "
                "use --force to replace generated files"
            )

    for relative_path, generated in artifacts.items():
        path = output_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(generated, encoding="utf-8")
    print(f"Generated {len(artifacts)} config artifacts in {output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
