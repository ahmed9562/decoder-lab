"""Pinned native mutmut entry point; also export native diffs and associations."""

import json
import sys
from importlib import import_module
from pathlib import Path


def main():
    if sys.argv[1:2] == ["generate"]:
        # Pinned native generation only: no custom mutator, statistics or verdicts.
        import os

        native = import_module("mutmut.__main__")
        native.set_mutant_under_test("mutant_generation")
        native.config()
        os.makedirs(native.get_mutants_dir(), exist_ok=True)
        native.copy_src_dir()
        native.copy_also_copy_files()
        native.setup_source_paths()
        native.store_lines_covered_by_tests()
        native.create_mutants(int(sys.argv[2]))
    elif sys.argv[1:] == ["export"]:
        get_diff_for_mutant = import_module(
            "mutmut.mutation.diff_apply"
        ).get_diff_for_mutant
        mangled_name_from_mutant_name = import_module(
            "mutmut.utils.format_utils"
        ).mangled_name_from_mutant_name

        work = Path.cwd()
        stats_path = work / "mutants/mutmut-stats.json"
        stats = (
            json.loads(stats_path.read_text(encoding="utf-8"))
            if stats_path.exists()
            else {}
        )
        mapping = stats.get("tests_by_mangled_function_name", {})
        diffs, associations = {}, {}
        for path in sorted((work / "mutants/src/decoderlab").rglob("*.meta")):
            source = path.relative_to(work / "mutants").as_posix().removesuffix(".meta")
            data = json.loads(path.read_text(encoding="utf-8"))
            for key in data["exit_code_by_key"]:
                diffs[key] = get_diff_for_mutant(key, path=source)
                associations[key] = sorted(
                    mapping.get(mangled_name_from_mutant_name(key), [])
                )
        for name, value in (("diffs", diffs), ("associations", associations)):
            (work / f"{name}.json").write_text(
                json.dumps(value) + "\n", encoding="utf-8"
            )
    else:
        import_module("mutmut.__main__").cli()


if __name__ == "__main__":
    main()
