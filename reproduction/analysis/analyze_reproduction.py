"""CPU-only inspection of reproduction reports. Never executes archive contents."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import html
import json
import zipfile
from collections import Counter, defaultdict
from statistics import median

from reproduction.analysis.reproduction_records import Evidence, collect, identify

ROOT = Path(__file__).resolve().parents[2]


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        # Different recorded protocols must never be silently pooled.
        key = (
            row["case"],
            row["metric"],
            row["unit"],
            json.dumps(row["protocol"], sort_keys=True),
        )
        groups[key].append(row)
    return [
        {
            "case": k[0],
            "metric": k[1],
            "unit": k[2],
            "protocol": json.loads(k[3]),
            "n": len(v),
            "median": median(r["value"] for r in v),
            "minimum": min(r["value"] for r in v),
            "maximum": max(r["value"] for r in v),
        }
        for k, v in sorted(groups.items())
    ]


def compare(summary, reference):
    result = []
    for row in summary:
        candidates = [
            r
            for r in reference
            if (r["case"], r["metric"], r["unit"])
            == (row["case"], row["metric"], row["unit"])
        ]
        for ref in candidates:
            keys = set(ref["protocol"]) | set(row["protocol"])
            differences = sorted(
                k
                for k in keys
                if ref["protocol"].get(k) != row["protocol"].get(k)
                or k not in ref["protocol"]
                or k not in row["protocol"]
            )
            unknown = sorted(
                k
                for k in keys
                if ref["protocol"].get(k) is None or row["protocol"].get(k) is None
            )
            eligible = not differences and not unknown
            result.append(
                {
                    "case": row["case"],
                    "metric": row["metric"],
                    "unit": row["unit"],
                    "observed": row["median"],
                    "reference": ref["median"],
                    "eligible": eligible,
                    "differing_fields": differences,
                    "unknown_fields": unknown,
                    "delta": row["median"] - ref["median"] if eligible else None,
                    "percent_change": 100 * (row["median"] / ref["median"] - 1)
                    if eligible and ref["median"]
                    else None,
                }
            )
    return result


def paired_changes(rows):
    """Only pair repeated throughput observations sharing declared inputs/settings."""
    result = []
    for candidate in rows:
        if (
            candidate["metric"] not in {"tokens_per_second", "examples_per_second"}
            or not candidate["pairing"]
        ):
            continue
        case = candidate["case"]
        if case.endswith("/optimized"):
            baseline = case.removesuffix("/optimized") + "/baseline"
        elif case.startswith("standalone/") and case != "standalone/baseline":
            baseline = "standalone/baseline"
        elif case in {
            "all",
            "positive",
            "external",
            "gelu",
            "learned",
            "bias",
            "layernorm",
        }:
            baseline = "ours"
        else:
            continue
        matches = [
            r
            for r in rows
            if r["case"] == baseline
            and r["metric"] == candidate["metric"]
            and r["repeat"] == candidate["repeat"]
            and r["repeat"] is not None
            and r["pairing"] == candidate["pairing"]
            and r["value"] > 0
        ]
        if len(matches) == 1:
            result.append(
                {
                    "case": case,
                    "baseline": baseline,
                    "repeat": candidate["repeat"],
                    "speedup": candidate["value"] / matches[0]["value"],
                }
            )
    return result


def cell(value):
    value = str(value)
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


def analyze(source, output, study=None, root=None):
    output = Path(output).resolve()
    source = Path(source).resolve()
    if output == source or source.is_dir() and output.is_relative_to(source):
        raise ValueError("Analysis output must be outside the raw run directory")
    if output.exists() or output.with_suffix(".zip").exists():
        raise FileExistsError(
            "Choose a fresh analysis output path; existing reports are preserved"
        )
    view = Evidence(source, root)
    try:
        result = collect(view, study or identify(view))
    finally:
        view.close()
    result["summary"] = summarize(result["measurements"])
    registry = ROOT / "docs/data/reproduction/reference.json"
    reference = (
        json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else {}
    )
    result["comparisons"] = compare(
        result["summary"], reference.get(result["study"], [])
    )
    result["paired_changes"] = paired_changes(result["measurements"])
    result["format"] = 1
    statuses = Counter(r["status"] for r in result["jobs"])
    failed_checks = sum(not c["passed"] for c in result["checks"])
    result["assessment"] = {
        "job_statuses": dict(statuses),
        "explicit_checks": len(result["checks"]),
        "failed_checks": failed_checks,
        "invalid_jobs": sum(bool(j["issues"]) for j in result["jobs"]),
        "measurements": len(result["measurements"]),
    }
    lines = [
        "# Reproduction analysis",
        "",
        f"Study: `{result['study']}`",
        "",
        "## Evidence checks",
        "",
        f"Job statuses: {dict(statuses)}.",
        "",
        f"Explicit correctness assertions: {len(result['checks'])}; failed: {failed_checks}.",
        "",
        "Completion, correctness and comparison eligibility are separate. This report does not certify an entire reproduction as passed.",
        "",
        "Missing jobs may include conditional diagnostics. Consult the saved plan and gate before treating them as required.",
        "",
        "GPU measurements below were supplied by the run; this analysis performed CPU-only JSON validation.",
        "",
    ]
    lines += ["- " + issue for issue in result["issues"]]
    for job in result["jobs"]:
        lines += [
            f"- `{job['id']}`: {job['status']}; checks: {job['checks']}"
            + ("; " + "; ".join(job["issues"]) if job["issues"] else "")
        ]
    lines += [
        "",
        "## Measurements",
        "",
        "Median [minimum, maximum]; n counts completed valid job reports, not individual timed trials.",
        "",
        "| Case | Metric | Median | Range | n |",
        "| --- | --- | ---: | --- | ---: |",
    ]
    for row in result["summary"]:
        lines.append(
            f"| {row['case']} | {row['metric']} ({row['unit']}) | {row['median']:.6g} | {row['minimum']:.6g}Ã¢â‚¬â€œ{row['maximum']:.6g} | {row['n']} |"
        )
    lines += [
        "",
        "## Published comparison",
        "",
        "Signed changes describe measurements, not an automatic improvement. Accuracy deltas are percentage points. Positive time/memory changes mean more time/memory.",
        "",
        "A settings match is not proof of identical hardware operating conditions or historical source equivalence. Reference entries cover published measurements; absent entries remain unavailable.",
        "",
    ]
    for row in result["comparisons"]:
        if row["eligible"]:
            lines.append(
                f"- {row['case']} / {row['metric']}: {row['observed']:.6g} vs published {row['reference']:.6g}; delta {row['delta']:+.6g} {row['unit']}."
            )
        else:
            fields = sorted(set(row["differing_fields"] + row["unknown_fields"]))
            lines.append(
                f"- {row['case']} / {row['metric']}: reference {row['reference']:.6g} {row['unit']}; delta withheld (different or unavailable fields: {', '.join(fields)})."
            )
    if not result["comparisons"]:
        lines += ["No matching published reference entries for these measurements."]
    lines += [
        "",
        "## Within-run paired throughput",
        "",
        "Ratios below use matching repeat IDs and declared input/settings identities; unrelated medians are never paired.",
        "",
    ]
    for pair in result["paired_changes"]:
        lines.append(
            f"- {pair['case']} vs {pair['baseline']}, repeat {pair['repeat']}: {pair['speedup']:.4f}Ã—."
        )
    if not result["paired_changes"]:
        lines.append("No eligible paired throughput contrasts were established.")
    lines += [
        "",
        "## Limits and next steps",
        "",
        result["source_note"],
        "",
        "Retain the raw report archive alongside this analysis. Review failed/missing jobs before rerunning them; do not replace raw evidence. Throughput differences alone do not establish a hardware or implementation cause.",
        "",
        "Protocol fields, per-job issues, explicit assertions and unrounded measurements are in analysis.json and metrics.csv. Generated samples, when present, are retained in analysis.json; their length is not a quality score.",
        "",
    ]
    output.mkdir(parents=True)
    text = "\n".join(lines)
    (output / "report.md").write_text(text, encoding="utf-8")
    (output / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Reproduction analysis</title><style>body{max-width:1000px;margin:2rem auto;padding:1rem;font:16px system-ui}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><pre>'
        + html.escape(text)
        + "</pre>",
        encoding="utf-8",
    )
    (output / "analysis.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    fields = ["job", "case", "metric", "value", "unit", "repeat", "protocol", "pairing"]
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for row in result["measurements"]:
            writer.writerow(
                {
                    k: cell(json.dumps(v, sort_keys=True) if isinstance(v, dict) else v)
                    for k, v in row.items()
                }
            )
    with zipfile.ZipFile(
        output.with_suffix(".zip"), "x", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(output.iterdir()):
            archive.write(path, path.name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--study")
    parser.add_argument("--root", help="Run subdirectory inside an archive")
    args = parser.parse_args()
    result = analyze(args.reports, args.output, args.study, args.root)
    print(json.dumps(result["assessment"], indent=2))
    print("Readable report:", args.output / "report.html")
    print("Analysis archive:", args.output.with_suffix(".zip"))


if __name__ == "__main__":
    main()
