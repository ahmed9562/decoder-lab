"""Read experiment evidence without importing workers or executing archive code."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib
import json
import math
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath

MANIFESTS = {
    "manifest.json",
    "study_manifest.json",
    "experiment_manifest.json",
    "balance_manifest.json",
}
POSITIVE = {
    "passed",
    "finite",
    "logits_close",
    "argmax_equal",
    "ids_equal",
    "probe_matches_public",
    "all_question_predictions_match",
    "all_greedy_flags_match",
    "wrapper_logits_exact",
    "original_bundle_unchanged",
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def number(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"Expected finite numeric measurement, got {value!r}")
    return float(value)


class Evidence:
    """ZIP/directory view. No extraction, pickle, model loading or log execution."""

    def __init__(self, source, root=None):
        self.source = Path(source).resolve()
        self.archive = zipfile.ZipFile(self.source) if self.source.is_file() else None
        if self.archive:
            names = self.archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate archive members")
            for info in self.archive.infolist():
                self.safe(info.orig_filename.rstrip("/"))
                self.safe(info.filename.rstrip("/"))
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError("Archive symlink is not supported")
        elif self.source.is_dir():
            names = [
                p.relative_to(self.source).as_posix()
                for p in self.source.rglob("*")
                if p.is_file()
            ]
        else:
            raise FileNotFoundError(self.source)
        self.names = set(names)
        self.root = ""
        if root is not None:
            self.safe(root)
            self.root = root.rstrip("/") + "/"
        candidates = [
            n
            for n in names
            if PurePosixPath(n).name in MANIFESTS
            and (not self.root or n.startswith(self.root))
        ]
        # Prefer a manifest directly at the requested/root directory.
        direct = [
            n
            for n in candidates
            if n.rsplit("/", 1)[0] == self.root.rstrip("/") or "/" not in n
        ]
        candidates = direct or candidates
        if len(candidates) != 1:
            raise ValueError(
                "Expected one run manifest; analyze runs separately or use --root"
            )
        name = candidates[0]
        self.root = name.rsplit("/", 1)[0] + "/" if "/" in name else ""
        self.manifest_name = name.removeprefix(self.root)
        self.manifest = self.json(self.manifest_name)
        if not isinstance(self.manifest, dict):
            raise ValueError("Run manifest must be an object")

    @staticmethod
    def safe(name):
        if (
            not name
            or "\\" in name
            or ":" in name
            or name.startswith("/")
            or any(p in {"..", ".", ""} for p in name.split("/"))
        ):
            raise ValueError("Unsafe evidence member: " + name)

    def close(self):
        if self.archive:
            self.archive.close()

    def json(self, name, optional=False):
        self.safe(name)
        full = self.root + name
        if full not in self.names:
            if optional:
                return None
            raise ValueError("Missing evidence: " + name)
        if self.archive:
            if self.archive.getinfo(full).file_size > 32 * 1024**2:
                raise ValueError("JSON evidence exceeds 32 MiB: " + name)
            raw = self.archive.read(full)
        else:
            path = self.source / full
            if path.is_symlink() or not path.resolve().is_relative_to(self.source):
                raise ValueError("Evidence path escapes run directory")
            if path.stat().st_size > 32 * 1024**2:
                raise ValueError("JSON evidence exceeds 32 MiB: " + name)
            raw = path.read_bytes()
        return json.loads(
            raw.decode("utf-8-sig"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError("Nonfinite JSON: " + value)
            ),
        )


def identify(view):
    if view.manifest_name == "study_manifest.json":
        return "performance"
    if view.manifest_name == "balance_manifest.json":
        return "gpu_balance"
    if view.manifest_name == "experiment_manifest.json":
        return "correctness"
    plan = view.manifest.get("plan", {})
    if not isinstance(plan, dict):
        raise ValueError("Unrecognized report plan")
    settings = plan.get("settings", {})
    jobs = plan.get("jobs", [])
    if "part" in settings:
        return "model_comparison_study"
    if "train_data" in settings and "likelihood_atol" in settings:
        return "hellaswag_publication"
    if "target_tokens" in settings:
        return (
            "positive_combination"
            if any(j.get("implementation") == "positive" for j in jobs)
            else "native_architecture"
        )
    if jobs and "prompt" in jobs[0]:
        return "generation_showcase"
    if "dtype" in plan and jobs and jobs[0].get("id") == "correctness":
        return "generation_head"
    raise ValueError("Unrecognized study; no heuristic metric interpretation applied")


def checks(value, prefix=""):
    result = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = prefix + "." + str(key) if prefix else str(key)
            if key in POSITIVE or key.endswith("_passed"):
                if isinstance(child, bool):
                    result.append({"path": path, "passed": child})
            result.extend(checks(child, path))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            result.extend(checks(child, f"{prefix}[{i}]"))
    return result


def artifact_protocol(value):
    """Canonical keys, no paths. Snapshot digests do not recover provenance."""
    if not isinstance(value, dict):
        return {}
    result = {}
    for key in ("best.pt", "checkpoint", "model"):
        if key in value:
            result["weights"] = value[key]
    for key in ("tokenizer", "config", "dataset", "revision"):
        if key in value:
            result[key] = value[key]
    if "files" in value:
        files = {
            k: v
            for k, v in value["files"].items()
            if not k.startswith(("README", "LICENSE"))
        }
        result["snapshot"] = digest(files)
    return result


def measurement(
    rows, case, metric, value, unit, protocol, *, repeat=None, pairing=None
):
    rows.append(
        {
            "case": case,
            "metric": metric,
            "value": number(value),
            "unit": unit,
            "repeat": repeat,
            "protocol": protocol,
            "pairing": pairing or {},
        }
    )


def rank_reports(view, job_id, expected, issues):
    rows = []
    for rank in range(expected):
        found = None
        for name in (f"{job_id}/rank-{rank}.json", f"{job_id}/ranks/rank-{rank}.json"):
            found = view.json(name, optional=True)
            if found is not None:
                break
        if not isinstance(found, dict) or found.get("rank") != rank:
            issues.append(f"{job_id}: missing/invalid rank {rank}")
        else:
            rows.append(found)
    return rows


def phase_inventory(report):
    return {p.get("name"): p for p in report.get("phases", []) if isinstance(p, dict)}


def collect(view, study):
    manifest = view.manifest
    plan = manifest.get("plan", {})
    settings = (
        plan.get("settings", plan)
        if isinstance(plan, dict)
        else manifest.get("settings", {})
    )
    planned = plan.get("jobs", []) if isinstance(plan, dict) else plan
    actual = manifest.get("results", manifest.get("jobs", []))
    if study == "generation_showcase":
        actual = view.json("all_samples.json", optional=True) or []
    if not isinstance(planned, list) or not isinstance(actual, list):
        raise ValueError("Plan and job results must be lists")

    def key(row):
        return str(row.get("id", row.get("name", "")))

    expected = {key(j): j for j in planned}
    if len(expected) != len(planned) or "" in expected:
        raise ValueError("Missing or duplicate planned job ID")
    observed = {}
    issues, rows, jobs, assertions, samples = [], [], [], [], []
    for record in actual:
        name = key(record)
        if not name or name in observed:
            raise ValueError("Missing or duplicate result job ID: " + name)
        view.safe(name)
        observed[name] = record
    if not expected:
        issues.append("No declared job plan; completeness cannot be established")
    if set(observed) - set(expected):
        issues.append(
            "Unexpected result jobs: "
            + ", ".join(sorted(set(observed) - set(expected)))
        )
    assertions += checks(
        {k: manifest[k] for k in ("original_bundle_unchanged",) if k in manifest},
        "manifest",
    )
    for name, job in expected.items():
        record = observed.get(name, {})
        status = record.get("status", "missing")
        complete = status in {"completed", "complete"}
        row = {
            "id": name,
            "status": status,
            "reports": 0,
            "checks": "not_reported",
            "issues": [],
        }
        jobs.append(row)
        if not complete:
            continue
        try:
            if record.get("exit_code", record.get("returncode", 0)) != 0:
                raise ValueError("Completed job has nonzero exit code")
            if study in {"model_comparison_study", "generation_head"}:
                report = view.json(name + "/report.json")
                reports = [report]
            elif study == "generation_showcase":
                reports = [record]
            else:
                ranks = job.get(
                    "ranks", settings.get("ranks", len(job.get("visible", [0])))
                )
                if isinstance(ranks, list):
                    ranks = len(ranks)
                if study == "correctness" or job.get("kind") == "harness":
                    # Pilot uses a few single-file diagnostics rather than rank files.
                    report = view.json(name + "/parity.json", optional=True)
                    if report is None:
                        report = view.json(name + "/ranks/parity.json", optional=True)
                    reports = (
                        [report]
                        if report
                        else rank_reports(view, name, int(ranks), row["issues"])
                    )
                else:
                    reports = rank_reports(view, name, int(ranks), row["issues"])
                if len(reports) != int(ranks):
                    raise ValueError("Incomplete rank reports")
            row["reports"] = len(reports)
            if not reports or not all(isinstance(r, dict) for r in reports):
                raise ValueError("Invalid report schema")
            if any(
                r.get("status", "completed") not in {"completed", "complete"}
                for r in reports
            ):
                raise ValueError("Worker report is not completed")
            explicit = [
                item
                for i, report in enumerate(reports)
                for item in checks(report, f"{name}/report-{i}")
            ]
            assertions.extend(explicit)
            row["checks"] = (
                "failed"
                if any(not c["passed"] for c in explicit)
                else "passed"
                if explicit
                else "not_reported"
            )
            if row["issues"] or row["checks"] == "failed":
                raise ValueError(
                    "Missing rank data or an explicit correctness check failed"
                )
            extract(view, study, name, job, reports, settings, rows, samples)
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            OSError,
            ZeroDivisionError,
        ) as exc:
            # Keep other jobs and the raw input; never qualify a failed measurement.
            row["issues"].append(str(exc))
    gate_ids = {
        name
        for name, job in expected.items()
        if name in {"correctness", "cpu-gate"} or job.get("category") == "correctness"
    }
    blocked = any(
        j["id"] in gate_ids
        and (
            j["status"] not in {"completed", "complete"}
            or j["checks"] != "passed"
            or j["issues"]
        )
        for j in jobs
    )
    blocked = blocked or any(
        not c["passed"] for c in assertions if c["path"].startswith("manifest.")
    )
    if blocked:
        issues.append(
            "Required correctness/source-preservation gate failed or is incomplete; measurements withheld"
        )
        rows = []
    invalid = {j["id"] for j in jobs if j["issues"]}
    # Extractors append transactionally at job boundaries via the wrapper below.
    for job in jobs:
        if job["issues"]:
            issues.extend(f"{job['id']}: {message}" for message in job["issues"])
    return {
        "study": study,
        "settings": settings,
        "jobs": jobs,
        "checks": assertions,
        "issues": issues,
        "measurements": [r for r in rows if r["job"] not in invalid],
        "samples": samples,
        "source_digests_present": bool(manifest.get("source_sha256")),
        "source_note": "Historical source equivalence is not certified by matching declared fields. Source revisions/operating conditions can differ.",
    }


def extract(view, study, name, job, reports, settings, rows, samples):
    pending = []
    r = reports[0]
    protocol = {
        "gpu": r.get("gpu"),
        "torch": r.get("torch", r.get("versions", {}).get("torch")),
    }
    protocol.update(artifact_protocol(r.get("artifacts", {})))
    repeat = job.get("repeat", job.get("block"))
    if repeat is None and study in {"native_architecture", "positive_combination"}:
        match = re.match(r"r(\d+)-", name)
        repeat = int(match.group(1)) if match else None

    def add(case, metric, value, unit, extra=None, pairing=None):
        measurement(
            pending,
            case,
            metric,
            value,
            unit,
            {**protocol, **(extra or {})},
            repeat=repeat,
            pairing=pairing,
        )

    if study in {"performance", "gpu_balance"} and (
        job.get("kind") == "benchmark"
        or study == "gpu_balance"
        and job.get("condition", "").startswith(("gpu", "ddp", "resident"))
    ):
        from reproduction.performance.performance_study import reduce_ranks

        aggregate = reduce_ranks(reports)
        if (
            not aggregate.get("passed")
            or aggregate["skipped"]
            or aggregate["applied"] != aggregate["attempts"]
        ):
            raise ValueError(
                "Invalid rank aggregation or skipped/missing optimizer updates"
            )
        s = r["settings"]
        model = r.get("model_configuration", {})
        extra = {
            "ranks": len(reports),
            "microbatch": s["microbatch"],
            "accumulation": s["accumulation"],
            "warmup": s["warmup"],
            "steps": s["steps"],
            "initialization": s["initialization"],
            "compile_mode": s["compile_mode"],
            "precision": r.get("precision"),
            "context": model.get("block_size"),
            "dataset_identity": aggregate["dataset_identity_sha256"],
            "optimizer": digest(r["optimizer_configuration"]),
            "sampling": digest(r["sampling"]),
            "seed": s["seed"],
            "weights": r.get("input_checkpoint_sha256"),
            "tokenizer": r.get("input_tokenizer_sha256"),
            "prefetch": s.get("prefetch"),
            "monitoring": s.get("monitoring"),
            "detailed_profiler": s.get("detailed_profiler"),
            "observer": s.get("observer"),
        }
        pair = {
            k: aggregate.get(k)
            for k in (
                "input_checkpoint_sha256",
                "input_tokenizer_sha256",
                "dataset_identity_sha256",
                "seed",
                "precision",
                "source_step_sha256",
                "sampler_start",
                "sampler_end",
                "window_start_tokens",
                "window_end_tokens",
                "tokens",
            )
        }
        case = job["condition"]
        add(
            case,
            "tokens_per_second",
            aggregate["tokens_per_second"],
            "tokens/s",
            extra,
            pair,
        )
        add(
            case,
            "peak_allocated",
            max(r["peak_allocated_bytes"] for r in reports) / 1024**2,
            "MiB",
            extra,
        )
        add(
            case,
            "peak_reserved",
            max(r["peak_reserved_bytes"] for r in reports) / 1024**2,
            "MiB",
            extra,
        )
    elif study in {"native_architecture", "positive_combination"}:
        metrics = [r["throughput"]["training"] for r in reports]
        if (
            any(m != metrics[0] for m in metrics)
            or metrics[0]["skipped_updates_max_rank"]
        ):
            raise ValueError("Rank metric disagreement or skipped optimizer update")
        value = metrics[0]
        if not math.isclose(
            number(value["global_tokens"]) / number(value["max_rank_seconds"]),
            number(value["global_tokens_per_second"]),
            rel_tol=1e-10,
        ):
            raise ValueError("Throughput arithmetic mismatch")
        extra = {
            "ranks": len(reports),
            "batch": r["batch"],
            "accumulation": r["accumulation"],
            "compile_mode": r["compile_mode"],
            "fullgraph": r["fullgraph"],
            "steps": value["steps"],
            "global_tokens": value["global_tokens"],
            "parameters": r["parameters"],
            "precision": r.get("precision"),
            "input_banks": digest([p["input_sha256"] for p in reports]),
        }
        pair = {
            "input_banks": [p["input_sha256"] for p in reports],
            "global_tokens": value["global_tokens"],
            "batch": r["batch"],
            "accumulation": r["accumulation"],
            "compile_mode": r["compile_mode"],
        }
        add(
            job["implementation"],
            "tokens_per_second",
            value["global_tokens_per_second"],
            "tokens/s",
            extra,
            pair,
        )
    elif study == "generation_head" and job.get("category") == "benchmark":
        from statistics import median

        trials = r["trials"]
        if not trials or any(
            t["generated_ids"] != trials[0]["generated_ids"] for t in trials
        ):
            raise ValueError("Missing trials or non-repeatable greedy outputs")
        extra = {
            "dtype": settings.get("dtype"),
            "compile": settings.get("compile"),
            "prompt": r["prompt_sha256"],
            **{
                k: job[k]
                for k in (
                    "prompt_length",
                    "use_cache",
                    "new_tokens",
                    "warmup",
                    "timed_trials",
                )
            },
        }
        case = f"T{job['prompt_length']}/cache-{int(job['use_cache'])}/{job['implementation']}"
        pair = {
            "prompt": r["prompt_sha256"],
            "artifacts": artifact_protocol(r["artifacts"]),
            "outputs": digest(trials[0]["generated_ids"]),
            **extra,
        }
        add(
            case,
            "tokens_per_second",
            median(number(t["tokens_per_second"]) for t in trials),
            "tokens/s",
            extra,
            pair,
        )
        for field in ("allocated", "reserved"):
            add(
                case,
                "peak_" + field,
                max(number(t[f"peak_{field}_bytes"]) for t in trials) / 1024**2,
                "MiB",
                extra,
            )
    elif study == "hellaswag_publication" and job.get("category") not in {
        "correctness",
        "integration",
    }:
        if any(
            p.get("measurement") != r.get("measurement")
            or p.get("artifacts") != r.get("artifacts")
            for p in reports
        ):
            raise ValueError("Rank measurement/artifact disagreement")
        m = r["measurement"]
        extra = {
            "ranks": len(reports),
            "dtype": settings.get("dtype"),
            "compile": settings.get("compile"),
            "questions": r["global_examples"],
            "mode": job["mode"],
            "batch_size": job["batch_size"],
            "chunk_size": job["chunk_size"],
            "warmup_local_examples": job["warmup_local_examples"],
        }
        case = "standalone/" + job["configuration"]
        pair = {
            "artifacts": artifact_protocol(r["artifacts"]),
            "questions": r["global_examples"],
            "ranks": len(reports),
            "dtype": settings.get("dtype"),
            "compile": settings.get("compile"),
        }
        for field, unit in (("seconds", "s"), ("examples_per_second", "questions/s")):
            add(
                case,
                field,
                m[field],
                unit,
                extra,
                pair if field == "examples_per_second" else None,
            )
        for field in ("allocated", "reserved"):
            add(
                case,
                "peak_" + field,
                max(number(p[f"peak_{field}_bytes"]) for p in reports) / 1024**2,
                "MiB",
                extra,
            )
    elif study == "hellaswag_publication" and job.get("category") == "integration":
        protocol.update(
            {
                "training_configuration": digest(r.get("training_config", {})),
                "model_configuration": digest(r.get("model_config", {})),
                "evaluation_protocol": digest(r.get("evaluation_protocol", {})),
            }
        )
        phases = [phase_inventory(p) for p in reports]
        if any(
            "training_after_evaluation" not in p
            or p["training_after_evaluation"].get("status") != "completed"
            for p in phases
        ):
            raise ValueError("Integration did not return to training")
        # Phase names and allocator scopes are explicit; no additive memory attribution.
        for phase in sorted(set.intersection(*(set(p) for p in phases))):
            values = [p[phase] for p in phases]
            case = "integration/" + job["configuration"] + "/" + phase
            if all("seconds" in p for p in values):
                add(
                    case,
                    "seconds",
                    max(number(p["seconds"]) for p in values),
                    "s",
                    {"ranks": len(reports)},
                )
            for field in ("allocated", "reserved"):
                key = f"peak_{field}_bytes"
                if all(key in p for p in values):
                    add(
                        case,
                        "peak_" + field,
                        max(number(p[key]) for p in values) / 1024**2,
                        "MiB",
                        {"ranks": len(reports)},
                    )
    elif study == "model_comparison_study" and job.get("case") == "full":
        p = {
            "batch_size": settings.get("batch_size"),
            "fewshot": settings.get("fewshot"),
            "context": settings.get("context"),
            "precision": settings.get("precision"),
            "harness_commit": r["harness_commit"],
            "dataset": r["dataset_sha256"],
            "artifacts": artifact_protocol(r["artifacts"]),
            "questions": r["examples"],
            "overflow_candidates": r["overflow_candidates"],
            "special_tokens": r["special_token_policy"],
        }
        predictions = view.json(name + "/predictions.json")
        if len(predictions) != r["examples"] or len(
            {v["id"] for v in predictions}
        ) != len(predictions):
            raise ValueError("Prediction coverage/identity mismatch")
        for prediction in predictions:
            scores = prediction["scores"]
            if len(scores) != 4 or not all(
                math.isfinite(number(score)) for score in scores
            ):
                raise ValueError("Invalid choice likelihoods")
            if prediction["prediction"] != max(range(4), key=lambda i: scores[i]):
                raise ValueError("Raw prediction disagrees with choice likelihoods")
            if prediction["correct"] != (
                prediction["prediction"] == prediction["label"]
            ) or prediction["normalized_correct"] != (
                prediction["normalized_prediction"] == prediction["label"]
            ):
                raise ValueError("Correctness flags disagree with predictions/labels")
        for field, metric in (
            ("correct", "acc,none"),
            ("normalized_correct", "acc_norm,none"),
        ):
            if not all(isinstance(v[field], bool) for v in predictions):
                raise ValueError("Prediction outcomes must be booleans")
            score = sum(v[field] for v in predictions) / len(predictions)
            if score != r["metrics"][metric]:
                raise ValueError(
                    "Aggregate accuracy disagrees with per-question outcomes"
                )
            add(
                job["model"],
                "accuracy" if field == "correct" else "accuracy_norm",
                100 * score,
                "%",
                p,
            )
    elif study == "model_comparison_study" and job.get("case") == "diagnostics":
        d = r["diagnostics"]
        for field in (
            "max_abs_B1_B4_likelihood_difference",
            "raw_answers_changed",
            "normalized_answers_changed",
        ):
            add(
                job["model"],
                field,
                d[field],
                "log-likelihood" if field.startswith("max_abs") else "questions",
                {"questions": d["examples"]},
            )
    elif study == "generation_showcase":
        samples.append(
            {
                k: r.get(k)
                for k in (
                    "id",
                    "prompt",
                    "continuation",
                    "seed",
                    "sampling",
                    "temperature",
                    "top_k",
                    "top_p",
                    "max_new_tokens",
                    "prompt_token_ids",
                    "generated_token_ids",
                )
            }
        )
        add(
            name,
            "generated_tokens",
            len(r["generated_token_ids"]),
            "tokens",
            {"prompt": r["prompt"], "seed": r["seed"], "sampling": r["sampling"]},
        )
    for row in pending:
        row["job"] = name
    rows.extend(pending)
