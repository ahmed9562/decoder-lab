"""Flush per-test evidence so a native process crash cannot erase prior failures."""

import json


class TestJournal:
    __test__ = False

    def __init__(self, output):
        self.output = output
        self.stream = (output / "events.jsonl").open("a", encoding="utf-8")
        self.deselected = 0
        self.collection_errors = 0

    def pytest_deselected(self, items):
        self.deselected += len(items)

    def pytest_collectreport(self, report):
        if report.failed:
            self.collection_errors += 1

    def pytest_collection_finish(self, session):
        (self.output / "collection.json").write_text(
            json.dumps([item.nodeid for item in session.items]), encoding="utf-8"
        )
        (self.output / "selection.json").write_text(
            json.dumps(
                {
                    "selected": len(session.items),
                    "deselected": self.deselected,
                    "collection_errors": self.collection_errors,
                }
            ),
            encoding="utf-8",
        )

    def pytest_runtest_logreport(self, report):
        self.stream.write(
            json.dumps(
                {
                    "nodeid": report.nodeid,
                    "when": report.when,
                    "outcome": report.outcome,
                    "seconds": report.duration,
                    "detail": str(report.longrepr)
                    if report.failed or report.skipped
                    else "",
                }
            )
            + "\n"
        )
        self.stream.flush()

    def close(self):
        self.stream.close()


def read(output):
    path = output / "events.jsonl"
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                break  # Preserve only complete, flushed records before a crash.
            nodeid = event["nodeid"]
            module, *names = nodeid.split("::")
            classname = module.removesuffix(".py").replace("/", ".")
            if len(names) > 1:
                classname += "." + ".".join(names[:-1])
            row = rows.setdefault(
                nodeid,
                {
                    "nodeid": nodeid,
                    "id": classname + "::" + names[-1],
                    "status": None,
                    "seconds": 0,
                    "detail": "",
                },
            )
            row["seconds"] += event["seconds"]
            if event["outcome"] == "failed":
                row.update(
                    status="failed" if event["when"] == "call" else "error",
                    detail=event["detail"],
                )
            elif event["outcome"] == "skipped" and row["status"] not in {
                "failed",
                "error",
            }:
                row.update(status="skipped", detail=event["detail"])
            elif event["when"] == "call" and row["status"] is None:
                row["status"] = "passed"
    return [row for row in rows.values() if row["status"] is not None]
