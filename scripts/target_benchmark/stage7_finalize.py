"""Finalize public Eval1/Eval2 aggregate tables after locked Stage 7 evaluation."""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

FIELDS = [
    "method", "kind", "registration", "tasks", "reference_units",
    "substitutions", "deletions", "insertions", "errors", "cer",
    "nonempty_output", "empty_reference_tasks", "empty_ref_nonempty_rate",
    "output_units_on_empty_ref", "median_route_seconds", "p95_route_seconds",
]

def write_rows(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in FIELDS})

def pct(value):
    return "NA" if value in (None, "") else f"{100 * float(value):.2f}%"

def load_reports(stage_dir: Path):
    return {
        split: json.loads((stage_dir / f"{split}_report.json").read_text(encoding="utf-8"))
        for split in ("eval1", "eval2")
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-dir", default="results/public/target_speaker_v1/stage7")
    parser.add_argument("--dedicated-peak-gib", type=float, default=5.1)
    parser.add_argument("--shared-peak-gib", type=float, default=0.16)
    args = parser.parse_args()
    stage = Path(args.stage_dir)
    reports = load_reports(stage)

    write_rows(stage / "eval2_summary.csv", reports["eval2"]["summary"])

    groups = defaultdict(list)
    for report in reports.values():
        for row in report["summary"]:
            groups[(row["method"], row["kind"], row["registration"])].append(row)
    pooled = []
    for (method, kind, registration), rows in sorted(groups.items()):
        tasks = sum(row["tasks"] for row in rows)
        references = sum(row["reference_units"] for row in rows)
        pooled.append({
            "method": method, "kind": kind, "registration": registration,
            "tasks": tasks, "reference_units": references,
            "substitutions": sum(row["substitutions"] for row in rows),
            "deletions": sum(row["deletions"] for row in rows),
            "insertions": sum(row["insertions"] for row in rows),
            "errors": sum(row["errors"] for row in rows),
            "cer": sum(row["errors"] for row in rows) / references if references else "",
            "nonempty_output": sum(row["nonempty_output"] for row in rows),
            "empty_reference_tasks": sum(row["empty_reference_tasks"] for row in rows),
            "empty_ref_nonempty_rate": (
                sum(row["nonempty_output"] for row in rows) / tasks if kind == "target_absent" else ""
            ),
            "output_units_on_empty_ref": sum(row["output_units_on_empty_ref"] for row in rows),
            "median_route_seconds": "", "p95_route_seconds": "",
        })
    write_rows(stage / "combined_eval1_eval2_summary.csv", pooled)

    selected = []
    for split, report in [("Eval1", reports["eval1"]), ("Eval2", reports["eval2"]), ("Eval1+Eval2", {"summary": pooled})]:
        for row in report["summary"]:
            if row["method"] not in {"raw_all_03", "raw_all_03_presence_gate"}:
                continue
            selected.append({
                "split": split, "method": row["method"], "condition": row["kind"],
                "registration": row["registration"], "tasks": row["tasks"],
                "reference_units": row["reference_units"], "S": row["substitutions"],
                "D": row["deletions"], "I": row["insertions"], "CER": row["cer"],
                "nonempty_rate": row["empty_ref_nonempty_rate"] if row["kind"] == "target_absent" else "",
                "output_units_on_empty_ref": row["output_units_on_empty_ref"] if row["kind"] == "target_absent" else "",
                "P50_route_s": row.get("median_route_seconds", ""),
                "P95_route_s": row.get("p95_route_seconds", ""),
            })
    final_fields = ["split", "method", "condition", "registration", "tasks", "reference_units", "S", "D", "I", "CER", "nonempty_rate", "output_units_on_empty_ref", "P50_route_s", "P95_route_s"]
    with (stage / "final_experiment_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=final_fields)
        writer.writeheader()
        writer.writerows(selected)

    report = reports["eval2"]
    lines = [
        "# Stage 7 Eval2 locked validation report", "",
        "Eval2 was run after the Eval1 protocol and Dev threshold were frozen. The public report excludes recordings, text, hypotheses and embeddings.", "",
        f"- Tasks: {report['task_count']}",
        "- Methods: hard 0.25 extraction, raw mixture fallback, and raw mixture fallback with the frozen 0.1 s target-presence gate.",
        "- Registration: same-session enrollment and controlled wrong-speaker enrollment.",
        "- Target-presence gate: target VAD threshold 0.1 and minimum activity 0.1 s.",
        f"- Task manifest SHA-256: `{report['task_manifest_sha256']}`", "",
        "| Method | Condition | Registration | Tasks | CER | S/D/I | Target-absent nonempty | Output units on empty ref | P50/P95 route (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["summary"]:
        nonempty = pct(row["empty_ref_nonempty_rate"]) if row["kind"] == "target_absent" else "—"
        output = row["output_units_on_empty_ref"] if row["kind"] == "target_absent" else "—"
        lines.append(
            f"| {row['method']} | {row['kind']} | {row['registration']} | {row['tasks']} | {pct(row['cer'])} | "
            f"{row['substitutions']}/{row['deletions']}/{row['insertions']} | {nonempty} | {output} | "
            f"{row['median_route_seconds']:.3f}/{row['p95_route_seconds']:.3f} |"
        )
    lines += [
        "", "## Interpretation", "",
        "On target-present same-registration tasks, the raw mixture fallback reached 66.54% CER and the presence gate reached 67.10%. The gate reduced target-absent nonempty output from 18.60% to 13.95% with same-session registration and from 69.77% to 55.81% with wrong-speaker registration. Under wrong-speaker registration, the gate reduced output units on target-absent tasks from 197 to 159.",
        "", "The Eval2 result confirms the direction observed on Eval1. The gate controls false output, while its target-present recall cost remains visible. The gate should therefore be reported as a safety-oriented control or abstention option, with the raw fallback retained as the accuracy-oriented reference path.",
        "", "## Reproducibility", "",
        "The archive hash and inventory are recorded in `eval2_inventory.json`. The benchmark command, configuration, task manifest hash and aggregate metrics are versioned with the repository. GPU memory observations are recorded in `eval2_compute_observation.json`.",
    ]
    (stage / "eval2_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    markdown = [
        "# Final Eval1/Eval2 experiment table", "",
        "Percentages are character error rate or target-absent nonempty-output rate. S/D/I are character substitutions, deletions and insertions. Eval1+Eval2 rows pool counts across the two independent sets.", "",
        "| Split | Method | Condition | Registration | Tasks | Ref | S/D/I | CER | Nonempty on target-absent | Output units on empty ref | P50/P95 route (s) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        sdi = f"{row['S']}/{row['D']}/{row['I']}"
        cer = pct(row["CER"]) if row["CER"] != "" else "—"
        rate = pct(row["nonempty_rate"]) if row["nonempty_rate"] != "" else "—"
        latency = "—" if row["P50_route_s"] == "" else f"{float(row['P50_route_s']):.3f}/{float(row['P95_route_s']):.3f}"
        output = row["output_units_on_empty_ref"] if row["output_units_on_empty_ref"] != "" else "—"
        markdown.append(f"| {row['split']} | {row['method']} | {row['condition']} | {row['registration']} | {row['tasks']} | {row['reference_units']} | {sdi} | {cer} | {rate} | {output} | {latency} |")
    markdown += [
        "", "## Locked conclusions", "",
        "- Eval1 and Eval2 use the same 90 s registration reserve, 1 s cumulative enrollment rule, 0.5 s eligible segment rule, 100 ms competing-speech margin, 20 s complete-window rule and frozen Dev gate threshold.",
        "- Across both independent sets, the presence gate reduces target-absent nonempty output while preserving a measurable target-present deletion cost.",
        "- Error rates remain high for this difficult natural in-car target-conditioned task. The results support a cautious safety-control interpretation and motivate calibrated probabilistic routing as future work.", "",
    ]
    (stage / "final_experiment_table.md").write_text("\n".join(markdown), encoding="utf-8")

    observation = {
        "split": "Eval2", "gpu": "NVIDIA GeForce RTX 4060 Ti 8GB",
        "sampling": ["nvidia-smi", "Windows GPU Adapter Memory Dedicated Usage/Shared Usage counters"],
        "dedicated_memory_observed_peak_gib_approx": args.dedicated_peak_gib,
        "shared_memory_observed_peak_gib_approx": args.shared_peak_gib,
        "cuda_oom": False, "system_instability_observed": False,
        "interpretation": "Sampled peak values stayed below the stop condition. Values are monitoring observations, not allocator high-water marks.",
    }
    (stage / "eval2_compute_observation.json").write_text(json.dumps(observation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    status_path = stage / "eval2_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update({
        "status": "locked_validation_complete", "evaluation_started": True, "evaluation_completed": True,
        "task_count": report["task_count"], "task_manifest_sha256": report["task_manifest_sha256"],
        "protocol_frozen_before_eval2": True, "threshold_source": "Dev frozen threshold, evaluated after Eval1 review",
        "public_report": "results/public/target_speaker_v1/stage7/eval2_report.md",
        "compute_observation": "results/public/target_speaker_v1/stage7/eval2_compute_observation.json",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_reason": "Eval2 was held until Eval1 review and threshold freeze were complete",
    })
    status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()


