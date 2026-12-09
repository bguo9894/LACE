"""Aggregate verified 80-epoch VIFB CSVs into Camera-Ready tables with 3-seed mean ± SD and deltas."""
import argparse
import statistics
import sys
from pathlib import Path

import pandas as pd

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
from vifb_metrics import METRICS, METRIC_PROTOCOL

MAIN_FAMILIES = ("evif", "lace", "concat", "spatial_gate", "attention")
ROBUSTNESS_FAMILIES = ("evif", "lace", "concat", "spatial_gate", "attention", "no_reliability")
ABLATION_FAMILIES = ("lace", "no_reg", "no_reliability", "no_meet", "no_join")
CORRUPTIONS = ("event_dropout", "event_noise", "hot_pixels", "ir_blur", "low_light", "overexposure")
SEEDS = (0, 1, 2)
SENSITIVITY_METHODS = (
    "lace_seed0",
    "no_reg_seed0",
    "sensitivity_reliability_floor_0.5_seed0",
    "sensitivity_reliability_floor_0.9_seed0",
    "sensitivity_tau_0.0001_seed0",
    "sensitivity_tau_0.01_seed0",
    "sensitivity_lambda_0.01_seed0",
)


def _read_single_row(summary_csv, expected_method, expected_split, expected_count):
    if not summary_csv.is_file():
        raise FileNotFoundError(f"Missing evaluation summary CSV: {summary_csv}")
    df = pd.read_csv(summary_csv)
    if len(df) != 1:
        raise ValueError(f"Expected 1 row in {summary_csv}, found {len(df)}")
    row = df.iloc[0].to_dict()
    if row.get("metric_protocol") != METRIC_PROTOCOL:
        raise ValueError(f"Protocol mismatch in {summary_csv}: {row.get('metric_protocol')}")
    if row.get("method") != expected_method or row.get("split") != expected_split:
        raise ValueError(f"Method/split mismatch in {summary_csv}: {row.get('method')}/{row.get('split')}")
    if int(row.get("sample_count", -1)) != expected_count:
        raise ValueError(f"Sample count mismatch in {summary_csv}: {row.get('sample_count')} != {expected_count}")
    for metric in METRICS:
        val = float(row[metric])
        if not pd.notna(val):
            raise ValueError(f"Nonfinite {metric} in {summary_csv}")
    return row


def _check_group_consistency(rows, label):
    if not rows:
        return
    manifest_shas = {str(r["sample_manifest_sha256"]) for r in rows}
    ref_shas = {str(r["reference_list_sha256"]) for r in rows}
    if len(manifest_shas) != 1:
        raise ValueError(f"Mismatched sample_manifest_sha256 in {label}: {manifest_shas}")
    if len(ref_shas) != 1:
        raise ValueError(f"Mismatched reference_list_sha256 in {label}: {ref_shas}")


def _mean_sd(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, sd


def _load_family_case(eval_root, families, case_name, summary_filename, expected_count):
    by_family = {}
    all_rows = []
    for fam in families:
        seed_rows = []
        for s in SEEDS:
            method_name = f"{fam}_seed{s}"
            path = eval_root / method_name / case_name / summary_filename
            row = _read_single_row(path, method_name, case_name, expected_count)
            seed_rows.append(row)
            all_rows.append(row)
        by_family[fam] = seed_rows
    _check_group_consistency(all_rows, f"{case_name}/{summary_filename}")
    return by_family


def build_clean_table(eval_root, families, summary_filename, expected_count, ref_family):
    by_family = _load_family_case(eval_root, families, "clean", summary_filename, expected_count)
    ref_means = {m: statistics.mean(float(r[m]) for r in by_family[ref_family]) for m in METRICS}
    out = []
    for fam in families:
        rec = {"family": fam, "seeds": len(SEEDS), "sample_count": expected_count}
        for m in METRICS:
            vals = [float(r[m]) for r in by_family[fam]]
            mean, sd = _mean_sd(vals)
            rec[f"{m}_mean"] = mean
            rec[f"{m}_sd"] = sd
            rec[f"{m}_vs_{ref_family}_pct"] = (mean - ref_means[m]) / ref_means[m] * 100.0
        out.append(rec)
    return pd.DataFrame(out)


def build_robustness_table(eval_root, summary_filename, expected_count):
    clean_by_fam = _load_family_case(eval_root, ROBUSTNESS_FAMILIES, "clean", summary_filename, expected_count)
    out = []
    for condition in ("clean", *CORRUPTIONS):
        cond_by_fam = (
            clean_by_fam
            if condition == "clean"
            else _load_family_case(eval_root, ROBUSTNESS_FAMILIES, condition, summary_filename, expected_count)
        )
        for fam in ROBUSTNESS_FAMILIES:
            rec = {"condition": condition, "family": fam, "seeds": len(SEEDS), "sample_count": expected_count}
            for m in METRICS:
                vals = [float(r[m]) for r in cond_by_fam[fam]]
                cvals = [float(r[m]) for r in clean_by_fam[fam]]
                deltas = [v - cv for v, cv in zip(vals, cvals)]
                pcts = [(v - cv) / cv * 100.0 for v, cv in zip(vals, cvals)]
                mean, sd = _mean_sd(vals)
                d_mean, d_sd = _mean_sd(deltas)
                p_mean, p_sd = _mean_sd(pcts)
                rec[f"{m}_mean"] = mean
                rec[f"{m}_sd"] = sd
                rec[f"{m}_delta_clean_mean"] = d_mean
                rec[f"{m}_delta_clean_sd"] = d_sd
                rec[f"{m}_pct_clean_mean"] = p_mean
                rec[f"{m}_pct_clean_sd"] = p_sd
            out.append(rec)
    return pd.DataFrame(out)


def build_sensitivity_table(eval_root):
    rows = []
    for name in SENSITIVITY_METHODS:
        path = eval_root / name / "development" / "summary_1309.csv"
        rows.append(_read_single_row(path, name, "development", 1309))
    _check_group_consistency(rows, "sensitivity/development")
    out = []
    for r in rows:
        rec = {"method": r["method"], "sample_count": 1309}
        for m in METRICS:
            rec[m] = float(r[m])
        out.append(rec)
    return pd.DataFrame(out)


def _format_md_table(df, cols, title):
    lines = [f"## {title}", "", "| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for col in cols:
            if col in METRICS and f"{col}_mean" not in df.columns:
                cells.append(f"{row[col]:.4f}")
            elif f"{col}_mean" in df.columns:
                cells.append(f"{row[f'{col}_mean']:.4f} ± {row[f'{col}_sd']:.4f}")
            else:
                cells.append(str(row[col]))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def aggregate_all(eval_root, output_dir, include_sensitivity=True):
    eval_root = Path(eval_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {}
    for tag, fname, count in (("4863", "summary_4863.csv", 4863), ("1000", "summary_1000.csv", 1000)):
        t1 = build_clean_table(eval_root, MAIN_FAMILIES, fname, count, ref_family="evif")
        t2 = build_robustness_table(eval_root, fname, count)
        t3 = build_clean_table(eval_root, ABLATION_FAMILIES, fname, count, ref_family="lace")

        t1.to_csv(output_dir / f"table1_clean_{tag}.csv", index=False)
        t2.to_csv(output_dir / f"table2_robustness_{tag}.csv", index=False)
        t3.to_csv(output_dir / f"table3_ablation_{tag}.csv", index=False)
        outputs[f"table1_{tag}"] = t1
        outputs[f"table2_{tag}"] = t2
        outputs[f"table3_{tag}"] = t3

    md_sections = [
        "# Camera-Ready 80-Epoch Aggregated Results",
        "",
        _format_md_table(outputs["table1_4863"], ["family", *METRICS], "Table 1a: Clean Holdout (Full 4,863 Frames, 3 Seeds)"),
        _format_md_table(outputs["table1_1000"], ["family", *METRICS], "Table 1b: Clean Holdout (Sliced 1,000 Frames, 3 Seeds)"),
        _format_md_table(outputs["table3_4863"], ["family", *METRICS], "Table 3a: From-Scratch Ablations (Full 4,863 Frames, 3 Seeds)"),
        _format_md_table(outputs["table2_4863"], ["condition", "family", *METRICS], "Table 2: Robustness (Full 4,863 Frames, 3 Seeds)"),
    ]

    if include_sensitivity:
        t4 = build_sensitivity_table(eval_root)
        t4.to_csv(output_dir / "table4_sensitivity_dev1309.csv", index=False)
        outputs["table4_dev1309"] = t4
        md_sections.append(
            _format_md_table(t4, ["method", *METRICS], "Table 4: 80-Epoch Development Sensitivity (1,309 Frames, Seed 0)")
        )

    (output_dir / "CAMERA_READY_TABLES.md").write_text("\n".join(md_sections))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-sensitivity", action="store_true")
    args = parser.parse_args()
    aggregate_all(args.eval_root, args.output_dir, include_sensitivity=not args.skip_sensitivity)
    print("Aggregated tables written to:", args.output_dir)


if __name__ == "__main__":
    main()
