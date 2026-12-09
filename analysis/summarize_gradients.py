"""Pure-CPU 3-seed aggregator for read-only SeaFusion vs. lattice gradient audits (epochs 1, 20, 40, 80)."""
import argparse
from pathlib import Path
import statistics
import sys

import pandas as pd

PKG_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = PKG_ROOT / "task3"
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))

from utils.protocol import PROTOCOL_ID

METRIC_COLS = (
    "grad_sea_norm",
    "grad_lat_norm",
    "grad_ratio_lat_over_sea",
    "grad_cosine_sim",
    "loss_sea",
    "loss_lat_weighted",
)


def _mean_sd(vals):
    clean = [float(v) for v in vals if pd.notna(v)]
    if not clean:
        return float("nan"), float("nan")
    mean = statistics.mean(clean)
    sd = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return mean, sd


def summarize_gradient_tables(input_csvs, expected_seeds=(0, 1, 2), expected_epochs=(1, 20, 40, 80)):
    frames = [pd.read_csv(p) for p in input_csvs]
    if not frames:
        raise ValueError("No gradient summary CSV files provided")
    df = pd.concat(frames, ignore_index=True)

    required = {"protocol", "seed", "epoch", "param_group", "model_unchanged", *METRIC_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in gradient summary: {sorted(missing)}")

    protocols = set(df["protocol"].astype(str))
    if protocols != {PROTOCOL_ID}:
        raise ValueError(f"Unexpected protocol(s): {protocols} != {{{PROTOCOL_ID}}}")

    if not bool(df["model_unchanged"].astype(bool).all()):
        raise ValueError("Refusing to summarize gradient run where model_unchanged is False")

    pairs = {(int(r["seed"]), int(r["epoch"])) for _, r in df.iterrows()}
    expected_pairs = {(int(s), int(e)) for s in expected_seeds for e in expected_epochs}
    if pairs != expected_pairs:
        raise ValueError(f"Incomplete (seed, epoch) grid: missing={sorted(expected_pairs - pairs)}")

    group_order = list(dict.fromkeys(df["param_group"].astype(str)))
    rows = []
    for epoch in sorted(int(e) for e in expected_epochs):
        for gname in group_order:
            sub = df[(df["epoch"].astype(int) == epoch) & (df["param_group"].astype(str) == gname)]
            if len(sub) != len(expected_seeds):
                raise ValueError(f"Expected {len(expected_seeds)} seeds for epoch={epoch}, group={gname}; got {len(sub)}")
            rec = {"protocol": PROTOCOL_ID, "epoch": epoch, "param_group": gname, "seeds": len(sub)}
            for col in METRIC_COLS:
                mean, sd = _mean_sd(sub[col].tolist())
                rec[f"{col}_mean"] = mean
                rec[f"{col}_sd"] = sd
            rows.append(rec)
    return pd.DataFrame(rows)


def render_gradient_md(df):
    cols = ["epoch", "param_group", "grad_sea_norm", "grad_lat_norm", "grad_ratio_lat_over_sea", "grad_cosine_sim"]
    lines = ["## Read-Only Gradient Audit (3-Seed Mean ± SD)", "", "| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = [str(int(r["epoch"])), str(r["param_group"])]
        for col in ("grad_sea_norm", "grad_lat_norm", "grad_ratio_lat_over_sea", "grad_cosine_sim"):
            cells.append(f"{r[col + '_mean']:.4e} ± {r[col + '_sd']:.4e}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csvs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--expected-epochs", nargs="+", type=int, default=[1, 20, 40, 80])
    args = parser.parse_args()

    out_df = summarize_gradient_tables(
        args.input_csvs,
        expected_seeds=args.expected_seeds,
        expected_epochs=args.expected_epochs,
    )
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_dir / "gradient_summary_3seed.csv", index=False)
    (out_dir / "gradient_summary_3seed.md").write_text(render_gradient_md(out_df))
    print(f"Wrote {len(out_df)} summary rows -> {out_dir}")


if __name__ == "__main__":
    main()
