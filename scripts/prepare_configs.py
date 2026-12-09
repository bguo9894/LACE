#!/usr/bin/env python3
"""Materialize local split lists and JSON configs from portable LACE templates."""
import argparse
import copy
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
TEMPLATES_DIR = REPO_ROOT / "configs"

CORE_TEMPLATE_TO_METHOD = {
    "evif": "evif",
    "lace": "lace",
    "concat": "concat",
    "spatial_gate": "spatial_gate",
    "attention": "attention",
    "ablation_no_reg": "no_reg",
    "ablation_no_reliability": "no_reliability",
    "ablation_no_meet": "no_meet",
    "ablation_no_join": "no_join",
}

SENSITIVITY_TEMPLATE_TO_METHOD = {
    "reliability_floor_0.5": "sensitivity_reliability_floor_0.5",
    "reliability_floor_0.9": "sensitivity_reliability_floor_0.9",
    "tau_0.0001": "sensitivity_tau_0.0001",
    "tau_0.01": "sensitivity_tau_0.01",
    "lambda_0.01": "sensitivity_lambda_0.01",
}


def _replace_placeholders(obj, replacements):
    if isinstance(obj, dict):
        return {k: _replace_placeholders(v, replacements) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replace_placeholders(v, replacements) for v in obj]
    if isinstance(obj, str):
        if obj in replacements:
            return replacements[obj]
        out = obj
        for key, value in replacements.items():
            if isinstance(value, str):
                out = out.replace(key, value)
        return out
    return obj


def _assert_no_placeholders(obj, path_hint):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_placeholders(v, f"{path_hint}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_placeholders(v, f"{path_hint}[{i}]")
    elif isinstance(obj, str) and "__" in obj:
        for token in (
            "__SPLITS_DIR__",
            "__RUNS_ROOT__",
            "__PRETRAINED_E2VID__",
            "__CHECKPOINTS_ROOT__",
            "__SPLIT_AUDIT__",
            "__UPSTREAM_PROVENANCE__",
            "__JOB_NAME__",
            "__VALID_SPLIT__",
            "__SEED__",
        ):
            if token in obj:
                raise ValueError(f"Unreplaced placeholder {token} in {path_hint}: {obj!r}")


def materialize_splits(data_root, splits_out):
    splits_src = DATA_DIR / "splits"
    splits_out.mkdir(parents=True, exist_ok=True)
    written = []
    for src in sorted(splits_src.glob("*.txt")):
        lines = []
        for raw in src.read_text().splitlines():
            rel = raw.strip()
            if rel:
                lines.append(str(data_root / rel))
        dst = splits_out / src.name
        dst.write_text("\n".join(lines) + "\n")
        written.append(dst)
    return written


def materialize_configs(
    data_root,
    runs_root,
    checkpoints_root=None,
    pretrained_e2vid=None,
    splits_out=None,
    configs_out=None,
    seeds=(0, 1, 2),
):
    data_root = Path(data_root).expanduser().resolve()
    runs_root = Path(runs_root).expanduser().resolve()
    checkpoints_root = (
        Path(checkpoints_root).expanduser().resolve()
        if checkpoints_root
        else (REPO_ROOT / "checkpoints").resolve()
    )
    pretrained_e2vid = (
        Path(pretrained_e2vid).expanduser().resolve()
        if pretrained_e2vid
        else (checkpoints_root / "update_reconstruction_model.pth")
    )
    splits_out = (
        Path(splits_out).expanduser().resolve()
        if splits_out
        else (DATA_DIR / "splits_local").resolve()
    )
    configs_out = (
        Path(configs_out).expanduser().resolve()
        if configs_out
        else (REPO_ROOT / "configs_local").resolve()
    )

    materialize_splits(data_root, splits_out)

    common = {
        "__SPLITS_DIR__": str(splits_out),
        "__RUNS_ROOT__": str(runs_root),
        "__CHECKPOINTS_ROOT__": str(checkpoints_root),
        "__PRETRAINED_E2VID__": str(pretrained_e2vid),
        "__SPLIT_AUDIT__": str((DATA_DIR / "split_audit.json").resolve()),
        "__UPSTREAM_PROVENANCE__": str((DATA_DIR / "upstream_provenance.json").resolve()),
    }

    generated = []

    # Task 1
    t1_tpl = json.loads((TEMPLATES_DIR / "task1" / "e2vid.json").read_text())
    t1_cfg = _replace_placeholders(t1_tpl, common)
    _assert_no_placeholders(t1_cfg, "task1/e2vid.json")
    t1_out = configs_out / "task1" / "e2vid.json"
    t1_out.parent.mkdir(parents=True, exist_ok=True)
    t1_out.write_text(json.dumps(t1_cfg, indent=2) + "\n")
    generated.append(t1_out)

    # Task 2
    t2_tpl = json.loads((TEMPLATES_DIR / "task2" / "efnet_deblur.json").read_text())
    t2_cfg = _replace_placeholders(t2_tpl, common)
    _assert_no_placeholders(t2_cfg, "task2/efnet_deblur.json")
    t2_out = configs_out / "task2" / "efnet_deblur.json"
    t2_out.parent.mkdir(parents=True, exist_ok=True)
    t2_out.write_text(json.dumps(t2_cfg, indent=2) + "\n")
    generated.append(t2_out)

    # Task 3 (train, holdout, development)
    task3_specs = []
    for tpl_stem, method in CORE_TEMPLATE_TO_METHOD.items():
        tpl = json.loads((TEMPLATES_DIR / "task3" / "core" / f"{tpl_stem}.json").read_text())
        for seed in seeds:
            task3_specs.append((f"{method}_seed{int(seed)}", int(seed), tpl))
    for tpl_stem, method in SENSITIVITY_TEMPLATE_TO_METHOD.items():
        tpl = json.loads((TEMPLATES_DIR / "task3" / "sensitivity" / f"{tpl_stem}.json").read_text())
        task3_specs.append((f"{method}_seed0", 0, tpl))

    for split_kind, valid_split in (("train", "development"), ("holdout", "holdout"), ("development", "development")):
        out_dir = configs_out / "task3" / split_kind
        out_dir.mkdir(parents=True, exist_ok=True)
        for job_name, seed, tpl in task3_specs:
            repl = dict(common)
            repl["__JOB_NAME__"] = job_name
            repl["__VALID_SPLIT__"] = valid_split
            repl["__SEED__"] = int(seed)
            cfg = _replace_placeholders(copy.deepcopy(tpl), repl)
            _assert_no_placeholders(cfg, f"task3/{split_kind}/{job_name}.json")
            out_path = out_dir / f"{job_name}.json"
            out_path.write_text(json.dumps(cfg, indent=2) + "\n")
            generated.append(out_path)

    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing evt_rec_h5_dataset/ and infrare_deblur_.../.")
    parser.add_argument("--runs-root", type=Path, required=True, help="Output directory for training/evaluation artifacts.")
    parser.add_argument("--checkpoints-root", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--pretrained-e2vid", type=Path, default=None, help="Optional Task 1 initialization weight path (update_reconstruction_model.pth).")
    parser.add_argument("--splits-out", type=Path, default=DATA_DIR / "splits_local")
    parser.add_argument("--configs-out", type=Path, default=REPO_ROOT / "configs_local")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    generated = materialize_configs(
        data_root=args.data_root,
        runs_root=args.runs_root,
        checkpoints_root=args.checkpoints_root,
        pretrained_e2vid=args.pretrained_e2vid,
        splits_out=args.splits_out,
        configs_out=args.configs_out,
        seeds=args.seeds,
    )
    print(f"Materialized {len(generated)} configs under {Path(args.configs_out).expanduser().resolve()}")


if __name__ == "__main__":
    main()
