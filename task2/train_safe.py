# -*- coding: utf-8 -*-
"""Opt-in production entry: train.py --safe has the same CLI."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('-r', '--resume')
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument('--max-steps', type=int, help='Committed updates in THIS invocation')
    budget.add_argument('--full-run', action='store_true')
    budget.add_argument('--validation-batches', type=int, help='Bounded validation only; never updates selection')
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error('--max-steps must be positive')
    if args.validation_batches is not None and args.validation_batches <= 0:
        parser.error('--validation-batches must be positive')
    # Set before CUDA initialization. The runner requires one visible GPU.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from utils.safe_training import SafeEngine
    cfg = json.loads(Path(args.config).read_text())
    engine = None
    try:
        engine = SafeEngine(cfg, args.run_dir, args.resume, not args.full_run)
        if args.validation_batches:
            value = engine.validate(engine.progress['epoch'], args.validation_batches)
            (Path(args.run_dir) / 'partial_validation.json').write_text(json.dumps(dict(
                partial=True, used_for_selection=False, batches=args.validation_batches, losses=value), indent=2))
            engine.close()
        else:
            engine.train(args.max_steps)
    except BaseException as exc:
        run = Path(args.run_dir)
        if run.exists():
            (run / 'failure.json').write_text(json.dumps(dict(type=type(exc).__name__, message=str(exc)), indent=2))
        if engine:
            engine.close()
        raise


if __name__ == '__main__':
    main()
