#!/usr/bin/env python3
"""Reproduce the Table A2 sentiment predictions or refit the classifiers."""

import argparse
from contextlib import nullcontext
import csv
import json
import os
from pathlib import Path
import sys

from sentiment_training import inference, prepare


def use_archive(args):
    from sentiment_training.release_io import archive

    print(json.dumps(archive(args.output_dir, args.cache_dir), indent=2, default=str))


def train(args, labels, tasks):
    import train_sentiment_models as legacy

    if args.output_dir == prepare.PACKAGE or prepare.PACKAGE in args.output_dir.parents:
        raise ValueError('--do_train requires a protected run directory outside the replication package')
    options = ['--labels', str(labels), '--run-dir', str(args.output_dir), '--gpu', str(args.gpu), '--cpu-offload']
    if args.task_ids:
        options.extend(['--task-id', *args.task_ids])
    if args.dry_run:
        options.append('--dry-run')
    elif os.name == 'nt':
        raise RuntimeError('run --do_train under Linux or WSL with a CUDA GPU')
    elif not (args.output_dir / 'run.json').is_file():
        # Load the pinned base-model snapshots from the Hugging Face cache.
        prepare.load_data(labels, prepare.DATA / 'split_ids.json', release=True)
        from huggingface_hub import constants

        cache = Path(args.hf_cache_dir or constants.HF_HUB_CACHE).expanduser().resolve()
        for task in tasks:
            inference.base_snapshot(task, cache)
        options.extend(['--cache-root', str(cache)])
    legacy.main(options, release_labels=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == [inference.WORKER_OPTION]:
        return inference.worker_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--no_inference', '--no-inference', action='store_true',
                       help='Use the public archived predictions without a token, GPU or weights')
    modes.add_argument('--do_train', '--do-train', action='store_true',
                       help='Refit from pinned base weights with a persistent private --labels path and protected run directory')
    parser.add_argument('--labels', type=Path,
                        help='Private bank,title,final_label CSV in the delivered order. Inference prompts for access if omitted.')
    parser.add_argument('--output-dir', '--output_dir', '--run-dir', type=Path,
                        help='Output directory. Defaults to the package data directory, or an external run directory for training.')
    parser.add_argument('--cache-dir', '--cache_dir', type=Path, help='Cache for Drive release assets')
    parser.add_argument('--hf-cache-dir', '--cache-root', type=Path, help='Hugging Face Hub cache for pinned base models')
    parser.add_argument('--gpu', type=int, default=0, help='Physical CUDA GPU index')
    parser.add_argument('--task-id', dest='task_ids', nargs='+', metavar='MODEL',
                        help='Restrict training or inference to these Table A2 model names')
    parser.add_argument('--limit-per-split', type=int, help='Run a sample of this many rows per split and write a separate sample CSV')
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument('--cpu-offload', action='store_true',
                           help='Use a 14 GiB GPU memory budget and CPU offload for the LoRA classifier (default)')
    placement.add_argument('--full-gpu', dest='cpu_offload', action='store_false',
                           help='Place the LoRA classifier and its adapter entirely on CUDA for inference')
    parser.set_defaults(cpu_offload=True)
    parser.add_argument('--dry-run', action='store_true', help='Check the private input and show the model plan')
    args = parser.parse_args(argv)
    default_output = prepare.PACKAGE.parent / 'sentiment_training_output' if args.do_train else prepare.PACKAGE / 'data'
    args.output_dir = (args.output_dir or default_output).expanduser().resolve()
    if args.gpu < 0:
        parser.error('--gpu must be nonnegative')
    if args.limit_per_split is not None and (args.limit_per_split < 1 or args.do_train or args.no_inference):
        parser.error('--limit-per-split must be positive and applies only to inference')
    if args.no_inference:
        if args.task_ids or args.dry_run:
            parser.error('--no_inference exports the whole prediction archive')
        use_archive(args)
        return

    labels_env = os.environ.get('IJF_SENTIMENT_LABELS')
    labels = args.labels or (Path(labels_env) if labels_env else None)
    tasks, _ = inference.configured_tasks(args.task_ids)
    if args.do_train:
        if labels is None:
            parser.error('--do_train requires a persistent private --labels path or IJF_SENTIMENT_LABELS')
        train(args, prepare.private_path(labels), tasks)
        return

    from sentiment_training.release_io import ReviewTokenError, private_labels

    try:
        with (private_labels() if labels is None else nullcontext(labels)) as source:
            try:
                data = prepare.load_data(source, prepare.DATA / 'split_ids.json', release=True)
            except (csv.Error, OSError, UnicodeError):
                raise ValueError('Could not read the authorized labels CSV or fixed split files.') from None
            if args.dry_run:
                result = {'mode': 'inference plan', 'rows': {split: len(rows) for split, rows in data.items()},
                          'tasks': [{key: task[key] for key in ('id', 'display_name', 'model_id', 'revision')} for task in tasks]}
            else:
                data = {split: [{'sample_id': row['sample_id'], 'label': row['label']} for row in rows]
                        for split, rows in data.items()}
                result = inference.run_isolated(source, data, tasks, args.output_dir, args.cache_dir,
                                                args.hf_cache_dir, args.gpu, args.limit_per_split,
                                                cpu_offload=args.cpu_offload)
    except ReviewTokenError as error:
        print(f"{error} Switching to the full public prediction archive (--no_inference).", file=sys.stderr)
        if args.dry_run:
            print(json.dumps({'mode': 'archive plan', 'output_dir': str(args.output_dir)}))
        else:
            use_archive(args)
        return
    print(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (csv.Error, OSError, ValueError, RuntimeError, ImportError) as error:
        raise SystemExit(str(error)) from None
