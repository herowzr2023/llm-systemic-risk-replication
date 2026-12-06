"""Run the fixed Table A2 classifiers in separate inference processes."""

import argparse
from contextlib import contextmanager
import csv
import errno
from itertools import chain
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from types import SimpleNamespace

from . import prediction_parser, prepare


SPLITS = ('train', 'validation', 'test')
PREDICTION_FIELDS = ('model', 'split', 'sample_id', 'true_label', 'predicted_label')
MODEL_FILES = ('*.json', '*.safetensors', 'pytorch_model*.bin', 'vocab.txt', '*.model', '*.tiktoken')
OFFLINE_FLAGS = ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')
WORKER_OPTION = '--_sentiment-inference-worker'
SAMPLE_FILE = 'sentiment_inference_sample.csv'
GATED_BASELINES = {
    'meta-llama/Meta-Llama-3-8B-Instruct': 'Llama-3-8B-Instruct',
    'meta-llama/Meta-Llama-3-8B': 'Llama-3-8B',
}
GATED_REASON = 'hugging_face_access_denied'
RUNTIMES = {
    'fitted': {'python': (3, 10), 'torch': '2.6.0+cu124', 'cuda': '12.4',
               'transformers': '4.57.1', 'requirements': 'code/requirements-sentiment.txt'},
    'baselines': {'python': (3, 12), 'torch': '2.13.0+cu130', 'cuda': '13.0',
                  'transformers': '4.57.6', 'requirements': 'code/requirements-sentiment-baselines.txt'},
}


class InferenceError(RuntimeError):
    """An inference failure whose message can be displayed without private input."""


class GatedModelUnavailable(InferenceError):
    """Hugging Face denied access to an optional baseline without a usable snapshot."""


def configured_tasks(task_ids=None):
    configs = prepare.load_configs(SimpleNamespace(
        families='both', task_ids=task_ids, llm_config=prepare.ROOT / 'configs/llm.json',
        bert_config=prepare.ROOT / 'bert/config.json',
    ))
    tasks = [dict(task, family='llm') for task in configs['llm']['tasks']]
    bert = configs['bert']['training']
    tasks.extend({**bert, **model, 'id': model['display_name'], 'family': 'bert'}
                 for model in configs['bert']['models'])
    return tasks, configs['llm']['fixed']


def snapshot_files_present(local, task):
    safe_weights = local / 'model.safetensors'
    safe_index = local / 'model.safetensors.index.json'
    bin_weights = local / 'pytorch_model.bin'
    if safe_index.is_file():
        shards = set(prepare.read(safe_index)['weight_map'].values())
        if not shards:
            raise ValueError('The cached weight index lists no shards.')
        has_weights = all((local / shard).is_file() for shard in shards)
    else:
        has_weights = safe_weights.is_file() or (task['family'] == 'bert' and bin_weights.is_file())
    has_tokenizer = (local / 'tokenizer.json').is_file() or (
        task['family'] == 'bert' and (local / 'vocab.txt').is_file())
    return (local / 'config.json').is_file() and has_tokenizer and has_weights


def is_gated_baseline(task):
    return task.get('regime') == 'untuned' and GATED_BASELINES.get(task['model_id']) == task['display_name']


def base_snapshot(task, hf_cache_dir, *, allow_gated_skip=False):
    from huggingface_hub import constants, get_hf_file_metadata, hf_hub_url, snapshot_download
    from huggingface_hub.errors import GatedRepoError

    repo, revision = task['model_id'], task['revision']
    cache = Path(hf_cache_dir or constants.HF_HUB_CACHE).expanduser().resolve()
    local = cache / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision
    if snapshot_files_present(local, task):
        return local
    check_gate = allow_gated_skip and is_gated_baseline(task)
    try:
        if check_gate:
            # snapshot_download can return a partial cache after an online lookup fails.
            get_hf_file_metadata(hf_hub_url(repo, 'config.json', revision=revision))
        snapshot = Path(snapshot_download(repo_id=repo, revision=revision, cache_dir=cache,
                                          allow_patterns=MODEL_FILES))
    except GatedRepoError as error:
        if not check_gate or getattr(error.response, 'status_code', None) not in (401, 403):
            raise
        if snapshot_files_present(local, task):
            return local
        raise GatedModelUnavailable() from None
    if check_gate and (snapshot.resolve() != local.resolve() or not snapshot_files_present(snapshot, task)):
        raise InferenceError('The pinned Hugging Face snapshot is incomplete or does not match the configured revision.')
    return snapshot


@contextmanager
def local_loader_imports():
    # The historical command-line modules set offline flags at import time.
    flags = {key: os.environ.get(key) for key in OFFLINE_FLAGS}
    try:
        yield
    finally:
        for key, value in flags.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def move_to_cuda(model, device):
    model.to(device)
    if any(tensor.device != device for tensor in chain(model.parameters(), model.buffers())):
        raise InferenceError('The model did not place all parameters and buffers on the selected CUDA device.')


def bert_predictions(task, data, model_dir, torch, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, set_seed

    with local_loader_imports():
        from .bert.train_search import ID_TO_LABEL, LABEL_TO_ID, input_text

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_seed(task['seed'])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        num_labels=len(ID_TO_LABEL), torch_dtype=torch.float32, attn_implementation='sdpa',
        output_loading_info=True,
    )
    if loading['missing_keys'] or loading['mismatched_keys']:
        raise ValueError('the selected checkpoint does not supply all classifier parameters')
    if model.config.id2label != {0: '负面', 1: '中性', 2: '正面'}:
        raise ValueError('the selected checkpoint uses an unexpected class mapping')
    move_to_cuda(model, device)
    model.eval()
    collate = DataCollatorWithPadding(tokenizer)
    results = {}
    batch_size = task['eval_batch']
    for split, rows in data.items():
        predictions = []
        with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            for start in range(0, len(rows), batch_size):
                batch = []
                for row in rows[start:start + batch_size]:
                    record = tokenizer(input_text(row, task['input_mode']), truncation=True,
                                       max_length=task['max_length'])
                    record['labels'] = LABEL_TO_ID[row['label']]
                    batch.append(record)
                inputs = collate(batch).to(device)
                predictions.extend(ID_TO_LABEL[label] for label in model(**inputs).logits.argmax(-1).tolist())
        results[split] = predictions
    return results


def llama_predictions(task, fixed, data, base, adapter, torch, device, *, cpu_offload=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with local_loader_imports():
        from .llm import evaluate_methods_v3, run_llm

    lora = task['regime'] == 'lora'
    torch.backends.cuda.matmul.allow_tf32 = not lora
    if not lora:
        random.seed(fixed['seed'])
        torch.manual_seed(fixed['seed'])
        torch.cuda.manual_seed_all(fixed['seed'])
    local = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(base, **local)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        use_safetensors=True, low_cpu_mem_usage=lora, **local,
    )
    if lora:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
        evaluate_methods_v3.runner.TEMPLATE_ID = task['train_args']['template_id']
    if lora and cpu_offload:
        from accelerate import dispatch_model, infer_auto_device_map

        placement = infer_auto_device_map(model, max_memory={0: '14GiB', 'cpu': '128GiB'},
                                          no_split_module_classes=['LlamaDecoderLayer'])
        if 'cpu' not in placement.values() or not {0, 'cuda:0'}.intersection(placement.values()) or 'disk' in placement.values():
            raise InferenceError('CPU offload requires CUDA and CPU placement without disk offload.')
        model = dispatch_model(model, device_map=placement, main_device=0, offload_buffers=True)
    else:
        move_to_cuda(model, device)
    model.requires_grad_(False)
    model.config.use_cache = True
    results = {}
    for split, rows in data.items():
        if lora:
            records = evaluate_methods_v3.sampling_records(
                model, tokenizer, rows, torch, device, fixed['emotion_inference_batch_size'],
                fixed['emotion_inference_seed'],
            )
            if [record['sample_id'] for record in records] != [row['sample_id'] for row in rows]:
                raise ValueError('sample IDs differ from the fixed split')
            raw = (record['raw_output'] for record in records)
        else:
            raw = (text for _, text in run_llm.infer_causal(
                model, tokenizer, rows, torch, device, fixed['validation_and_untuned_inference_batch_size'],
            ))
        results[split] = [prediction_parser.parse(text)[0] for text in raw]
    return results


def write_csv(path, fields, rows):
    temporary = None
    try:
        with NamedTemporaryFile('w', dir=path.parent, encoding='utf-8-sig', newline='', delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def export_inference(out_dir, data, predictions, complete, *, unavailable_models=()):
    out_dir.mkdir(parents=True, exist_ok=True)
    if complete:
        from .release_io import export_wide

        ordered_ids = (sample_id for sample_id, _ in prepare.csv_rows(
            prepare.DATA / 'sentiment_labels.csv', ('sample_id', 'final_label'), 'Public labels',
        ))
        by_model = {model: {row['sample_id']: pred for split, rows in data.items()
                           for row, pred in zip(rows, outputs[split], strict=True)}
                    for model, outputs in predictions.items()}
        with TemporaryDirectory(dir=out_dir) as staging:
            wide = Path(staging) / 'sentiment_classification_predictions_wide.csv'
            write_csv(wide, ('sample_id', *by_model),
                      ((sid, *(labels[sid] for labels in by_model.values())) for sid in ordered_ids))
            exported = export_wide(wide, out_dir, unavailable_models=unavailable_models)
            wide.replace(out_dir / wide.name)
        return exported

    sample = out_dir / SAMPLE_FILE
    write_csv(sample, PREDICTION_FIELDS, (
        (model, split, row['sample_id'], row['label'], pred)
        for model, outputs in predictions.items()
        for split, rows in data.items()
        for row, pred in zip(rows, outputs[split], strict=True)
    ))
    return {'sample_predictions': str(sample)}


def runtime_group(task):
    return 'baselines' if task.get('regime') == 'untuned' else 'fitted'


def runtime_override(group):
    return f'IJF_SENTIMENT_{group.upper()}_PYTHON'


def runtime_instructions(group):
    spec = RUNTIMES[group]
    minor = '.'.join(map(str, spec['python']))
    return (f'Use Python {minor} with {spec["requirements"]} in .venv-sentiment-{group}, '
            f'or set {runtime_override(group)} to its Python executable.')


def python_for(group):
    override = runtime_override(group)
    if value := os.environ.get(override):
        path = Path(value).expanduser().absolute()
        if not path.is_file():
            raise InferenceError(f'{override} must point to a Python executable. {runtime_instructions(group)}')
        return str(path)
    executable = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    local = prepare.PACKAGE / f'.venv-sentiment-{group}' / executable
    if local.is_file():
        # Keep the venv path on POSIX, where its Python is often a symlink.
        return str(local)
    if sys.version_info[:2] == RUNTIMES[group]['python']:
        return sys.executable
    raise InferenceError(f'Missing the {group} inference environment. {runtime_instructions(group)}')


def run_model(data, task, fixed, cache_dir, hf_cache_dir, gpu, *, cpu_offload=False):
    from .release_io import model_dir

    group = runtime_group(task)
    spec = RUNTIMES[group]
    if sys.version_info[:2] != spec['python']:
        raise InferenceError(f'Unexpected Python {sys.version.split()[0]} for {group}. {runtime_instructions(group)}')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    try:
        import torch
        import transformers
    except (ImportError, OSError):
        raise InferenceError(f'Could not import PyTorch or Transformers for {group}. {runtime_instructions(group)}') from None
    actual = (torch.__version__, torch.version.cuda, transformers.__version__)
    if actual != (spec['torch'], spec['cuda'], spec['transformers']):
        raise InferenceError(
            f'{group} found PyTorch {actual[0]}, CUDA build {actual[1]}, Transformers {actual[2]}. '
            f'Expected PyTorch {spec["torch"]}, CUDA build {spec["cuda"]}, and Transformers {spec["transformers"]}. '
            f'{runtime_instructions(group)}'
        )
    if not torch.cuda.is_available():
        raise InferenceError(f'CUDA GPU {gpu} is unavailable. Check the GPU index and NVIDIA driver.')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise InferenceError('Table A2 inference requires native BF16 on the selected CUDA GPU.')
    runtime = {'python': sys.version.split()[0],
               'torch': torch.__version__, 'transformers': transformers.__version__,
               'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(device)}
    bert = task['family'] == 'bert'
    lora = task.get('regime') == 'lora'
    phase = 'resolving model assets'
    try:
        base = None if bert else base_snapshot(task, hf_cache_dir, allow_gated_skip=True)
        saved = model_dir(task['id'], cache_dir) if bert or lora else None
        phase = 'loading or running inference'
        if bert:
            output = bert_predictions(task, data, saved, torch, device)
        else:
            output = llama_predictions(task, fixed, data, base, saved, torch, device, cpu_offload=cpu_offload)
    except InferenceError:
        raise
    except Exception as error:
        # Inspect allocation failures without reproducing a loader or tokenizer exception.
        detail = str(error).lower() if isinstance(error, RuntimeError) else ''
        if (isinstance(error, MemoryError) or getattr(error, 'errno', None) == errno.ENOMEM
                or getattr(error, 'winerror', None) == 1455
                or 'defaultcpuallocator' in detail or 'cpu out of memory' in detail):
            raise InferenceError('Host RAM allocation failed while loading or running the model.') from None
        if isinstance(error, torch.cuda.OutOfMemoryError) or 'cuda out of memory' in detail:
            message = 'CUDA ran out of GPU memory while loading or running the model.'
            try:
                free, total = torch.cuda.mem_get_info(device)
                message += f' CUDA reported {free / 2**30:.2f} GiB free of {total / 2**30:.2f} GiB.'
            except (RuntimeError, ValueError):
                pass
            if lora and not cpu_offload:
                message += ' Use --cpu-offload to run this model with a 14 GiB GPU memory budget and host RAM.'
            raise InferenceError(message) from None
        raise InferenceError(f'Failed while {phase} ({type(error).__name__}).') from None
    if any(len(output[split]) != len(data[split]) for split in SPLITS):
        raise InferenceError('The model returned an incomplete prediction series.')
    return output, runtime


def worker_main(argv):
    parser = argparse.ArgumentParser(add_help=False)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--labels', type=Path)
    inputs.add_argument('--labels-stdin', action='store_true')
    parser.add_argument('--task-id', required=True)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--gpu', required=True, type=int)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--hf-cache-dir', type=Path)
    parser.add_argument('--limit-per-split', type=int)
    parser.add_argument('--cpu-offload', action='store_true')
    args = parser.parse_args(argv)
    tasks, fixed = configured_tasks([args.task_id])
    task = tasks[0]
    name = task['display_name']
    status_path = args.output_dir / 'status.json'
    placement = 'cuda+cpu' if task.get('regime') == 'lora' and args.cpu_offload else 'cuda'
    try:
        labels = sys.stdin.buffer.read() if args.labels_stdin else args.labels
        rows = prepare.load_data(labels, prepare.DATA / 'split_ids.json', release=True)
        data = {split: rows[split][:args.limit_per_split] for split in SPLITS}
        predictions, runtime = run_model(data, task, fixed, args.cache_dir, args.hf_cache_dir,
                                         args.gpu, cpu_offload=args.cpu_offload)
        exported = export_inference(args.output_dir, data, {name: predictions}, complete=False)
        sample = Path(exported['sample_predictions'])
        prepare.write(status_path, {'status': 'completed', 'model': name, 'runtime': runtime,
                                    'placement': placement, 'sample_sha256': prepare.sha(sample)})
    except GatedModelUnavailable:
        prepare.write(status_path, {'status': 'unavailable', 'model': name, 'reason': GATED_REASON})
    except InferenceError as error:
        prepare.write(status_path, {'status': 'failed', 'model': name, 'error': str(error)})
        return 1
    except Exception as error:
        message = 'Host RAM allocation failed.' if isinstance(error, MemoryError) else (
            f'Could not prepare the model input or save its output ({type(error).__name__}).'
        )
        prepare.write(status_path, {'status': 'failed', 'model': name, 'error': message})
        return 1
    return 0


def read_worker_predictions(sample, name, data):
    with sample.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != list(PREDICTION_FIELDS):
            raise ValueError('Unexpected worker CSV columns.')
        predictions = {}
        for split, rows in data.items():
            predictions[split] = []
            for row in rows:
                record = next(reader, None)
                identity = [name, split, row['sample_id'], str(row['label'])]
                if (record is None or len(record) != len(PREDICTION_FIELDS)
                        or record[:-1] != identity or record[-1] not in ('-1', '0', '1')):
                    raise ValueError('Worker predictions do not match the requested model and label split.')
                predictions[split].append(int(record[-1]))
        if next(reader, None) is not None:
            raise ValueError('Worker CSV has more predictions than requested.')
    return predictions


def run_isolated(labels, data, tasks, out_dir, cache_dir, hf_cache_dir, gpu, limit, *, cpu_offload=False):
    groups = dict.fromkeys(runtime_group(task) for task in tasks)
    executables = {group: python_for(group) for group in groups}
    logs = out_dir / 'sentiment_inference_runs'
    logs.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix='run-', dir=logs))
    script = prepare.PACKAGE / 'code/train_sentiment_model.py'
    env = os.environ.copy()
    for setting in ('IJF_REVIEW_TOKEN', 'IJF_SENTIMENT_LABELS', 'PYTHONPATH', 'PYTHONHOME'):
        env.pop(setting, None)
    worker_args = ['--gpu', str(gpu)]
    if isinstance(labels, bytes):
        worker_args.append('--labels-stdin')
        worker_input = {'input': labels}
    else:
        worker_args.extend(('--labels', str(labels)))
        worker_input = {'stdin': subprocess.DEVNULL}
    for option, value in (('--cache-dir', cache_dir), ('--hf-cache-dir', hf_cache_dir), ('--limit-per-split', limit)):
        if value is not None:
            worker_args.extend((option, str(value)))
    if cpu_offload:
        worker_args.append('--cpu-offload')

    data = {split: data[split][:limit] for split in SPLITS}
    predictions = {}
    runtimes = {}
    unavailable = {}
    for task in tasks:
        group = runtime_group(task)
        name = task['display_name']
        checkpoint = run_dir / task['id']
        print(f'Running {name} ({group}).', flush=True)
        command = [executables[group], '-B', '-E', '-s', str(script), WORKER_OPTION, *worker_args,
                   '--task-id', task['id'], '--output-dir', str(checkpoint)]
        try:
            child = subprocess.run(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), **worker_input)
        except OSError:
            raise InferenceError(f'{name} could not start its Python worker. {runtime_instructions(group)} '
                                 f'This run is stored at {run_dir}.') from None
        status_path = checkpoint / 'status.json'
        try:
            status = prepare.read(status_path)
        except (OSError, ValueError):
            status = {}
        if not isinstance(status, dict):
            status = {}
        if child.returncode != 0:
            detail = status.get('error') if status.get('model') == name and status.get('status') == 'failed' else None
            if not isinstance(detail, str):
                detail = f'Worker exited with status {child.returncode}.'
            raise InferenceError(f'{name} failed. {detail} This run is stored at {run_dir}.')
        if (is_gated_baseline(task) and status.get('model') == name
                and status.get('status') == 'unavailable' and status.get('reason') == GATED_REASON):
            unavailable[name] = GATED_REASON
            predictions[name] = {split: [None] * len(rows) for split, rows in data.items()}
            print(f'Skipped {name}. Hugging Face denied access to the gated weights.', flush=True)
            continue
        sample = checkpoint / SAMPLE_FILE
        try:
            if (status.get('status') != 'completed' or status.get('model') != name
                    or not isinstance(status.get('runtime'), dict)
                    or status.get('sample_sha256') != prepare.sha(sample)):
                raise ValueError('Invalid worker result identity.')
            predictions[name] = read_worker_predictions(sample, name, data)
            runtimes[group] = status['runtime']
        except (csv.Error, OSError, ValueError, KeyError):
            raise InferenceError(f'{name} returned an incomplete or inconsistent worker result. '
                                 f'This run is stored at {run_dir}.') from None
        print(f'Completed {name}. Saved predictions to {sample}.', flush=True)
    full_output = limit is None and len(tasks) == 12
    runtime = next(iter(runtimes.values())) if len(runtimes) == 1 else runtimes
    return {'complete': full_output and not unavailable, 'models': [name for name in predictions if name not in unavailable],
            'models_unavailable': unavailable, 'runtime': runtime, 'run_directory': str(run_dir),
            'rows_per_model': {split: len(rows) for split, rows in data.items()},
            'output': export_inference(out_dir, data, predictions, full_output, unavailable_models=unavailable)}
