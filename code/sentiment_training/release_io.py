"""Fetch the released sentiment artifacts and reconstruct the inputs to Tables A2 and A2-2."""
import csv
from contextlib import contextmanager
from getpass import getpass
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CODE))
from Table_A2_1_Class_Distribution import read_labels, read_splits
from Table_A2_Sentiment_Classification import GATED_MODELS, INPUT_COLUMNS, INPUT_NAME, MODELS
from train_informer import _download

DATA = ROOT / "data-raw" / "sentiment_classification"
RELEASE = Path(__file__).with_name("release.json")


def _cache(cache_dir):
    return Path(cache_dir or os.environ.get("IJF_SENTIMENT_CACHE") or
                Path.home() / ".cache" / "ijf" / "sentiment").expanduser()


def _matches(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest() == digest


def _reuse_model_file(partial, expected, sibling_dirs):
    for directory in sibling_dirs:
        source = directory / partial.name
        try:
            if source.is_symlink() or not source.is_file() or source.stat().st_size != expected[0]:
                continue
            try:
                partial.hardlink_to(source)
            except OSError:
                copyfile(source, partial)
            if _matches(partial, *expected):
                return True
        except OSError:
            pass
        partial.unlink(missing_ok=True)
    return False


def _fetch(relative, entry, cache_dir, *, sibling_dirs=()):
    target = _cache(cache_dir) / relative
    expected = (entry["bytes"], entry["sha256"])
    if _matches(target, *expected):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        partial = Path(staging) / target.name
        if not _reuse_model_file(partial, expected, sibling_dirs):
            _download(entry, partial, expected)
        partial.replace(target)
    return target


def model_dir(task_id, cache_dir=None):
    models = json.loads(RELEASE.read_text(encoding="utf-8"))["models"]
    cache_models = _cache(cache_dir) / "models"
    target = cache_models / task_id
    siblings = tuple(path for path in sorted(cache_models.iterdir())
                     if path != target and path.is_dir() and not path.is_symlink()) if cache_models.is_dir() else ()
    for name, entry in models[task_id].items():
        _fetch(Path("models") / task_id / name, entry, cache_dir, sibling_dirs=siblings)
    return target


def export_wide(wide_csv, out_dir, *, unavailable_models=()):
    """Join anonymous predictions to the public reference labels and exact split order."""
    unavailable_models = set(unavailable_models)
    if unavailable_models.difference(GATED_MODELS):
        raise ValueError('Only gated Meta baselines may have unavailable predictions')
    available_count = len(MODELS) - len(unavailable_models)
    allowed = [{''} if model in unavailable_models else {'-1', '0', '1'} for model in MODELS]
    labels = read_labels(DATA / "sentiment_labels.csv")
    splits = read_splits(DATA / "split_ids.json", labels)
    predictions = {}
    with Path(wide_csv).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["sample_id", *MODELS]:
            raise ValueError("Unexpected prediction columns or model order")
        for line, row in enumerate(reader, 2):
            if (len(row) != len(MODELS) + 1 or row[0] in predictions or row[0] not in labels
                    or any(value not in allowed_values for value, allowed_values in zip(row[1:], allowed))):
                raise ValueError(f"Invalid prediction or sample identity on line {line}")
            predictions[row[0]] = row[1:]
    if predictions.keys() != labels.keys():
        raise ValueError("Prediction IDs do not cover the full labeled sample")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {INPUT_NAME: ("train", "test"), "predictions_validation.csv": ("validation",)}
    with TemporaryDirectory(dir=out_dir) as staging:
        for filename, selected_splits in outputs.items():
            with (Path(staging) / filename).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(INPUT_COLUMNS)
                for col, model in enumerate(MODELS):
                    for split in selected_splits:
                        writer.writerows((model, split, sid, labels[sid], predictions[sid][col])
                                         for sid in splits[split])
        for filename in outputs:
            (Path(staging) / filename).replace(out_dir / filename)
    return {"output": str(out_dir / INPUT_NAME), "validation": str(out_dir / "predictions_validation.csv"),
            "models": available_count,
            "train_test_predictions": (len(splits['train']) + len(splits['test'])) * available_count,
            "validation_predictions": len(splits['validation']) * available_count}


def archive(out_dir, cache_dir=None):
    release = json.loads(RELEASE.read_text(encoding="utf-8"))
    path = _fetch("predictions/sentiment_classification_predictions_full.csv",
                  release["predictions"], cache_dir)
    return export_wide(path, out_dir)


class _PrivateRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("The private review endpoint must serve the CSV directly")


class _GoogleContentRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Apps Script serves ContentService output through a one-time Google URL.
        target = urlsplit(newurl)
        if (req.get_method() != "POST" or code not in (302, 303) or target.scheme != "https"
                or target.netloc != "script.googleusercontent.com" or target.fragment):
            raise ValueError("Unexpected redirect from the Google review service.")
        return Request(newurl, method="GET", headers={"Accept": "text/csv, application/json"})


class ReviewTokenError(PermissionError):
    """The reviewer skipped the token or the review service rejected it."""


def _can_prompt():
    if sys.stdin is None or not sys.stdin.isatty():
        return False
    if os.name == "nt":
        # Windows reports NUL as a tty too; getpass needs a real console input handle.
        import ctypes
        import msvcrt

        handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
        mode = ctypes.c_ulong()
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
    return True


@contextmanager
def private_labels():
    """Download the authorized review input for this run only."""
    entry = json.loads(RELEASE.read_text(encoding="utf-8"))["review_input"]
    endpoint = urlsplit(entry["url"])
    if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username
            or endpoint.password or endpoint.query or endpoint.fragment):
        raise ValueError("Invalid review service endpoint")
    token = os.environ.get("IJF_REVIEW_TOKEN")
    if token is None and _can_prompt():
        try:
            token = getpass("Review access token (hidden; press Enter for archived predictions): ")
        except EOFError:
            token = None
    token = (token or "").strip()
    if not token:
        raise ReviewTokenError("No review token supplied.")
    if not token.isascii() or not token.isprintable() or any(ch.isspace() for ch in token):
        raise ReviewTokenError("Invalid review token.")
    google = token.startswith("G1.")
    if google:
        url = entry.get("google_url", "")
        if not re.fullmatch(r"https://script\.google\.com/macros/s/[A-Za-z0-9_-]+/exec", url):
            raise ValueError("This release has no configured Google review endpoint.")
        request = Request(url, data=json.dumps({"token": token}).encode("utf-8"),
                          headers={"Content-Type": "application/json", "Accept": "text/csv, application/json"})
        redirect = _GoogleContentRedirect()
    else:
        request = Request(entry["url"], headers={"User-Agent": "IJF-Replication/1.0",
                                                 "Accept": "text/csv, application/octet-stream"})
        request.add_unredirected_header("Authorization", "Bearer " + token)
        redirect = _PrivateRedirect()
    try:
        with build_opener(redirect).open(request, timeout=90) as response:
            payload = response.read(entry["bytes"] + 1)
    except HTTPError as error:
        if error.code in (401, 404, 410):
            raise ReviewTokenError("The review service rejected the token or it has expired.") from None
        raise OSError(f"Review download failed (HTTP {error.code})") from None
    if google and len(payload) < 256:
        try:
            denied = json.loads(payload) == {"error": "access_denied"}
        except (ValueError, UnicodeError):
            denied = False
        if denied:
            raise ReviewTokenError("The Google review service rejected the token or it has expired.")
    if len(payload) != entry["bytes"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError("The review input did not match the release size and SHA-256.")
    yield payload
