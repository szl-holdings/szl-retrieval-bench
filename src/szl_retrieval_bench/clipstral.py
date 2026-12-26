"""Optional, local-only Clipstral text/image encoder for offline evaluation.

No download function, AutoModel/AutoProcessor, URL loader, or video decoder is
used. The caller supplies an already materialized, private model directory.
Actual inference requires optional dependencies and the pinned 2.48 GB weights.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import stat
import warnings
from collections.abc import Mapping
from pathlib import Path

from .embedding_bench import (
    CLIPSTRAL, MAX_ROWS, _inputs, _read_json, image_reference, make_embedding_table,
)

MAX_BATCH = 8
MAX_TEXT_BYTES = 8192
MAX_TEXT_TOKENS = 512
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16 * 1024 * 1024
MAX_BATCH_PIXELS = 32 * 1024 * 1024
MAX_IMAGE_SIDE = 8192
MANIFEST_SHA256 = "13388d22475c4864ab2d4732aa384df01143335e37c5badb934ed8a0a4b611cd"
_VENDOR = Path(__file__).parent / "_vendor" / "clipstral"


class AdmissionError(ValueError):
    """Unsafe, unsupported, unbounded, or unpinned evaluation input."""


def _check_file(path, expected):
    """Bounded regular-file hashing. Private parent directories remain required."""
    try:
        entry = path.lstat()
        if not stat.S_ISREG(entry.st_mode) or entry.st_size != expected["bytes"]:
            raise AdmissionError(f"unexpected file type or size: {path.name}")
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if (not stat.S_ISREG(before.st_mode) or path.is_symlink()
                    or before.st_size != expected["bytes"]):
                raise AdmissionError(f"unexpected file type or size: {path.name}")
            digest = hashlib.sha256()
            remaining = expected["bytes"]
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise AdmissionError(f"incomplete file: {path.name}")
                digest.update(chunk)
                remaining -= len(chunk)
            after = os.fstat(stream.fileno())
            if (stream.read(1) or before.st_size != after.st_size
                    or before.st_mtime_ns != after.st_mtime_ns
                    or before.st_ctime_ns != after.st_ctime_ns
                    or digest.hexdigest() != expected["sha256"]):
                raise AdmissionError(f"pinned content mismatch: {path.name}")
    except OSError as error:
        raise AdmissionError(f"cannot read pinned regular file: {path.name}") from error


def verify_vendored_source():
    """Check source bytes before any optional third-party module is imported."""
    manifest_path = _VENDOR / "source_manifest.json"
    try:
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise AdmissionError("source manifest must be a regular file")
        with manifest_path.open("rb") as stream:
            raw = stream.read(16385)
    except OSError as error:
        raise AdmissionError("vendored source manifest is unavailable") from error
    if len(raw) > 16384 or hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise AdmissionError("vendored source manifest checksum mismatch")
    manifest = json.loads(raw)
    for name, expected in manifest["vendored_files"].items():
        _check_file(_VENDOR / name, expected)
    return manifest


def _snapshot_path(path):
    if not isinstance(path, (str, Path)) or "://" in str(path) or str(path).startswith("data:"):
        raise AdmissionError("snapshot must be an absolute local directory")
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts:
        raise AdmissionError("snapshot must be an absolute local directory without traversal")
    # Reject linked directories as well as linked files. This is not a sandbox
    # against another process that controls/replaces the private parent tree.
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise AdmissionError("snapshot directory may not contain symbolic links")
    return path


def verify_snapshot(path):
    """Hash all pinned artifacts; never allocate a model or attempt networking."""
    manifest = verify_vendored_source()
    path = _snapshot_path(path)
    if not path.is_dir():
        raise AdmissionError("snapshot directory is absent")
    expected = manifest["snapshot_files"]
    if set(p.name for p in path.iterdir()) != set(expected):
        raise AdmissionError("snapshot must contain exactly the five pinned files in the manifest")
    for name, description in expected.items():
        _check_file(path / name, description)
    return {
        "schema": "szl.clipstral-admission/v1",
        "state": "VERIFIED_LOCAL_BYTES",
        "model": dict(CLIPSTRAL),
        "source_manifest_sha256": MANIFEST_SHA256,
        "files": expected,
        "network_fetch": False,
        "trust_remote_code": False,
        "inference_executed": False,
        "production_authorized": False,
        "authentication": "UNSIGNED_HONEST",
    }


def _batch(values, kind):
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= MAX_BATCH:
        raise AdmissionError(f"{kind} batch must have 1..{MAX_BATCH} items")
    return list(values)


def validate_texts(texts):
    texts = _batch(texts, "text")
    for text in texts:
        if (not isinstance(text, str) or not text.strip() or "\x00" in text
                or len(text.encode("utf-8")) > MAX_TEXT_BYTES):
            raise AdmissionError("text must be nonempty UTF-8 within the 8192-byte cap")
    return texts


def decode_images(images):
    """Accept encoded JPEG/PNG bytes only; check dimensions before decoding."""
    images = _batch(images, "image")
    if any(not isinstance(data, bytes) or not 0 < len(data) <= MAX_IMAGE_BYTES for data in images):
        raise AdmissionError("images must be bounded JPEG/PNG bytes; paths, URLs, and data URIs are rejected")
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as error:
        raise RuntimeError("image evaluation needs the optional Pillow dependency") from error
    decoded, total_pixels = [], 0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            for data in images:
                with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as image:
                    width, height = image.size
                    pixels = width * height
                    total_pixels += pixels
                    if (min(width, height) < 1 or max(width, height) > MAX_IMAGE_SIDE
                            or pixels > MAX_IMAGE_PIXELS or total_pixels > MAX_BATCH_PIXELS):
                        raise AdmissionError("image dimensions/pixels exceed the evaluation budget")
                    if getattr(image, "n_frames", 1) != 1:
                        raise AdmissionError("animated images and videos are not admitted")
                    image.load()
                    decoded.append(image.convert("RGB"))
    except (UnidentifiedImageError, Image.DecompressionBombError,
            Image.DecompressionBombWarning, OSError, SyntaxError) as error:
        raise AdmissionError("invalid or unsafe image encoding") from error
    return decoded


def _embedding_rows(features, count):
    rows = features.detach().float().cpu().tolist()
    if len(rows) != count:
        raise AdmissionError("model returned the wrong batch size")
    for row in rows:
        if len(row) != CLIPSTRAL["dimensions"] or any(not math.isfinite(x) for x in row):
            raise AdmissionError("model returned invalid dimensions/nonfinite values")
        norm = math.sqrt(math.fsum(x * x for x in row))
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-3:
            raise AdmissionError("model returned a non-unit embedding")
    return rows


class ClipstralAdapter:
    """Runnable inference from reviewed local classes and a pinned local snapshot.

    Constructing an adapter is cheap. Loading happens only after input guards
    pass. Callers must own the snapshot and its parent directories and keep the
    files immutable while this instance is alive. There is no automatic fetch.
    """

    def __init__(self, snapshot, *, device="cpu"):
        self.snapshot = _snapshot_path(snapshot)
        if device not in {"cpu", "cuda"}:
            raise AdmissionError("device must be cpu or explicitly selected cuda")
        self.device = device
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        self.admission = verify_snapshot(self.snapshot)
        try:
            import torch
            from transformers import PreTrainedTokenizerFast
            from ._vendor.clipstral.configuration_mistral_contrastive import MistralContrastiveConfig
            from ._vendor.clipstral.modeling_mistral_contrastive import MistralContrastiveModel
            from ._vendor.clipstral.image_processing_mistral_contrastive import MistralContrastiveImageProcessor
        except ImportError as error:
            raise RuntimeError("Clipstral inference needs the optional clipstral dependencies") from error
        if self.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
            raise AdmissionError("explicit CUDA evaluation requires a bf16-capable local device")
        config_data = json.loads((self.snapshot / "config.json").read_text(encoding="utf-8"))
        config_data.pop("auto_map", None)
        config = MistralContrastiveConfig(**config_data)
        token_data = json.loads((self.snapshot / "tokenizer_config.json").read_text(encoding="utf-8"))
        # Explicit tokenizer class plus the pinned tokenizer JSON: no AutoTokenizer
        # or custom code discovered from a model repository/configuration file.
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(self.snapshot / "tokenizer.json"),
            bos_token=token_data["bos_token"], eos_token=token_data["eos_token"],
            pad_token=token_data["pad_token"], unk_token=token_data["unk_token"],
            padding_side="right", model_max_length=MAX_TEXT_TOKENS,
        )
        if tokenizer.eos_token_id != config.eos_token_id or tokenizer.pad_token_id is None:
            raise AdmissionError("tokenizer special-token IDs do not match the reviewed model")
        image_config = json.loads((self.snapshot / "preprocessor_config.json").read_text(encoding="utf-8"))
        image_config.pop("auto_map", None)
        processor = MistralContrastiveImageProcessor(**image_config)
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        model = MistralContrastiveModel.from_pretrained(
            str(self.snapshot), config=config, local_files_only=True,
            trust_remote_code=False, use_safetensors=True, dtype=dtype,
        ).eval().to(self.device)
        self.torch, self.dtype = torch, dtype
        self.model, self.tokenizer, self.processor = model, tokenizer, processor
        self._loaded = True

    def encode_texts(self, texts):
        texts = validate_texts(texts)
        self._load()
        tokens = self.tokenizer(texts, padding=False, truncation=False, return_attention_mask=True)
        # Never silently truncate (which could discard EOS), and never pool an
        # injected earlier EOS token. The pinned tokenizer adds BOS/EOS itself.
        for row in tokens["input_ids"]:
            eos = self.tokenizer.eos_token_id
            if (not 2 <= len(row) <= MAX_TEXT_TOKENS or row[-1] != eos
                    or row.count(eos) != 1):
                raise AdmissionError("text exceeds 512 tokens or has missing/embedded EOS")
        batch = self.tokenizer.pad(tokens, padding=True, return_tensors="pt")
        with self.torch.inference_mode():
            features = self.model.get_text_features(
                batch["input_ids"].to(self.device), batch["attention_mask"].to(self.device)
            )
        return _embedding_rows(features, len(texts))

    def encode_images(self, images):
        decoded = decode_images(images)
        self._load()
        pixels = self.processor.preprocess(decoded)["pixel_values"]
        # The pinned default is keep_ratio, 448 px, OpenCV INTER_AREA, no crop.
        pixels = [p.to(device=self.device, dtype=self.dtype) for p in pixels]
        with self.torch.inference_mode():
            features = self.model.get_image_features(pixels)
        return _embedding_rows(features, len(decoded))

    def _producer(self, modality):
        versions = {name: importlib.metadata.version(name) for name in
                    ("torch", "torchvision", "transformers", "tokenizers", "Pillow", "opencv-python-headless")}
        return {
            "kind": "clipstral_local_adapter", "modality": modality,
            "source_manifest_sha256": MANIFEST_SHA256,
            "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "python": platform.python_version(), "dependencies": versions,
            "device": self.device, "dtype": str(self.dtype),
            "text_max_tokens": MAX_TEXT_TOKENS,
            "image_transform": {"transform": "keep_ratio", "size": 448, "use_cv2_resize": True},
            "network_fetch": False, "trust_remote_code": False,
            "production_authorized": False,
        }

    def text_table(self, inputs):
        """Embed up to 1024 texts, in bounded batches, for embedding_bench."""
        inputs = _inputs(inputs)
        items = list(inputs.items())
        for offset in range(0, len(items), MAX_BATCH):
            validate_texts([value for _, value in items[offset:offset + MAX_BATCH]])
        vectors = {}
        for offset in range(0, len(items), MAX_BATCH):
            batch = items[offset:offset + MAX_BATCH]
            rows = self.encode_texts([value for _, value in batch])
            vectors.update(zip((key for key, _ in batch), rows))
        return make_embedding_table(inputs, vectors, model=CLIPSTRAL, producer=self._producer("text"))

    def image_table(self, inputs):
        """Embed one bounded image batch and bind exact encoded image bytes."""
        if (not isinstance(inputs, Mapping) or not 1 <= len(inputs) <= MAX_BATCH
                or any(not isinstance(key, str) or not key or len(key) > 256 for key in inputs)):
            raise AdmissionError("images must map bounded IDs to one bounded batch of encoded bytes")
        inputs = dict(inputs)
        rows = self.encode_images(list(inputs.values()))
        references = {key: image_reference(value) for key, value in inputs.items()}
        return make_embedding_table(references, dict(zip(inputs, rows)),
                                    model=CLIPSTRAL, producer=self._producer("image"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    admission = sub.add_parser("verify", help="verify local pinned bytes without inference")
    admission.add_argument("--snapshot", required=True)
    encode = sub.add_parser("embed-text", help="perform local text inference; emit embedding table JSON")
    encode.add_argument("--snapshot", required=True)
    encode.add_argument("--inputs", required=True, help=f"JSON map of at most {MAX_ROWS} IDs to text")
    encode.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            result = verify_snapshot(args.snapshot)
        else:
            result = ClipstralAdapter(args.snapshot, device=args.device).text_table(_read_json(args.inputs))
    except (OSError, ValueError, RuntimeError, ImportError, RecursionError) as error:
        print(json.dumps({"state": "BLOCKED", "reason": str(error), "metrics": None,
                          "production_authorized": False}, ensure_ascii=False))
        return 2
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
