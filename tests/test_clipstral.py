"""Admission/bounds tests do not require weights, Torch, or network access."""

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import zlib

import pytest

from szl_retrieval_bench import clipstral as clip


def test_vendored_sources_are_exact_reviewed_bytes():
    manifest = clip.verify_vendored_source()
    assert manifest["revision"] == clip.CLIPSTRAL["revision"]
    assert manifest["license"] == "Apache-2.0"
    assert manifest["snapshot_files"]["model.safetensors"]["bytes"] == 2483290508
    assert "processing_mistral_contrastive.py" not in manifest["vendored_files"]


@pytest.mark.parametrize("filename", ["source_manifest.json", "modeling_mistral_contrastive.py"])
def test_modified_manifest_or_source_cannot_be_loaded(tmp_path, monkeypatch, filename):
    target = tmp_path / "vendor"
    shutil.copytree(clip._VENDOR, target)
    (target / filename).write_text("tampered", encoding="utf-8")
    monkeypatch.setattr(clip, "_VENDOR", target)
    with pytest.raises(clip.AdmissionError):
        clip.verify_vendored_source()


def test_pinned_regular_file_rejects_size_hash_links_and_fifo(tmp_path):
    path = tmp_path / "content"
    path.write_bytes(b"data")
    expected = {"bytes": 4, "sha256": hashlib.sha256(b"data").hexdigest()}
    clip._check_file(path, expected)
    path.write_bytes(b"evil")
    with pytest.raises(clip.AdmissionError):
        clip._check_file(path, expected)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(clip.AdmissionError):
        clip._check_file(link, expected)
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "fifo"
        os.mkfifo(fifo)
        with pytest.raises(clip.AdmissionError):
            clip._check_file(fifo, expected)


@pytest.mark.parametrize("snapshot", ["https://host/model", "file:///tmp/model", "data:abc",
                                      "relative/path", "/tmp/../model"])
def test_snapshot_rejects_remote_relative_and_traversal_paths(snapshot):
    with pytest.raises(clip.AdmissionError):
        clip.ClipstralAdapter(snapshot)


def test_symlink_parent_is_not_an_admitted_snapshot(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)
    with pytest.raises(clip.AdmissionError):
        clip.ClipstralAdapter(tmp_path / "alias" / "snapshot")


def test_missing_incomplete_and_extra_snapshot_files_fail_closed(tmp_path):
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "preprocessor_config.json"):
        (tmp_path / name).write_bytes(b"not the pinned artifact")
    with pytest.raises(clip.AdmissionError):
        clip.verify_snapshot(tmp_path)
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(clip.AdmissionError, match="exactly the five"):
        clip.verify_snapshot(tmp_path)


@pytest.mark.parametrize("texts", [[], ["a"] * 9, "text", [""], ["  "], [None],
                                   ["a\x00b"], ["a" * 8193], ["\u00e9" * 4097]])
def test_invalid_text_never_triggers_loading(tmp_path, monkeypatch, texts):
    adapter = clip.ClipstralAdapter(tmp_path)
    monkeypatch.setattr(adapter, "_load", lambda: pytest.fail("invalid input reached model loading"))
    with pytest.raises(clip.AdmissionError):
        adapter.encode_texts(texts)


def test_text_table_global_row_cap_is_checked_before_inference(tmp_path, monkeypatch):
    adapter = clip.ClipstralAdapter(tmp_path)
    monkeypatch.setattr(adapter, "encode_texts", lambda _: pytest.fail("row cap bypassed"))
    with pytest.raises(ValueError, match="rows"):
        adapter.text_table({str(i): "text" for i in range(clip.MAX_ROWS + 1)})


@pytest.mark.parametrize("images", [["https://host/image.png"], ["file:///tmp/x"],
                                    ["data:image/png;base64,AAAA"], [Path("/tmp/a")],
                                    [io.BytesIO(b"png")], [b""], [b"a"] * 9])
def test_media_url_path_stream_and_unbounded_inputs_rejected_before_loading(tmp_path, monkeypatch, images):
    adapter = clip.ClipstralAdapter(tmp_path)
    monkeypatch.setattr(adapter, "_load", lambda: pytest.fail("invalid media reached model loading"))
    with pytest.raises(clip.AdmissionError):
        adapter.encode_images(images)


def png(size=(3, 2)):
    Image = pytest.importorskip("PIL.Image")
    stream = io.BytesIO()
    Image.new("RGB", size, (30, 80, 120)).save(stream, format="PNG")
    return stream.getvalue()


def test_actual_encoded_image_decoding_and_caps(monkeypatch):
    payload = png()
    assert clip.decode_images([payload])[0].size == (3, 2)
    monkeypatch.setattr(clip, "MAX_IMAGE_BYTES", len(payload) - 1)
    with pytest.raises(clip.AdmissionError):
        clip.decode_images([payload])


def test_oversized_png_header_is_rejected_before_pixel_decode():
    payload = bytearray(png())
    payload[16:20] = struct.pack(">I", clip.MAX_IMAGE_SIDE + 1)
    payload[29:33] = struct.pack(">I", zlib.crc32(payload[12:29]))
    with pytest.raises(clip.AdmissionError, match="dimensions/pixels"):
        clip.decode_images([bytes(payload)])


def test_batch_pixel_budget_and_animation_rejected(monkeypatch):
    payload = png()
    monkeypatch.setattr(clip, "MAX_BATCH_PIXELS", 10)
    with pytest.raises(clip.AdmissionError, match="budget"):
        clip.decode_images([payload, payload])
    Image = pytest.importorskip("PIL.Image")
    stream = io.BytesIO()
    frames = [Image.new("RGB", (1, 1), color) for color in ("red", "blue")]
    frames[0].save(stream, format="PNG", save_all=True, append_images=frames[1:], duration=20)
    with pytest.raises(clip.AdmissionError, match="animated"):
        clip.decode_images([stream.getvalue()])


def test_malformed_bytes_do_not_reach_model(tmp_path, monkeypatch):
    pytest.importorskip("PIL.Image")
    adapter = clip.ClipstralAdapter(tmp_path)
    monkeypatch.setattr(adapter, "_load", lambda: pytest.fail("bad image reached model"))
    with pytest.raises(clip.AdmissionError):
        adapter.encode_images([b"not a PNG/JPEG"])


def test_verify_cli_is_not_a_fake_successful_model_run(tmp_path, capsys):
    assert clip.main(["verify", "--snapshot", str(tmp_path)]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "BLOCKED"
    assert result["metrics"] is None
    assert result["production_authorized"] is False
