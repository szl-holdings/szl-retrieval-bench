"""Actual Torch forward/load smoke using tiny RANDOM weights, not Clipstral quality.

The normal stdlib CI may skip this module if optional ML dependencies are absent.
Run it explicitly in the pinned CPU environment before attempting a GPU eval.
Only this test replaces the production weight admission function: it admits its
own tiny synthetic checkpoint, never a downloaded model or unreviewed code.
"""

import io
import json
import socket

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("transformers")
pytest.importorskip("cv2")
Image = pytest.importorskip("PIL.Image")
tokenizers = pytest.importorskip("tokenizers")

from szl_retrieval_bench import clipstral as clip
from szl_retrieval_bench._vendor.clipstral.configuration_mistral_contrastive import MistralContrastiveConfig
from szl_retrieval_bench._vendor.clipstral.modeling_mistral_contrastive import MistralContrastiveModel


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("offline model smoke attempted a network connection")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    clip.verify_vendored_source()
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(41)
    config = MistralContrastiveConfig(
        text_vocab_size=32, text_dim=32, text_num_hidden_layers=1,
        text_num_attention_heads=4, text_head_dim=8, text_intermediate_size=64,
        vision_dim=32, vision_num_hidden_layers=1, vision_num_attention_heads=4,
        vision_head_dim=8, vision_intermediate_size=64, projection_dim=1024,
        temporal_num_hidden_layers=0,
    )
    model = MistralContrastiveModel(config).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "<pad>": 3,
             "red": 4, "flower": 5, "blue": 6, "sky": 7}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(["<unk>", "<s>", "</s>", "<pad>"])
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)]
    )
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>",
    }), encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "size": 448, "transform": "keep_ratio", "use_cv2_resize": True,
    }), encoding="utf-8")
    # The production verifier MUST reject these random, small weights.
    with pytest.raises(clip.AdmissionError):
        clip.verify_snapshot(tmp_path)
    monkeypatch.setattr(clip, "verify_snapshot", lambda _: {"state": "SYNTHETIC_TEST_ONLY"})
    yield clip.ClipstralAdapter(tmp_path)
    torch.set_num_threads(old_threads)


def test_real_local_safetensors_load_text_image_and_table(adapter):
    text = adapter.encode_texts(["red flower", "blue sky"])
    assert len(text) == 2 and all(len(row) == 1024 for row in text)
    torch.testing.assert_close(torch.tensor(text).norm(dim=1), torch.ones(2))
    repeated = adapter.encode_texts(["red flower"])
    torch.testing.assert_close(torch.tensor(text[0]), torch.tensor(repeated[0]), atol=1e-6, rtol=1e-5)
    encoded = io.BytesIO()
    Image.new("RGB", (56, 28), (200, 10, 30)).save(encoded, format="PNG")
    image_rows = adapter.encode_images([encoded.getvalue()])
    assert len(image_rows) == 1 and len(image_rows[0]) == 1024
    torch.testing.assert_close(torch.tensor(image_rows).norm(dim=1), torch.ones(1))
    table = adapter.text_table({"q": "red flower"})
    assert table["producer"]["network_fetch"] is False
    assert table["producer"]["trust_remote_code"] is False
    assert table["producer"]["production_authorized"] is False
    image_table = adapter.image_table({"image": encoded.getvalue()})
    assert image_table["producer"]["modality"] == "image"
    assert image_table["authentication"] == "UNSIGNED_HONEST"


@pytest.mark.parametrize("text", ["red " * 511, "red </s> flower"])
def test_real_tokenization_rejects_overlength_or_early_eos_before_forward(adapter, monkeypatch, text):
    adapter._load()
    monkeypatch.setattr(adapter.model, "get_text_features",
                        lambda *args, **kwargs: pytest.fail("invalid tokens reached forward"))
    with pytest.raises(clip.AdmissionError, match="tokens|EOS"):
        adapter.encode_texts([text])
