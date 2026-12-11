"""transformers 4.57.6 -> 5.x: the 4.x-named checkpoint still loads strictly, and the processor stays on PIL.

5.x renamed the BEiT modules, so a plain ``load_state_dict`` of the checkpoint fails, and its auto loader
returns the torchvision image processor. No network and no real weights: a tiny random BEiT is written with
the checkpoint's 4.x tensor names. CI installs no transformers, so these tests skip there.
"""

import json
import re

import numpy as np
import pytest
from PIL import Image

import dit_document_classification_pipeline.pipeline as pipeline_module
import document_classification_workshop as stages
from dit_document_classification_pipeline import CLASS_NAMES, DiTDocumentClassificationPipeline

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
TRANSFORMERS_5 = int(transformers.__version__.split(".", 1)[0]) >= 5
needs_5 = pytest.mark.skipif(not TRANSFORMERS_5, reason="the workshop stages run the 5.20.2 lock only")

# The checkpoint's own preprocessor_config.json (revision 23f8b03).
PREPROCESSOR = {
    "crop_size": 224, "do_center_crop": False, "do_normalize": True, "do_resize": True,
    "feature_extractor_type": "BeitFeatureExtractor", "image_mean": [0.5] * 3, "image_std": [0.5] * 3,
    "reduce_labels": False, "resample": 2, "size": 224,
}  # fmt: skip
NAMES_5_TO_4 = (
    (r"^beit\.layers\.", "beit.encoder.layer."),
    (r"\.attention\.q_proj\.", ".attention.attention.query."),
    (r"\.attention\.k_proj\.", ".attention.attention.key."),
    (r"\.attention\.v_proj\.", ".attention.attention.value."),
    (r"\.attention\.o_proj\.", ".attention.output.dense."),
    (r"\.mlp\.fc1\.", ".intermediate.dense."),
    (r"\.mlp\.fc2\.", ".output.dense."),
)


def _name_4(name):
    for pattern, old in NAMES_5_TO_4:
        name = re.sub(pattern, old, name)
    return name


@pytest.fixture
def snapshot(tmp_path):
    """config.json, preprocessor_config.json and model.safetensors, the tensors under their 4.x names."""
    from safetensors.torch import save_file

    torch.manual_seed(0)
    config = transformers.BeitConfig(
        hidden_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        image_size=224,
        patch_size=56,
        use_absolute_position_embeddings=True,
        use_mean_pooling=True,
        id2label=dict(enumerate(CLASS_NAMES)),
        label2id={name: i for i, name in enumerate(CLASS_NAMES)},
    )
    model = transformers.BeitForImageClassification(config).eval()
    state = {_name_4(k): v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    assert not [k for k in state if re.search(r"_proj\.|\.fc\d\.|^beit\.layers", k)]
    config.save_pretrained(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR), encoding="utf-8")
    save_file(state, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    return tmp_path, model, state


def _page(width, height, seed=0):
    grey = np.random.default_rng(seed).integers(0, 255, (height // 8, width // 8), dtype=np.uint8)
    return Image.fromarray(grey).resize((width, height), Image.BICUBIC).convert("RGB")


def test_a_snapshot_with_4x_tensor_names_loads_every_tensor(snapshot, monkeypatch):
    root, reference, _ = snapshot
    monkeypatch.setattr(pipeline_module, "verify_snapshot", lambda path: {})
    pipe = DiTDocumentClassificationPipeline.from_pretrained(weights_dir=root, device="cpu")
    loaded, expected = pipe.model.state_dict(), reference.state_dict()
    assert loaded.keys() == expected.keys()
    assert all(torch.equal(loaded[key], expected[key]) for key in expected)


def test_a_missing_tensor_is_still_refused(snapshot, monkeypatch):
    from safetensors.torch import save_file

    root, _, state = snapshot
    dropped = {k: v for k, v in state.items() if k != "beit.encoder.layer.1.output.dense.weight"}
    save_file(dropped, str(root / "model.safetensors"), metadata={"format": "pt"})
    monkeypatch.setattr(pipeline_module, "verify_snapshot", lambda path: {})
    with pytest.raises(ValueError, match="state-dict mismatch.*missing_keys"):
        DiTDocumentClassificationPipeline.from_pretrained(weights_dir=root, device="cpu")


def test_the_processor_is_the_pil_backend_and_gives_pil_pixels(snapshot):
    root, _, _ = snapshot
    processor = pipeline_module.load_image_processor(root)
    assert type(processor).__name__ == ("BeitImageProcessorPil" if TRANSFORMERS_5 else "BeitImageProcessor")
    page = _page(600, 848)
    pixels = processor(images=page, return_tensors="pt")["pixel_values"][0].numpy()
    resized = np.asarray(page.resize((224, 224), Image.BILINEAR), dtype=np.float64)
    assert np.abs(pixels - ((resized / 255 - 0.5) / 0.5).transpose(2, 0, 1)).max() < 1e-6


@needs_5
def test_a_torchvision_processor_is_refused(snapshot, monkeypatch):
    root, _, _ = snapshot
    stock = transformers.AutoImageProcessor.from_pretrained(root, local_files_only=True)
    assert type(stock).__name__ == "BeitImageProcessor"
    monkeypatch.setattr(
        transformers.AutoImageProcessor, "from_pretrained", classmethod(lambda cls, *a, **k: stock)
    )
    with pytest.raises(RuntimeError, match="BeitImageProcessorPil"):
        pipeline_module.load_image_processor(root)
    with pytest.raises(RuntimeError, match="PIL image processor"):
        stages.load_image_processor(root)


@needs_5
def test_the_workshop_conversion_keeps_names_and_parity(snapshot, tmp_path, monkeypatch):
    from safetensors import safe_open

    root, _, state = snapshot
    converted = tmp_path / "converted"
    converted.mkdir()
    torch.save(state, root / "pytorch_model.bin")
    monkeypatch.setattr(stages, "SOURCE_DIR", root)
    monkeypatch.setattr(stages, "CONVERTED_DIR", converted)
    monkeypatch.setattr(stages, "SOURCE_BIN_SHA256", stages.sha256_file(root / "pytorch_model.bin"))
    monkeypatch.setattr(stages, "read_state", lambda name: {"config_sha256": "c", "processor_sha256": "p"})
    record = stages.convert_and_verify()
    assert record["parity_max_abs_logit_diff"] == 0.0
    with safe_open(str(converted / "model.safetensors"), framework="pt") as handle:
        assert set(handle.keys()) == set(state)
    _, model, _ = stages.load_converted_model()
    assert type(model).__name__ == "BeitForImageClassification"

    torch.save({k: v for k, v in state.items() if k != "classifier.bias"}, root / "pytorch_model.bin")
    monkeypatch.setattr(stages, "SOURCE_BIN_SHA256", stages.sha256_file(root / "pytorch_model.bin"))
    with pytest.raises(RuntimeError, match="source checkpoint.*classifier.bias"):
        stages.convert_and_verify()


@needs_5
@pytest.mark.parametrize("damage", ["missing", "unexpected"])
def test_the_workshop_load_refuses_a_damaged_converted_snapshot(snapshot, monkeypatch, damage):
    # from_pretrained only logs these; a missing tensor would be scored with random values.
    from safetensors.torch import save_file

    root, _, state = snapshot
    monkeypatch.setattr(stages, "CONVERTED_DIR", root)
    monkeypatch.setattr(stages, "device", lambda: "cpu")
    stages.load_converted_model()
    damaged = {k: v for k, v in state.items() if damage == "unexpected" or k != "classifier.bias"}
    if damage == "unexpected":
        damaged["extra.weight"] = torch.zeros(2)
    save_file(damaged, str(root / "model.safetensors"), metadata={"format": "pt"})
    name = "classifier.bias" if damage == "missing" else "extra.weight"
    with pytest.raises(RuntimeError, match=f"converted snapshot.*{damage}_keys.*{name}"):
        stages.load_converted_model()
