"""Model loading and the registry of model adapters. See `models/base.py` for the adapter interface."""
from .base import ModelAdapter
from .chat_vlm import ChatTemplateVLMAdapter
from .flamingo import FlamingoAdapter
from .internvl import InternVLAdapter
from .qwen3_vl import Qwen3VLAdapter

# Checked in order: the first adapter with a keyword contained in the model name is used.
ADAPTERS = [
    FlamingoAdapter(),
    Qwen3VLAdapter(),
    InternVLAdapter(),
]
_BY_NAME = {adapter.name: adapter for adapter in ADAPTERS}


def get_adapter(model_name: str) -> ModelAdapter:
    """Adapter for a `--model` argument or a `name_or_path`."""
    lowered = model_name.lower()
    for adapter in ADAPTERS:
        if any(keyword in lowered for keyword in adapter.keywords):
            return adapter
    raise NotImplementedError(
        f"No adapter for model '{model_name}'. Available families: {sorted(_BY_NAME)}. "
        f"Add one in models/ (see models/base.py)."
    )


def adapter_for(model_config: dict) -> ModelAdapter:
    """Adapter for a MODEL_CONFIG returned by `load_model_and_tokenizer`."""
    family = model_config.get("family")
    if family is not None:
        return _BY_NAME[family]
    return get_adapter(model_config["name_or_path"])


def load_model_and_tokenizer(model_name: str, device='cuda'):
    """
    Loads a model with its tokenizer / processors.

    Parameters:
    model_name: `--model` argument, e.g. "flamingo" or "Qwen3-VL-4B-Instruct". The model family is picked
                from the name (see `ADAPTERS` above).
    device: 'cuda' or 'cpu'

    Returns:
    model: the model
    tokenizer: its tokenizer
    MODEL_CONFIG: config variables w/ standardized names (see `models/base.py`)
    image_processor, processor: image / multimodal processors (None when the family does not use them)
    """
    assert model_name is not None
    print("Loading: ", model_name)
    return get_adapter(model_name).load(model_name, device=device)
