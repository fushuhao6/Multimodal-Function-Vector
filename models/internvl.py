"""InternVL3 / InternVL3.5, Hugging Face-native checkpoints (https://huggingface.co/OpenGVLab)."""
import os
import torch
from .chat_vlm import ChatTemplateVLMAdapter


class InternVLAdapter(ChatTemplateVLMAdapter):
    name = "internvl"
    keywords = ("internvl",)

    # No system prompt: with the default one ("Use the following template ...") InternVL writes out the
    # whole template ("Q:<query>. A:<answer>.") instead of answering with the object.
    system_prompt = None

    # One 448x448 view per image (256 visual tokens). The processor default tiles every image
    # into up to 12 crops plus a thumbnail, which makes five-image prompts ~17k tokens long.
    processor_kwargs = {"crop_to_patches": False}

    @staticmethod
    def resolve_checkpoint(model_name):
        """Map `--model` to a native checkpoint id, e.g. 'InternVL3_5-8B' -> 'OpenGVLab/InternVL3_5-8B-HF'."""
        base = os.path.basename(model_name.rstrip('/'))
        if not base.lower().endswith('-hf'):
            base = f"{base}-HF"   # only the "-HF" checkpoints load with the native transformers class
        org = os.path.dirname(model_name.rstrip('/')) or "OpenGVLab"
        return f"{org}/{base}"

    def load(self, model_name, device='cuda'):
        from transformers import InternVLForConditionalGeneration, AutoProcessor, AutoTokenizer
        from utils.utils import pick_attention_and_dtype

        _, dtype = pick_attention_and_dtype()
        print(f"Using dtype={dtype}, cuda={torch.cuda.is_available()}")

        model_name = self.resolve_checkpoint(model_name)
        model = InternVLForConditionalGeneration.from_pretrained(
            model_name,
            dtype=dtype,
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        model.eval()
        # Only the function vector is ever trained; freezing avoids building autograd graphs at inference.
        model.requires_grad_(False)

        text_config = model.config.text_config
        n_layers = text_config.num_hidden_layers
        head_dim = getattr(text_config, "head_dim", None) or text_config.hidden_size // text_config.num_attention_heads
        model_config = {
            "name_or_path": model_name,
            "family": self.name,
            "language_model": {
                "n_heads": text_config.num_attention_heads,
                "n_layers": n_layers,
                "resid_dim": text_config.num_attention_heads * head_dim,
                "resid_out_dim": text_config.hidden_size,
                "attn_hook_names": [f'model.language_model.layers.{layer}.self_attn.o_proj' for layer in range(n_layers)],
                "layer_hook_names": [f'model.language_model.layers.{layer}' for layer in range(n_layers)],
                "attn_vis_hook_names": [f'model.language_model.layers.{layer}.self_attn.o_proj' for layer in range(n_layers)],
                "prepend_bos": False
            },
        }
        image_processor = None
        return model, tokenizer, model_config, image_processor, processor

    def get_out_proj(self, model, model_config, submodel, layer):
        if submodel == 'language_model':
            return model.model.language_model.layers[layer].self_attn.o_proj
        raise NotImplementedError
