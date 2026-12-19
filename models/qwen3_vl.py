"""Qwen3-VL (https://huggingface.co/Qwen)."""
import os
import re
import torch
from baukit import TraceDict
from .chat_vlm import ChatTemplateVLMAdapter

DEFAULT_CHECKPOINT = "Qwen/Qwen3-VL-4B-Instruct"


class Qwen3VLAdapter(ChatTemplateVLMAdapter):
    name = "qwen3_vl"
    keywords = ("qwen",)
    supports_last_token_cache = True

    #: every image is resized to about this many pixels (256 visual tokens)
    min_pixels = 256 * 28 * 28
    max_pixels = 256 * 28 * 28

    @staticmethod
    def resolve_checkpoint(model_name):
        """Map `--model` to a Hugging Face checkpoint id, e.g. 'Qwen3-VL-4B-Instruct' -> 'Qwen/Qwen3-VL-4B-Instruct'."""
        base = os.path.basename(model_name.rstrip('/'))
        if re.fullmatch(r'qwen3-vl-[\w.\-]+', base, flags=re.IGNORECASE):
            return model_name if '/' in model_name else f"Qwen/{base}"
        print(f"'{model_name}' is not a Qwen3-VL checkpoint name; using {DEFAULT_CHECKPOINT}")
        return DEFAULT_CHECKPOINT

    def load(self, model_name, device='cuda'):
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, AutoTokenizer
        from utils.utils import pick_attention_and_dtype

        attn_impl, dtype = pick_attention_and_dtype()
        print(f"Using attn_implementation={attn_impl}, dtype={dtype}, cuda={torch.cuda.is_available()}")

        model_name = self.resolve_checkpoint(model_name)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            dtype=dtype,
            attn_implementation=attn_impl,
            device_map="auto",
        )
        text_config = model.config.text_config
        resid_dim = text_config.num_attention_heads * text_config.head_dim

        processor = AutoProcessor.from_pretrained(model_name, min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        model.eval()
        # The model weights are never trained (only the function vector is), so freeze them.
        # Otherwise every inference pass builds an autograd graph and uses ~2x the GPU memory.
        model.requires_grad_(False)

        n_layers = text_config.num_hidden_layers
        model_config = {
            "name_or_path": model_name,
            "family": self.name,
            "language_model": {
                "n_heads": text_config.num_attention_heads,
                "n_layers": n_layers,
                "resid_dim": resid_dim,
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

    # ------------------------------------------------------------------ fast last-token inference
    # Interventions on the language model only touch the last token. Everything before the
    # last token is therefore identical across interventions on the same prompt, so the prompt
    # is run once with its attention keys/values cached, and each intervention only recomputes
    # the last token.

    @torch.no_grad()
    def prepare_last_token_state(self, model, processor, question):
        inputs = processor.apply_chat_template(
            question,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **self._template_kwargs(),
        ).to(model.device)
        core = model.model

        # Multimodal rotary position ids for the full prompt, shape (3, batch, n_tokens)
        position_ids, _ = core.get_rope_index(
            inputs["input_ids"],
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
        )

        prefix = dict(
            input_ids=inputs["input_ids"][:, :-1],
            attention_mask=inputs["attention_mask"][:, :-1],
            position_ids=position_ids[:, :, :-1],
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            use_cache=True,
        )
        if inputs.get("mm_token_type_ids") is not None:
            prefix["mm_token_type_ids"] = inputs["mm_token_type_ids"][:, :-1]
        outputs = core(**prefix)
        cache = outputs.cache
        assert cache is not None and cache.get_seq_length() == inputs["input_ids"].shape[1] - 1

        return {
            "cache": cache,
            "last_id": inputs["input_ids"][:, -1:],
            "last_position_ids": position_ids[:, :, -1:],
            "attention_mask": inputs["attention_mask"],
        }

    @torch.no_grad()
    def last_token_logits(self, model, state, layers=[], edit_output=None):
        cache = state["cache"]
        prefix_len = cache.get_seq_length()
        try:
            with TraceDict(model, layers=layers, edit_output=edit_output):
                outputs = model.model(
                    input_ids=state["last_id"],
                    position_ids=state["last_position_ids"],
                    attention_mask=state["attention_mask"],
                    cache=cache,
                    use_cache=True,
                )
            logits = model.lm_head(outputs.last_hidden_state[:, -1, :])
        finally:
            # the forward pass appended the last token to the cache; remove it again
            extra = cache.get_seq_length() - prefix_len
            if extra > 0:
                cache.crop(-extra)
        return logits
