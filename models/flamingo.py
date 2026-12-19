"""OpenFlamingo (https://github.com/mlfoundations/open_flamingo)."""
import torch
from huggingface_hub import hf_hub_download
from .base import ModelAdapter


class FlamingoAdapter(ModelAdapter):
    name = "flamingo"
    keywords = ("flamingo",)

    def load(self, model_name, device='cuda'):
        from open_flamingo import create_model_and_transforms, Flamingo
        if '1b' in model_name:
            print("Loading mpt-1b-redpajama-200b-dolly")
            model, image_processor, tokenizer = create_model_and_transforms(
                clip_vision_encoder_path="ViT-L-14",
                clip_vision_encoder_pretrained="openai",
                lang_encoder_path="anas-awadalla/mpt-1b-redpajama-200b-dolly",
                tokenizer_path="anas-awadalla/mpt-1b-redpajama-200b-dolly",
                cross_attn_every_n_layers=1
            )

            checkpoint_path = hf_hub_download("openflamingo/OpenFlamingo-3B-vitl-mpt1b-langinstruct", "checkpoint.pt")
            model.load_state_dict(torch.load(checkpoint_path), strict=False)

            language_config = {
                    "n_heads": model.lang_encoder.config.n_heads,
                    "n_layers": model.lang_encoder.config.n_layers,
                    "resid_dim": model.lang_dim,
                    "attn_hook_names": [f'lang_encoder.transformer.blocks.{layer}.decoder_layer.attn.out_proj' for layer in
                                        range(model.lang_encoder.config.n_layers)],
                    "layer_hook_names": [f'lang_encoder.transformer.blocks.{layer}' for layer in
                                         range(model.lang_encoder.config.n_layers)],
                    "prepend_bos": False
            }
            cross_attn_config = {
                    "n_heads": model.lang_encoder.transformer.blocks[0].gated_cross_attn_layer.attn.heads,
                    "n_layers": model.lang_encoder.config.n_layers,
                    "resid_dim": model.lang_encoder.transformer.blocks[-1].gated_cross_attn_layer.attn.to_out.in_features,
                    "resid_out_dim": model.lang_encoder.transformer.blocks[-1].gated_cross_attn_layer.attn.to_out.out_features,
                    "attn_hook_names": [f'lang_encoder.transformer.blocks.{layer}.gated_cross_attn_layer.attn.to_out' for layer in
                                        range(model.lang_encoder.config.n_layers)],
                    "layer_hook_names": [f'lang_encoder.transformer.blocks.{layer}.gated_cross_attn_layer.attn' for layer in
                                        range(model.lang_encoder.config.n_layers)],
            }
        else:
            print("Loading RedPajama-INCITE-Instruct-3B-v1")
            model, image_processor, tokenizer = create_model_and_transforms(
                clip_vision_encoder_path="ViT-L-14",
                clip_vision_encoder_pretrained="openai",
                lang_encoder_path="togethercomputer/RedPajama-INCITE-Instruct-3B-v1",
                tokenizer_path="togethercomputer/RedPajama-INCITE-Instruct-3B-v1",
                cross_attn_every_n_layers=2
            )

            checkpoint_path = hf_hub_download("openflamingo/OpenFlamingo-4B-vitl-rpj3b-langinstruct", "checkpoint.pt")
            model.load_state_dict(torch.load(checkpoint_path), strict=False)

            language_config = {
                    "n_heads": model.lang_encoder.gpt_neox.config.num_attention_heads,
                    "n_layers": model.lang_encoder.gpt_neox.config.num_hidden_layers,
                    "resid_dim": model.lang_dim,
                    "attn_hook_names": [f'lang_encoder.gpt_neox.layers.{layer}.decoder_layer.attention.dense' for layer in
                                        range(model.lang_encoder.gpt_neox.config.num_hidden_layers)],
                    "layer_hook_names": [f'lang_encoder.gpt_neox.layers.{layer}' for layer in
                                         range(model.lang_encoder.gpt_neox.config.num_hidden_layers)],
                    "attn_vis_hook_names": [f'lang_encoder.gpt_neox.layers.{layer}.decoder_layer.attention.dense' for layer in
                                        range(model.lang_encoder.gpt_neox.config.num_hidden_layers)],
                    "prepend_bos": False
            }
            cross_attn_config = {
                    "n_heads": model.lang_encoder.gpt_neox.layers[-1].gated_cross_attn_layer.attn.heads,
                    "n_layers": len([layer for layer in range(model.lang_encoder.gpt_neox.config.num_hidden_layers) if model.lang_encoder.gpt_neox.layers[layer].gated_cross_attn_layer is not None]),
                    "resid_dim": model.lang_encoder.gpt_neox.layers[-1].gated_cross_attn_layer.attn.to_out.in_features,
                    "resid_out_dim": model.lang_encoder.gpt_neox.layers[-1].gated_cross_attn_layer.attn.to_out.out_features,
                    "attn_hook_names": [f'lang_encoder.gpt_neox.layers.{layer}.gated_cross_attn_layer.attn.to_out' for layer in
                                        range(model.lang_encoder.gpt_neox.config.num_hidden_layers) if model.lang_encoder.gpt_neox.layers[layer].gated_cross_attn_layer is not None],
                    "layer_hook_names": [f'lang_encoder.gpt_neox.layers.{layer}.gated_cross_attn_layer.attn' for layer in
                                        range(model.lang_encoder.gpt_neox.config.num_hidden_layers) if model.lang_encoder.gpt_neox.layers[layer].gated_cross_attn_layer is not None],
            }

        model = model.to(device)
        model.device = next(model.parameters()).device

        MODEL_CONFIG = {
            "name_or_path": model_name,
            "family": self.name,
            "language_model": language_config,
            "vision_model": {
                "n_heads": model.vision_encoder.transformer.resblocks[0].attn.num_heads,
                "n_layers": model.vision_encoder.transformer.layers,
                "resid_dim": model.vis_dim,
                "attn_hook_names": [f'vision_encoder.transformer.resblocks.{layer}.attn.out_proj' for layer in
                                    range(model.vision_encoder.transformer.layers)],
                "layer_hook_names": [f'vision_encoder.transformer.resblocks.{layer}' for layer in
                                     range(model.vision_encoder.transformer.layers)],
            },
            "perceiver": {
                "n_heads": model.perceiver.layers[0][0].heads,
                "n_layers": len(model.perceiver.layers),
                "resid_dim": model.perceiver.layers[0][0].to_out.in_features,
                "attn_hook_names": [f'perceiver.layers.{layer}.0.to_out' for layer in
                                    range(len(model.perceiver.layers))],
                "layer_hook_names": [f'perceiver.layers.{layer}' for layer in
                                     range(len(model.perceiver.layers))],
            },
            "cross_attn": cross_attn_config,
        }
        processor = None
        return model, tokenizer, MODEL_CONFIG, image_processor, processor

    def construct_question(self, obj_pairs, query_obj, images=None):
        context_image_questions = [
            f"<image>Q:{obj_pair[0]}. A:{obj_pair[1]}.<|endofchunk|>"
            for image_id, obj_pair in enumerate(obj_pairs)
        ]
        context_images_text = '\n'.join(context_image_questions)

        if len(obj_pairs) > 0:
            context_images_text = context_images_text + '\n'
        else:
            context_images_text = ''

        question = (
            f"{context_images_text}<image>Q:{query_obj}. A:"
        )
        return question

    def get_answer_id(self, query, answer, tokenizer, processor=None):
        source = tokenizer(query, truncation=False, padding=False).input_ids
        target = tokenizer(query + answer, truncation=False, padding=False).input_ids
        assert len(source) < len(target) < tokenizer.model_max_length
        answer_ids = target[len(source):]
        return answer_ids

    def construct_training_labels(self, question, answer, tokenizer, processor):
        # question: string
        messages_train = f"{question}{answer}"

        tokenizer.padding_side = "left"

        # Tokenize question alone to get split index
        q_ids = tokenizer([question], return_tensors="pt")["input_ids"]
        colon_index = q_ids.shape[1] - 1  # index of last token in question

        # Tokenize question+answer for actual inputs
        lang_x = tokenizer([messages_train], return_tensors="pt")
        input_ids = lang_x["input_ids"]  # (1, L)

        # Labels: ignore everywhere, keep only first answer token (colon_index + 1)
        labels = torch.full_like(input_ids, -100)
        labels[:, colon_index + 1] = input_ids[:, colon_index + 1]
        return messages_train, labels, colon_index

    def forward(self, call_model, tokenizer, images, question, image_processor=None, processor=None,
                labels=None, use_cache=False, device=None):
        from utils.utils import read_images_flamingo
        tokenizer.padding_side = "left"

        lang_x = tokenizer([question], return_tensors="pt")
        if labels is None:
            labels = lang_x["input_ids"].clone()
        vision_x = read_images_flamingo(images, image_processor)

        return call_model(
            vision_x=vision_x.to(device),
            lang_x=lang_x["input_ids"].to(device),
            attention_mask=lang_x["attention_mask"].to(device),
            labels=labels,
            use_cache=use_cache,
        )

    def get_out_proj(self, model, model_config, submodel, layer):
        if submodel == 'language_model':
            return model.lang_encoder.gpt_neox.layers[layer].decoder_layer.attention.dense
        elif submodel == 'cross_attn':
            from utils.utils import find_layer_id
            layer_id = find_layer_id(model_config[submodel]['attn_hook_names'][layer])[0]
            return model.lang_encoder.gpt_neox.layers[layer_id].gated_cross_attn_layer.attn.to_out
        raise NotImplementedError
