"""
Model adapters.

Everything that differs between model families lives in one adapter class per family:
how to load the model, how to format a prompt, how to run a forward pass, where the
answer token starts, and which modules to hook. The rest of the codebase calls the
family-independent functions in `utils/` and `dataset/`, which dispatch to the adapter.

To support a new model family, subclass `ModelAdapter` (or `ChatTemplateVLMAdapter` for
Hugging Face chat-template models), implement the methods below, and register it in
`models/__init__.py`.
"""
import torch


class ModelAdapter:
    #: unique key of the family, stored in MODEL_CONFIG["family"]
    name = None
    #: lower-case substrings of `--model` / `name_or_path` that select this family
    keywords = ()
    #: True if `prepare_last_token_state` / `last_token_logits` are implemented
    supports_last_token_cache = False

    # ------------------------------------------------------------------ loading
    def load(self, model_name, device='cuda'):
        """
        Returns (model, tokenizer, MODEL_CONFIG, image_processor, processor).

        MODEL_CONFIG must contain "name_or_path", "family" (= self.name) and one entry per
        analysable submodel (e.g. "language_model") with:
          n_heads, n_layers, resid_dim (input size of the attention output projection),
          resid_out_dim (optional, residual stream size if different),
          attn_hook_names (attention output projection module of every layer),
          layer_hook_names (decoder layer module of every layer).
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ prompts
    def construct_question(self, obj_pairs, query_obj, images=None):
        """Build the in-context prompt: `obj_pairs` are (question, answer) demonstrations, `query_obj` the query."""
        raise NotImplementedError

    def get_answer_id(self, query, answer, tokenizer, processor=None):
        """Token ids of `answer` when it follows the prompt `query`."""
        raise NotImplementedError

    def construct_training_labels(self, question, answer, tokenizer, processor):
        """
        Returns (messages_train, labels, colon_index): the prompt with the answer appended, labels
        that are -100 everywhere except the first answer token, and the index of the last prompt token.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ forward
    def forward(self, call_model, tokenizer, images, question, image_processor=None, processor=None,
                labels=None, use_cache=False, device=None):
        """Preprocess `question` / `images` and return `call_model(**model_inputs)`."""
        raise NotImplementedError

    # ------------------------------------------------------------------ attention heads
    def get_out_proj(self, model, model_config, submodel, layer):
        """The attention output projection module of `layer` (index into attn_hook_names)."""
        raise NotImplementedError

    def patched_output(self, proj_module, inputs):
        """Apply the attention output projection to its (patched) per-head input."""
        inputs = inputs.squeeze()
        if inputs.ndim < 2:
            inputs = inputs.unsqueeze(0)
        if proj_module.bias is None:
            return torch.matmul(inputs, proj_module.weight.T)
        return torch.addmm(proj_module.bias, inputs, proj_module.weight.T)

    # ------------------------------------------------------------------ fast last-token inference (optional)
    def prepare_last_token_state(self, model, processor, question):
        """Run the prompt once (all tokens but the last) and cache what is needed to recompute only the last token."""
        raise NotImplementedError(f"{self.name} does not support last-token caching")

    def last_token_logits(self, model, state, layers=[], edit_output=None):
        """Next-token logits (batch, vocab) for a prepared prompt, recomputing only the last token."""
        raise NotImplementedError(f"{self.name} does not support last-token caching")
