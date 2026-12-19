"""Shared behaviour of Hugging Face vision-language models that use `processor.apply_chat_template`."""
import torch
from .base import ModelAdapter


class ChatTemplateVLMAdapter(ModelAdapter):
    #: system prompt placed before the in-context examples; None sends no system message
    system_prompt = "Use the following template to answer the question:\nQ:object1. A:object2"
    #: extra keyword arguments for every `processor.apply_chat_template` call (e.g. image resizing options)
    processor_kwargs = {}

    def _template_kwargs(self):
        return {"processor_kwargs": dict(self.processor_kwargs)} if self.processor_kwargs else {}

    def construct_question(self, obj_pairs, query_obj, images=None):
        assert images is not None
        assert len(images) == len(obj_pairs) + 1
        content = []
        for i, obj_pair in enumerate(obj_pairs):
            content.append({
                "type": "image",
                "image": images[i],
            })
            content.append({
                "type": "text",
                "text": f"Q:{obj_pair[0]}. A:{obj_pair[1]}.\n"
            })

        content.append({
            "type": "image",
            "image": images[-1],
        })
        content.append({
            "type": "text",
            "text": f"Q:{query_obj}. A:"
        })
        question = [
            {
                "role": "user",
                "content": content,
            }
        ]
        if self.system_prompt is not None:
            question.insert(0, {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}]
            })
        return question

    def get_answer_id(self, query, answer, tokenizer, processor=None):
        inputs = processor.apply_chat_template(
            query,
            tokenize=True,
            add_generation_prompt=True,  # stops right before assistant's turn
            return_tensors="pt",
            **self._template_kwargs(),
        )
        # Tokenize full sequence with the answer appended
        full_msgs = query + [
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}
        ]
        full = processor.apply_chat_template(
            full_msgs,
            tokenize=True,
            add_generation_prompt=True,  # stops right before assistant's turn
            return_tensors="pt",
            **self._template_kwargs(),
        )
        # Determine where the answer starts
        answer_start = inputs.shape[1]
        answer_ids = full[0, answer_start:]
        return answer_ids

    def construct_training_labels(self, question, answer, tokenizer, processor):
        prompt_inputs = processor.apply_chat_template(
            question,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **self._template_kwargs(),
        )
        prompt_len = prompt_inputs["input_ids"].shape[1]  # first answer token index
        colon_index = prompt_len - 1

        messages_train = question + [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": answer,
                    }
                ],
            }
        ]

        train_inputs = processor.apply_chat_template(
            messages_train,
            tokenize=True,
            add_generation_prompt=False,  # full convo with answer
            return_dict=True,
            return_tensors="pt",
            **self._template_kwargs(),
        )

        input_ids = train_inputs["input_ids"]

        # Labels: loss only on the first answer token
        labels = torch.full_like(input_ids, -100)
        labels[:, prompt_len] = input_ids[:, prompt_len]
        return messages_train, labels, colon_index

    def forward(self, call_model, tokenizer, images, question, image_processor=None, processor=None,
                labels=None, use_cache=False, device=None):
        if labels is None:
            # INFERENCE: question is the usual chat (no assistant answer)
            inputs = processor.apply_chat_template(
                question,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **self._template_kwargs(),
            ).to(device)
            labels = inputs.input_ids.clone()
        else:
            # TRAINING: question is messages_train from construct_training_labels
            inputs = processor.apply_chat_template(
                question,
                tokenize=True,
                add_generation_prompt=False,
                return_dict=True,
                return_tensors="pt",
                **self._template_kwargs(),
            )
            inputs = inputs.to(device)

        return call_model(
            **inputs,
            labels=labels,
            return_dict=True,
            use_cache=use_cache,
        )
