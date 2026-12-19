# Multimodal Function Vectors for Visual Relations

> **ICML 2026** | [Paper](#citation)

Large Multimodal Models (LMMs) exhibit strong in-context learning from few multimodal demonstrations, yet the internal mechanisms behind this ability remain poorly understood. This repository accompanies our paper, which investigates how visual relational knowledge is encoded within LMMs.

We show that a small subset of attention heads is responsible for transmitting visual relation representations. The activations of these heads — termed **multimodal function vectors** — can be extracted, injected at inference time to improve zero-shot accuracy, and fine-tuned on modest training data (with LMM parameters frozen) to significantly outperform in-context learning baselines. We further show that relation-specific function vectors can be **linearly combined** to solve analogy problems involving novel, unseen visual relations.

Experiments are conducted on [OpenFlamingo](https://github.com/mlfoundations/open_flamingo) and [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct). This codebase provides scripts for:

- **Causal mediation analysis** — identifying attention heads that drive relational predictions
- **Function vector extraction and evaluation** — computing and injecting function vectors for zero-shot inference
- **Function vector fine-tuning** — optimizing function vectors on a small labeled dataset
- **Generalization evaluation** — testing linear composition of function vectors on novel visual relations

---

## 1. Installation

We recommend using [Anaconda](https://www.anaconda.com/) (**Python 3.9+**). Each supported model requires its own conda environment, as described below.

### 1.1 Open-Flamingo

```bash
git clone https://github.com/mlfoundations/open_flamingo.git
cd open_flamingo
conda env create -f environment.yml
conda activate openflamingo
pip install tqdm pandas huggingface_hub
pip install git+https://github.com/davidbau/baukit seaborn transformers==4.28.1 numpy==1.26.4
```

### 1.2 Qwen3-VL

Install PyTorch first, then:

```bash
conda create -n qwen
conda activate qwen
pip install tqdm pandas huggingface_hub seaborn matplotlib accelerate "transformers>=4.57.0"
pip install git+https://github.com/davidbau/baukit
pip install --no-build-isolation flash-attn
```

> **Troubleshooting `flash-attn` on Ubuntu 20.04 or older:** Try this [known fix](https://github.com/modular/modular/issues/3684#issuecomment-2480409734). If the issue persists, pin to a specific version:
> ```bash
> pip install --no-build-isolation flash-attn==2.7.4.post1
> ```
> Alternatively, download a prebuilt wheel matching your environment from [flash-attention-prebuild-wheels](https://github.com/mjun0812/flash-attention-prebuild-wheels/releases).

---

## 2. Dataset Preparation

### 2.1 Synthetic Dataset

Run the following command to generate the synthetic dataset. It produces four subsets:

| Subset | Size | Purpose | Output folder |
|--------|------|---------|---------------|
| Eval | 4,000 images | Extracting function vectors | `data/synthetic_spatial_relation_eval` |
| Train | 1,000 images | Fine-tuning function vectors | `data/synthetic_spatial_relation_train` |
| Test | 1,000 images | Evaluation | `data/synthetic_spatial_relation_test` |
| Novel objects | 1,000 images | Object generalization (10 held-out objects) | `data/synthetic_spatial_relation_novel_objects_test` |

```bash
python dataset/generate_synthetic_images.py
```

### 2.2 GQA Dataset

We use a filtered subset of the [GQA dataset](https://cs.stanford.edu/people/dorarad/gqa/) focused on visual relational structure.

We provide two filtered relation sets, each already split into train and test JSON files:

| `--relation_type` | Relations | Images (train / test) | Annotations |
|-------------------|-----------|-----------------------|-------------|
| `spatial` | `above`, `below`, `behind`, `in front of`, `to the left of`, `to the right of`, `next to` | 2,113 / 2,113 | `data/gqa/spatial` |
| `agentic` | `wearing`, `holding`, `sitting on`, `riding`, `standing on`, `standing in`, `carrying` | 826 / 826 | `data/gqa/agentic` |

#### Step 1: Download the GQA images

The annotation files are included in this repository; only the images need to be downloaded. Get `images.zip` from the official GQA release and extract it to `data/gqa/images`. Both relation types share this single image folder:

```
data/
└── gqa/
    ├── images/
    │   ├── <image_id>.jpg
    │   └── ...
    ├── spatial/
    │   ├── gqa_filtered_spatial_train.json
    │   └── gqa_filtered_spatial_test.json
    └── agentic/
        ├── gqa_filtered_agentic_train.json
        └── gqa_filtered_agentic_test.json
```

#### Step 2: Using the dataset in experiments

Pass `--dataset gqa`, point `--data_root` (or `--train_root` / `--test_root`) at `data/gqa`, and choose the relation set with `--relation_type spatial` (default) or `--relation_type agentic`. Each script picks the train or test JSON for that relation type automatically, and images are loaded from `data/gqa/images/`.

```bash
python test_in_context_learning.py \
  -n 4 \
  --model Qwen3-VL-4B-Instruct \
  --dataset gqa \
  --data_root data/gqa \
  --relation_type spatial   # or: agentic
```

The same flags apply to every script in [Section 4](#4-running-the-pipeline); for fine-tuning, set both `--train_root` and `--test_root` to `data/gqa`.

GQA results are stored per relation type, in `results/<MODEL_NAME>/gqa/<relation_type>/`, so spatial and agentic runs do not overwrite each other.

---

## 3. Adding a New Model

Everything that differs between model families lives in one adapter class per family, in `models/`. The scripts and the functions in `utils/` and `dataset/` are family-independent and dispatch to the adapter.

| File | Contents |
|------|----------|
| `models/base.py` | `ModelAdapter`: the interface every family implements |
| `models/chat_vlm.py` | `ChatTemplateVLMAdapter`: shared prompt, answer-token and forward-pass logic for Hugging Face models that use `processor.apply_chat_template` |
| `models/qwen3_vl.py` | Qwen3-VL |
| `models/internvl.py` | InternVL3 / InternVL3.5 (`-HF` checkpoints), e.g. `--model InternVL3_5-8B-HF`. Used without a system prompt and with one 448×448 view per image; `--use_kv_cache` is not implemented for it yet |
| `models/flamingo.py` | OpenFlamingo |
| `models/__init__.py` | `load_model_and_tokenizer` and the registry that maps `--model` to an adapter |

To support a new model family:

1. Create `models/<family>.py` with a subclass of `ChatTemplateVLMAdapter` (for chat-template models) or of `ModelAdapter`.
2. Implement `load`: load the model and processors and return the `MODEL_CONFIG` described in `models/base.py` (number of layers and heads, and the names of each layer's attention output projection and decoder layer modules). Freeze the weights with `model.requires_grad_(False)`.
3. Implement `get_out_proj`: return the attention output projection module of a layer.
4. Override the prompt and forward methods (`construct_question`, `get_answer_id`, `construct_training_labels`, `forward`) only if the family differs from the chat-template defaults.
5. *(Optional)* Implement `prepare_last_token_state` and `last_token_logits` and set `supports_last_token_cache = True` to enable `--use_kv_cache` in `compute_indirect_effect.py`.
6. Register the adapter in `models/__init__.py` with the keywords that select it from `--model`.

Then check that the model can do the task in context with `test_in_context_learning.py` (Section 4.0) before running the pipeline.

---

## 4. Running the Pipeline

### 4.0 (Optional) Test In-Context Learning

Verify that a model supports in-context learning before running the full pipeline:

```bash
python test_in_context_learning.py \
  -n <NUM_CONTEXT_EXAMPLES> \
  --model <MODEL_NAME> \
  --data_root data/synthetic_spatial_relation_test
```

Example: `-n 4 --model Qwen3-VL-4B-Instruct`

---

### 4.1 Compute Indirect Effect

Compute the indirect effect of each attention head at each layer:

```bash
python compute_indirect_effect.py \
  --model flamingo \
  --dataset synthetic \
  --data_root data/synthetic_spatial_relation_eval
```

For Qwen3-VL, add `--use_kv_cache` to run each prompt once and recompute only the last token for every head patch. It computes the same quantity and is about 14x faster on five-image prompts.

*(Optional)* Visualize the results as a heatmap:

```bash
python plot_heatmap.py --model flamingo --dataset synthetic
```

For GQA, add `--relation_type spatial` or `--relation_type agentic` to select which results to plot.

---

### 4.2 Compute and Evaluate Function Vectors

Extract function vectors from the top-AIE heads and evaluate them on zero-shot tasks:

```bash
python eval_function_vector.py \
  --model flamingo \
  --dataset synthetic \
  --data_root data/synthetic_spatial_relation_test
```

Inspect the output to identify the best layer for injecting the function vector; you will need this (`LAYER_ID`) in the next steps.

---

### 4.3 Fine-Tune Function Vectors

Fine-tune the function vector for a given spatial relation on the training split:

```bash
python opt_function_vector.py \
  --model flamingo \
  --relation <RELATION> \
  --edit_layer <LAYER_ID> \
  --dataset synthetic \
  --train_root data/synthetic_spatial_relation_train \
  --test_root data/synthetic_spatial_relation_eval
```

---

### 4.4 Evaluate Fine-Tuned Function Vectors

Compare the baseline and fine-tuned function vectors on the test split:

```bash
python eval_opted_function_vector.py \
  --model flamingo \
  --relation <RELATION> \
  --edit_layer <LAYER_ID> \
  --dataset synthetic \
  --data_root data/synthetic_spatial_relation_test
```

---

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{fu2026multimodal,
  title     = {Multimodal Function Vectors for Visual Relations},
  author    = {Fu, Shuhao and Goldberg, Esther and Wu, Ying Nian and Lu, Hongjing},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  year      = {2026}
}
```