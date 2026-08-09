# Vietnamese LLM Hallucination Detection

A context-grounded hallucination detection system for Vietnamese Large Language Model (LLM) responses, developed for the **UIT Data Science Challenge 2025**.

The system classifies generated responses into three categories:

- **`no`** — the response is fully supported by the provided context.
- **`intrinsic`** — the response contradicts or distorts information in the context.
- **`extrinsic`** — the response introduces information that cannot be supported by the context.

The final system achieved:

- **Macro-F1: 0.8331**
- **Accuracy: 0.834**
- **Top 16** in the competition

---

## Overview

Instead of treating hallucination detection as a conventional three-class classification problem, this project formulates it as a **context-grounded verification task using instruction-tuned LLMs**.

Given:

```text
Context
+ User Prompt
+ Generated Response
```

the model learns to:

1. Identify claims in the generated response.
2. Retrieve relevant evidence from the provided context.
3. Determine whether each claim is supported, contradicted, or unsupported.
4. Produce a final hallucination label.

During training, the target was augmented with an **explanation/rationale** in addition to the class label. This auxiliary supervision was used to encourage the model to learn the reasoning process behind hallucination detection rather than directly memorizing class mappings.

At inference time, only the predicted class label was retained for the final submission.

---

## Approach

### 1. Structured Hallucination Verification

The instruction prompt guides the model through a structured verification process:

```text
Generated Response
        ↓
Extract claims
        ↓
Retrieve relevant context facts
        ↓
Verify each claim
        ↓
SUPPORTED / CONTRADICTED / NOT FOUND
        ↓
no / intrinsic / extrinsic
```

The model is explicitly instructed to use the provided context as its only knowledge source.

---

### 2. Rationale-Augmented Supervised Fine-Tuning

Training targets follow the general structure:

```json
{
  "label": "intrinsic",
  "explanation": "The generated response contradicts information explicitly stated in the context."
}
```

The explanation acts as an auxiliary reasoning signal during fine-tuning.

For causal language modeling, the input tokens are masked from the training loss so that optimization focuses on generating the target label and rationale.

---

### 3. Parameter-Efficient Fine-Tuning

The main retained training pipeline fine-tunes:

**Qwen3-4B-Instruct**

using **DoRA (Weight-Decomposed Low-Rank Adaptation)** through Hugging Face PEFT.

Example configuration:

```text
DoRA rank:                 16
LoRA alpha:                32
Target modules:
  q_proj, k_proj, v_proj, o_proj
  gate_proj, up_proj, down_proj

Max sequence length:       2048
Effective batch size:      32
Training precision:        FP16
```

Only a small fraction of the original model parameters are updated, significantly reducing the compute and memory requirements compared with full fine-tuning.

Training was performed on rented GPU infrastructure using **Vast.ai**.

The competition pipeline also evaluated checkpoints from multiple Qwen configurations, including **Qwen3-4B and Qwen2.5-7B**, fine-tuned using LoRA/DoRA-based approaches.

---

## Multi-Checkpoint Evaluation

Model checkpoints were saved periodically during fine-tuning.

For example:

```text
checkpoint-450
checkpoint-500
checkpoint-550
checkpoint-600
...
```

Rather than automatically using the final checkpoint, multiple checkpoints were independently evaluated.

This allowed the system to select models that generalized better to unseen data instead of relying only on training or validation loss.

---

## Inference

For each selected checkpoint:

```text
Base Qwen model
       +
LoRA / DoRA adapter
       ↓
Fine-tuned model
       ↓
Test samples
       ↓
Generate label + explanation
       ↓
Parse predicted label
       ↓
no / intrinsic / extrinsic
```

The inference pipeline also includes robust output parsing to handle imperfect LLM-generated JSON.

Only the final predicted label is included in the competition submission.

---

## Ensemble Strategy

Multiple high-performing Qwen checkpoints were retained based on their individual evaluation performance.

The final prediction was obtained using a **performance-weighted voting ensemble**, where stronger checkpoints received higher voting weights.

Conceptually:

```text
Qwen3-4B checkpoint A ──┐
Qwen3-4B checkpoint B ──┤
                        ├── Performance-Weighted Voting
Qwen2.5-7B checkpoint ──┤
                        │
Other strong models ────┘
             ↓
      Final Prediction
```

This reduced model-specific errors and improved the robustness of the final predictions.

---

## Final Pipeline

```text
Official Dataset
      ↓
Data Preparation
      ↓
Rationale / Explanation Augmentation
      ↓
Structured Instruction Formatting
      ↓
Qwen Fine-Tuning
(LoRA / DoRA + PEFT)
      ↓
Multiple Training Checkpoints
      ↓
Checkpoint Inference
      ↓
Select High-Performing Models
      ↓
Performance-Weighted Ensemble
      ↓
Final Submission
```

---

## Repository Structure

```text
Vietnamese-LLM-Hallucination-Detection/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── train_qwen_dora.ipynb
│   └── inference.ipynb
│
├── docs/
│   └── ensemble_method.md
│
└── examples/
    └── sample_input.json
```

### `train_qwen_dora.ipynb`

Main training pipeline:

- Structured instruction construction
- Qwen3-4B loading
- DoRA / PEFT configuration
- Rationale-supervised causal language modeling
- Gradient checkpointing
- Periodic checkpoint saving

### `inference.ipynb`

Inference pipeline:

- Base model + adapter loading
- Adapter merging
- Deterministic generation
- Robust label extraction
- Prediction export

---

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face PEFT
- Qwen
- LoRA / DoRA
- Large Language Models
- Natural Language Processing
- Ensemble Learning
- Pandas
- Vast.ai

---

## Results

| Metric | Result |
|---|---:|
| Macro-F1 | **0.8331** |
| Accuracy | **0.834** |
| Competition Ranking | **Top 16** |

The primary evaluation metric was Macro-F1 across the three hallucination classes.

---

## Notes

The original competition datasets and trained model checkpoints are not included in this repository.

The retained source code focuses on the main Qwen training and inference pipeline used to develop the final solution.
