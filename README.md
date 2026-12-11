# Knowledge Distillation

End-to-end knowledge distillation demo with a mock teacher (large MLP) and student (small MLP) on a synthetic 2D 3-class dataset.

## Method (Hinton et al., 2015)

`train_knowledge_distillation()` in `train_kd.py` follows Section 2 of *Distilling the Knowledge in a Neural Network*, with the paper's notation (`v`: teacher logits, `z`: student logits):

- Soft loss: `T^2 * KL(p || q)` via `F.kl_div`, with `p = softmax(v / T)`, `q = softmax(z / T)`. This is the paper's soft cross-entropy minus the teacher entropy `H(p)`, which does not depend on the student. Teacher is frozen and both use `T = 3.0`. The `T^2` factor compensates for the `1/T^2` shrinking of soft-target gradients (Eqs. 2–4).
- Hard loss: standard cross-entropy of `z` at `T = 1` against true labels.
- Combined loss: `(1 - alpha) * soft + alpha * hard` with `alpha = 0.1`.

## Reverse KL

The reverse KL run keeps the same loop, temperature, and hard-label term, and replaces the soft objective with reverse KL:

- Soft loss: `T^2 * KL(q || p)`, `q = softmax(z / T)`, `p = softmax(v / T)`.
- This is the *loss* used by on-policy distillation, but not the method. The input `x` is still the dataset point and the classifier takes one step, so the student's output never changes a later input. With no student-generated states, on-policy vs off-policy does not apply. See [On-policy distillation over sequences](#on-policy-distillation-over-sequences) for the sequence version.

## Run

```bash
$ uv sync
$ uv run train_kd.py
```

By default it runs both KD and reverse KL from the same student initialization and writes `kd_training_curve.png` and `reverse_kl_training_curve.png`.

## Data

`make_synthetic_data()` generates 3 Gaussian blobs in 2D, one per class:

- `X`: `(3000, 2)`, `torch.float32` — 2D coordinates, centers at `[-2, 0]`, `[2, 0]`, `[0, 2.5]` with std 1.
- `y`: `(3000,)`, `torch.int64` — class labels 0/1/2, 1000 samples each.

<img src="synthetic_data.png" width="600" alt="Synthetic data distribution">

## Result

<img src="kd_training_curve.png" width="800" alt="KD training curve">

## On-policy distillation over sequences

`train_onpolicy_seq.py` distills an autoregressive student. Each token it samples becomes part of the prefix it conditions on next, so it matters which model generated the training sequences.

- Data: sequences of length 16 over 10 tokens. Each sequence has a hidden mode with step size `delta ∈ {1, 3, 7}`. `y_0` is uniform, then `y_t = (y_{t-1} + delta) mod 10`, replaced by a uniform token with probability 0.05. The first transition is multimodal, and every later token depends on remembering the mode.
- Teacher: GRU LM (hidden 128), pre-trained with cross-entropy and then frozen. Student: GRU LM (hidden 12).
- All four methods start from the same student initialization and do not backpropagate through sampling:

| `--method` | Sequences from | Loss per position t |
|---|---|---|
| `off-policy` | teacher | `KL(p ‖ q)` over the full vocabulary |
| `on-policy` | student | `KL(q ‖ p)` over the full vocabulary (Agarwal et al. 2024, λ = 1) |
| `on-policy-fw` | student | `KL(p ‖ q)` over the full vocabulary (same loss as `off-policy`, only the prefixes change) |
| `on-policy-pg` | student | `-A_t · log q(y_t)`, `A_t = log p(y_t) - log q(y_t)` on the sampled token only (Thinking Machines Lab 2025) |

```bash
$ uv run train_onpolicy_seq.py
```

By default it runs all four methods and compares them.

Final results (seed 42):

| method | reverse KL on student rollouts | forward KL on teacher rollouts | consistency |
|---|---|---|---|
| off-policy | 2.1770 | 0.7587 | 0.7599 |
| on-policy | **0.7845** | 1.4391 | 0.8821 |
| on-policy-fw | 1.1678 | **0.7344** | 0.7955 |
| on-policy-pg | 0.7901 | 1.4582 | **0.8956** |

Consistency is the fraction of sampled transitions that repeat the sequence's first step size. The dashed line in the chart is the teacher's own samples.

<img src="onpolicy_seq_comparison.png" width="800" alt="On-policy vs off-policy sequence distillation">

- Off-policy does well on teacher prefixes, the states it was trained on, but has the worst reverse KL on its own rollouts and the lowest consistency. Once it makes a mistake, it sits in a prefix it never trained on, and errors compound (exposure bias).
- `on-policy-fw` isolates the effect of sampling: it keeps the off-policy loss and only trains on student prefixes. That alone lowers reverse KL and raises consistency, while forward KL on teacher rollouts stays as low as off-policy. Switching the divergence to reverse KL (`on-policy`) closes most of the remaining gap, at the cost of a higher forward KL.
- Reverse KL is mode-seeking. Early in `on-policy` and `on-policy-pg` training, consistency swings up and down and forward KL on teacher rollouts stays high, because the student covers only a subset of the modes. It recovers later, and consistency then climbs steadily toward the teacher.
- The sampled-token policy gradient tracks the full-vocabulary loss closely. It is the variant that scales to LLM vocabularies, where you only score the tokens that were sampled.

## Reference

- Geoffrey Hinton, Oriol Vinyals, Jeff Dean. *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531, 2015. [arXiv](https://arxiv.org/abs/1503.02531)
- Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, Olivier Bachem. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes.* ICLR 2024. [arXiv](https://arxiv.org/abs/2306.13649)
- Thinking Machines Lab. *On-Policy Distillation.* 2025. [blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
