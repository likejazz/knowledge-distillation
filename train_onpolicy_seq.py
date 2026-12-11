"""
On-policy distillation over sequences

train_kd.py distills a one-step classifier, where the student's output never
changes the next input, so "on-policy" collapses into "reverse KL". Here the
student is an autoregressive model: each token it samples becomes part of the
prefix it conditions on next. That is where on-policy vs off-policy matters.

- Synthetic language: sequences over V tokens. Each sequence has a hidden
  "mode" m that fixes a step size delta[m]. y_0 is uniform, then
  y_t = (y_{t-1} + delta[m]) mod V, replaced by a uniform token with prob EPS.
  The first transition is multimodal (which mode?), and every later token
  depends on remembering the mode, so one bad token can derail the rest.
- Mock teacher: large GRU language model, pre-trained with plain CE on
  sequences from that process.
- Mock student: small GRU language model, distilled from the frozen teacher.

Methods (select with --method, default all = run each and compare):
- off-policy: sample y ~ teacher, minimize per-token forward KL(p || q) on
  teacher prefixes (word-level KD on teacher-generated sequences).
- on-policy: sample y ~ student, minimize per-token reverse KL(q || p) on the
  student's own prefixes, summed over the full vocabulary
  (Agarwal et al. 2024, GKD with lambda = 1 and reverse KL).
- on-policy-fw: sample y ~ student, minimize per-token forward KL(p || q) on
  the student's own prefixes (GKD with lambda = 1 and forward KL). Same loss
  as off-policy, only the prefixes change, so it isolates the effect of
  on-policy sampling from the choice of divergence.
- on-policy-pg: sample y ~ student, score only the sampled tokens. Per-token
  advantage A_t = log p(y_t | y_<t) - log q(y_t | y_<t), policy-gradient loss
  -A_t * log q(y_t | y_<t) (Thinking Machines Lab 2025). No credit from future
  tokens: each token is rewarded only for its own reverse KL.

In every method the sampled sequence is treated as fixed data: no gradient
flows through the sampling.

Saves a comparison chart PNG after training.
"""

import argparse
import copy

import matplotlib
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
V = 10  # vocabulary size
SEQ_LEN = 16
DELTAS = (1, 3, 7)  # step size per hidden mode
EPS = 0.05  # per-token noise in the data process

N_TEACHER_DATA = 50_000
TEACHER_EPOCHS = 10
TEACHER_LR = 3e-3
BATCH_SIZE = 256

DISTILL_STEPS = 3000
DISTILL_LR = 3e-3
EVAL_EVERY = 50
N_EVAL = 4096

BOS = V  # extra input-only token that starts every sequence

METHODS = ("off-policy", "on-policy", "on-policy-fw", "on-policy-pg")


def make_synthetic_data(n, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    deltas = torch.tensor(DELTAS)
    mode = torch.randint(len(DELTAS), (n,), generator=g)
    step = deltas[mode]
    y = torch.empty(n, SEQ_LEN, dtype=torch.long)
    y[:, 0] = torch.randint(V, (n,), generator=g)
    for t in range(1, SEQ_LEN):
        clean = (y[:, t - 1] + step) % V
        noise = torch.randint(V, (n,), generator=g)
        flip = torch.rand(n, generator=g) < EPS
        y[:, t] = torch.where(flip, noise, clean)
    return y


class GRULM(nn.Module):
    """Autoregressive GRU language model over V tokens (+ BOS input)."""

    def __init__(self, hidden, embed):
        super().__init__()
        self.embed = nn.Embedding(V + 1, embed)
        self.gru = nn.GRU(embed, hidden, batch_first=True)
        self.head = nn.Linear(hidden, V)

    def forward(self, y):
        """Logits for every position of y (B, L) -> (B, L, V), teacher-forced."""
        bos = torch.full_like(y[:, :1], BOS)
        inp = torch.cat([bos, y[:, :-1]], dim=1)
        out, _ = self.gru(self.embed(inp))
        return self.head(out)

    @torch.no_grad()
    def sample(self, n, device):
        tok = torch.full((n, 1), BOS, dtype=torch.long, device=device)
        h = None
        ys = []
        for _ in range(SEQ_LEN):
            out, h = self.gru(self.embed(tok), h)
            logits = self.head(out[:, -1])
            tok = torch.multinomial(F.softmax(logits, dim=-1), 1)
            ys.append(tok)
        return torch.cat(ys, dim=1)


class TeacherLM(GRULM):
    def __init__(self):
        super().__init__(hidden=128, embed=32)


class StudentLM(GRULM):
    def __init__(self):
        super().__init__(hidden=12, embed=8)


def pretrain_teacher(teacher, data, device):
    teacher.train()
    optimizer = torch.optim.Adam(teacher.parameters(), lr=TEACHER_LR)
    for _ in range(TEACHER_EPOCHS):
        perm = torch.randperm(len(data))
        for i in range(0, len(data), BATCH_SIZE):
            y = data[perm[i : i + BATCH_SIZE]].to(device)
            optimizer.zero_grad()
            F.cross_entropy(teacher(y).reshape(-1, V), y.reshape(-1)).backward()
            optimizer.step()
    teacher.eval()


def per_token_kl(log_a, log_b):
    """KL(a || b) at every position: (B, L, V) log-probs -> (B, L)."""
    return F.kl_div(log_b, log_a, reduction="none", log_target=True).sum(-1)


def distill_step(teacher, student, optimizer, method, device):
    student.train()
    sampler = teacher if method == "off-policy" else student
    y = sampler.sample(BATCH_SIZE, device)

    with torch.no_grad():
        log_p = F.log_softmax(teacher(y), dim=-1)
    log_q = F.log_softmax(student(y), dim=-1)

    if method in ("off-policy", "on-policy-fw"):
        loss = per_token_kl(log_p, log_q).sum(1).mean()
    elif method == "on-policy":
        loss = per_token_kl(log_q, log_p).sum(1).mean()
    else:  # on-policy-pg
        idx = y.unsqueeze(-1)
        log_q_tok = log_q.gather(-1, idx).squeeze(-1)
        log_p_tok = log_p.gather(-1, idx).squeeze(-1)
        advantage = (log_p_tok - log_q_tok).detach()
        loss = -(advantage * log_q_tok).sum(1).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def consistency(y):
    """Fraction of transitions t >= 2 that repeat the first step size."""
    d = (y[:, 1:] - y[:, :-1]) % V
    return (d[:, 1:] == d[:, :1]).float().mean().item()


@torch.no_grad()
def evaluate(teacher, student, device):
    student.eval()
    # Reverse KL on the student's own rollouts: the states it visits at test time.
    y_q = student.sample(N_EVAL, device)
    log_p = F.log_softmax(teacher(y_q), dim=-1)
    log_q = F.log_softmax(student(y_q), dim=-1)
    rkl_pos = per_token_kl(log_q, log_p).mean(0)
    # Forward KL on teacher rollouts: the states seen by off-policy training.
    y_p = teacher.sample(N_EVAL, device)
    fkl = per_token_kl(
        F.log_softmax(teacher(y_p), dim=-1), F.log_softmax(student(y_p), dim=-1)
    )
    return {
        "reverse_kl": rkl_pos.sum().item(),
        "reverse_kl_pos": rkl_pos.cpu(),
        "forward_kl": fkl.sum(1).mean().item(),
        "consistency": consistency(y_q),
    }


def distill(teacher, init_student, method, device):
    torch.manual_seed(SEED)
    student = copy.deepcopy(init_student)
    student.gru.flatten_parameters()
    optimizer = torch.optim.Adam(student.parameters(), lr=DISTILL_LR)
    history = {"step": [], "reverse_kl": [], "forward_kl": [], "consistency": []}

    def log(step):
        ev = evaluate(teacher, student, device)
        history["step"].append(step)
        for k in ("reverse_kl", "forward_kl", "consistency"):
            history[k].append(ev[k])
        if step % (EVAL_EVERY * 5) == 0:
            print(
                f"[{method:>12}] step {step:4d} "
                f"| rev KL (student rollouts) {ev['reverse_kl']:.4f} "
                f"| fwd KL (teacher rollouts) {ev['forward_kl']:.4f} "
                f"| consistency {ev['consistency']:.4f}"
            )
        return ev

    log(0)
    for step in range(1, DISTILL_STEPS + 1):
        distill_step(teacher, student, optimizer, method, device)
        if step % EVAL_EVERY == 0:
            log(step)
    history["final"] = evaluate(teacher, student, device)
    return history


def plot_results(results, teacher_cons):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax_rkl, ax_fkl, ax_pos, ax_cons = axes.flat
    positions = list(range(SEQ_LEN))

    for method, h in results.items():
        ax_rkl.plot(h["step"], h["reverse_kl"], label=method)
        ax_fkl.plot(h["step"], h["forward_kl"], label=method)
        ax_cons.plot(h["step"], h["consistency"], label=method)
        ax_pos.plot(positions, h["final"]["reverse_kl_pos"], marker="o", ms=3, label=method)

    ax_rkl.set_title("Sequence reverse KL(q || p) on student rollouts")
    ax_fkl.set_title("Sequence forward KL(p || q) on teacher rollouts")
    ax_pos.set_title("Per-position reverse KL on student rollouts (final)")
    ax_cons.set_title("Student sample consistency (same step size)")
    ax_cons.axhline(teacher_cons, color="gray", linestyle="--", label="teacher")

    for ax in (ax_rkl, ax_fkl, ax_cons):
        ax.set_xlabel("distill step")
    ax_rkl.set_ylabel("nats / sequence")
    ax_fkl.set_ylabel("nats / sequence")
    ax_pos.set_xlabel("token position t")
    ax_pos.set_ylabel("nats / token")
    ax_cons.set_ylabel("fraction of transitions")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    outfile = "onpolicy_seq_comparison.png"
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def main():
    parser = argparse.ArgumentParser(description="On-policy sequence distillation demo")
    parser.add_argument(
        "--method",
        choices=METHODS + ("all",),
        default="all",
        help="Distillation method; 'all' runs each one from the same student init.",
    )
    args = parser.parse_args()
    methods = METHODS if args.method == "all" else (args.method,)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    # CUDA GRU backward is reproducible only when deterministic kernels are required.
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    data = make_synthetic_data(N_TEACHER_DATA)
    print(f"data: {tuple(data.shape)}, data consistency {consistency(data):.4f}")

    print("pretraining teacher...")
    teacher = TeacherLM().to(device)
    pretrain_teacher(teacher, data, device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher_cons = consistency(teacher.sample(N_EVAL, device))
    print(f"teacher sample consistency (frozen): {teacher_cons:.4f}")

    init_student = StudentLM().to(device)
    results = {}
    for i, method in enumerate(methods):
        if i:
            print()
        results[method] = distill(teacher, init_student, method, device)

    print("\nfinal (student vs frozen teacher):")
    print(f"{'method':>12} | rev KL | fwd KL | consistency")
    for method, h in results.items():
        f = h["final"]
        print(
            f"{method:>12} | {f['reverse_kl']:.4f} | {f['forward_kl']:.4f} "
            f"| {f['consistency']:.4f}"
        )

    outfile = plot_results(results, teacher_cons)
    print(f"chart saved to {outfile}")


if __name__ == "__main__":
    main()
