"""
Knowledge Distillation

- Mock teacher: larger MLP, pre-trained with plain cross-entropy.
- Mock student: smaller MLP, trained with train_knowledge_distillation below.
- Synthetic 2D, 3-class dataset (torch only, no extra deps).
- Saves a loss/accuracy chart PNG per method after training.

Methods (select with --method, default all = run each and compare):
- kd: Hinton, Vinyals & Dean (2015) forward KL / soft-target cross-entropy.
- reverse-kl: KL(q || p) instead of KL(p || q). This is only the loss of
  on-policy distillation (Agarwal et al. 2024; Thinking Machines Lab 2025),
  not the method itself: a one-step classifier has no student-generated
  states, so on-policy vs off-policy does not apply here. See
  train_onpolicy_seq.py for real on-policy distillation over sequences.
"""

import argparse
import copy

import matplotlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
N_SAMPLES = 3000
NUM_CLASSES = 3
BATCH_SIZE = 64
TEACHER_EPOCHS = 30
DISTILL_EPOCHS = 20
T = 3.0
ALPHA = 0.1
TEACHER_LR = 1e-2
DISTILL_LR = 3e-4
METHODS = ("kd", "reverse-kl")


def train_knowledge_distillation(
    teacher,
    student,
    train_loader,
    optimizer,
    device,
    T=3.0,
    alpha=0.1,
    reverse_kl=False,
):
    teacher.eval()
    student.train()

    sum_total, sum_hard, sum_soft, n_batches = 0.0, 0.0, 0.0, 0

    for data, target in train_loader:
        data, target = (
            data.to(device, non_blocking=True),
            target.to(device, non_blocking=True),
        )
        optimizer.zero_grad()

        with torch.no_grad():
            v = teacher(data)
        z = student(data)

        log_p = F.log_softmax(v / T, dim=-1)
        log_q = F.log_softmax(z / T, dim=-1)
        # kl_div(input, target) = KL(target || input)
        if reverse_kl:
            C = F.kl_div(log_p, log_q, reduction="batchmean", log_target=True)
        else:
            C = F.kl_div(log_q, log_p, reduction="batchmean", log_target=True)
        soft_loss = (T**2) * C

        hard_loss = F.cross_entropy(z, target)
        total_loss = (1.0 - alpha) * soft_loss + alpha * hard_loss

        total_loss.backward()
        optimizer.step()

        sum_total += total_loss.item()
        sum_hard += hard_loss.item()
        sum_soft += soft_loss.item()
        n_batches += 1

    return {
        "total": sum_total / max(n_batches, 1),
        "hard": sum_hard / max(n_batches, 1),
        "soft": sum_soft / max(n_batches, 1),
    }


def make_synthetic_data(n=N_SAMPLES, num_classes=NUM_CLASSES, seed=SEED):
    """3 Gaussian blobs in 2D, one per class."""
    g = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]])
    per_class = n // num_classes
    remainder = n % num_classes
    xs, ys = [], []
    for c in range(num_classes):
        count = per_class + (1 if c < remainder else 0)
        xs.append(centers[c] + torch.randn(count, 2, generator=g))
        ys.append(torch.full((count,), c, dtype=torch.long))
    X = torch.cat(xs).float()
    y = torch.cat(ys)
    perm = torch.randperm(len(X), generator=g)
    return X[perm], y[perm]


class MLP(nn.Module):
    """MLP classifier over 2D inputs: n_layers hidden layers of width hidden."""

    def __init__(self, hidden, n_layers):
        super().__init__()
        layers, d = [], 2
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, NUM_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TeacherNet(MLP):
    def __init__(self):
        super().__init__(hidden=128, n_layers=2)


class StudentNet(MLP):
    def __init__(self):
        super().__init__(hidden=32, n_layers=1)


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for data, target in loader:
        data, target = (
            data.to(device, non_blocking=True),
            target.to(device, non_blocking=True),
        )
        correct += (model(data).argmax(dim=1) == target).sum().item()
        total += target.numel()
    return correct / total


def pretrain_teacher(teacher, loader, device, epochs=TEACHER_EPOCHS, lr=TEACHER_LR):
    teacher.train()
    optimizer = torch.optim.Adam(teacher.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for data, target in loader:
            data, target = (
                data.to(device, non_blocking=True),
                target.to(device, non_blocking=True),
            )
            optimizer.zero_grad()
            criterion(teacher(data), target).backward()
            optimizer.step()


def plot_synthetic_data(X, y):
    """Scatter plot of the 2D synthetic blobs, colored by class label."""
    X_cpu, y_cpu = X.detach().cpu(), y.detach().cpu()
    fig, ax = plt.subplots(figsize=(6, 5))
    for c in range(int(y_cpu.max().item()) + 1):
        pts = X_cpu[y_cpu == c]
        ax.scatter(
            pts[:, 0].numpy(),
            pts[:, 1].numpy(),
            s=12,
            alpha=0.7,
            label=f"class {c} (n={len(pts)})",
        )
    ax.set_xlabel("x0")
    ax.set_ylabel("x1")
    ax.set_title(
        f"Synthetic data: X {tuple(X.shape)} {X.dtype}, y {tuple(y.shape)} {y.dtype}"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig("synthetic_data.png", dpi=150)
    plt.close(fig)


def plot_history(history, method="kd"):
    loss_epochs = list(range(1, len(history["total"]) + 1))
    # student_acc[0] is epoch 0 = before distillation.
    acc_epochs = list(range(len(history["student_acc"])))
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

    if method == "kd":
        soft_label = "soft (KL x T^2)"
        loss_title = "Knowledge distillation losses"
        acc_title = "Accuracy during distillation"
        outfile = "kd_training_curve.png"
    else:
        soft_label = "soft (reverse KL x T^2)"
        loss_title = "Reverse-KL distillation losses"
        acc_title = "Accuracy during reverse-KL distillation"
        outfile = "reverse_kl_training_curve.png"

    ax_loss.plot(loss_epochs, history["total"], label="total (combined)")
    ax_loss.plot(loss_epochs, history["hard"], label="hard (CE)")
    ax_loss.plot(loss_epochs, history["soft"], label=soft_label)
    ax_loss.set_xlabel("distill epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title(loss_title)
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_acc.plot(
        acc_epochs, history["student_acc"], marker="o", markersize=3, label="student"
    )
    ax_acc.axhline(
        history["teacher_acc"], color="gray", linestyle="--", label="teacher (frozen)"
    )
    ax_acc.set_xlabel("epoch (0 = before distillation)")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_title(acc_title)
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(outfile, dpi=150)
    plt.close(fig)
    return outfile


def distill(
    teacher, init_student, method, train_loader, test_loader, device, teacher_acc
):
    torch.manual_seed(SEED)
    student = copy.deepcopy(init_student)
    before_acc = accuracy(student, test_loader, device)
    print(f"[{method:>10}] student test acc (before) : {before_acc:.4f}")
    optimizer = torch.optim.Adam(student.parameters(), lr=DISTILL_LR)

    history = {
        "total": [],
        "hard": [],
        "soft": [],
        "student_acc": [before_acc],
        "teacher_acc": teacher_acc,
    }
    for epoch in range(1, DISTILL_EPOCHS + 1):
        stats = train_knowledge_distillation(
            teacher,
            student,
            train_loader,
            optimizer,
            device,
            T=T,
            alpha=ALPHA,
            reverse_kl=method == "reverse-kl",
        )
        acc = accuracy(student, test_loader, device)
        history["total"].append(stats["total"])
        history["hard"].append(stats["hard"])
        history["soft"].append(stats["soft"])
        history["student_acc"].append(acc)
        print(
            f"[{method:>10}] epoch {epoch:2d} | total {stats['total']:.4f} "
            f"| hard {stats['hard']:.4f} | soft {stats['soft']:.4f} "
            f"| student acc {acc:.4f}"
        )
    return history


def main():
    parser = argparse.ArgumentParser(description="Knowledge distillation demo")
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
    device = torch.device("cuda")
    print(f"device: {device} ({torch.cuda.get_device_name(device)})")

    X, y = make_synthetic_data()
    plot_synthetic_data(X, y)
    print("data chart saved to synthetic_data.png")
    n_train = int(0.8 * len(X))
    train_ds, test_ds = random_split(
        TensorDataset(X, y),
        [n_train, len(X) - n_train],
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True
    )
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, pin_memory=True)

    teacher = TeacherNet().to(device)
    pretrain_teacher(teacher, train_loader, device)
    teacher_acc = accuracy(teacher, test_loader, device)
    print(f"teacher test acc (frozen): {teacher_acc:.4f}")

    init_student = StudentNet().to(device)
    results = {}
    for i, method in enumerate(methods):
        if i:
            print()
        history = distill(
            teacher,
            init_student,
            method,
            train_loader,
            test_loader,
            device,
            teacher_acc,
        )
        outfile = plot_history(history, method=method)
        print(f"[{method:>10}] chart saved to {outfile}")
        results[method] = history

    print(f"\nfinal (student test acc, teacher {teacher_acc:.4f}):")
    for method, h in results.items():
        print(f"{method:>10} | {h['student_acc'][-1]:.4f}")


if __name__ == "__main__":
    main()
