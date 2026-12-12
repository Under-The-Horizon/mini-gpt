
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from mini_gpt.data import load_data, sample_batch
from mini_gpt.model import BigramLanguageModel


# Hyperparameters
batch_size = 32
block_size = 8
max_steps = 5000
eval_interval = 500
learning_rate = 1e-2
eval_iters = 200

device = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def estimate_loss(model, splits):
    out = {}
    was_training = model.training
    model.eval()

    for split in ("train", "val"):
        losses = []

        for _ in range(eval_iters):
            x, y = sample_batch(
                splits[split], batch_size, block_size, device
            )

            _, loss = model(x, y)
            losses.append(loss)

        out[split] = torch.stack(losses).mean().item()

    model.train(was_training)
    return out


def train():
    torch.manual_seed(1337)

    train_data, val_data, tok = load_data()

    splits = {
        "train": train_data,
        "val": val_data
    }

    model = BigramLanguageModel(tok.vocab_size).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    steps = []
    train_losses = []
    val_losses = []

    model.train()

    for step in range(max_steps + 1):

        if step % eval_interval == 0:
            losses = estimate_loss(model, splits)

            steps.append(step)
            train_losses.append(losses["train"])
            val_losses.append(losses["val"])

            print(
                f"Step {step} | "
                f"Train: {losses['train']:.4f} | "
                f"Val: {losses['val']:.4f}"
            )

        if step == max_steps:
            break

        x, y = sample_batch(
            train_data, batch_size, block_size, device
        )

        optimizer.zero_grad(set_to_none=True)

        logits, loss = model(x, y)

        loss.backward()
        optimizer.step()

    # Create results directory
    Path("results").mkdir(exist_ok=True)

    # Save loss graph
    plt.figure(figsize=(10, 5))
    plt.plot(steps, train_losses, marker="o", label="Train")
    plt.plot(steps, val_losses, marker="s", label="Validation")

    plt.xlabel("Training Steps")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Bigram Language Model")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/day2_loss.png", dpi=300)
    plt.close()

    # Generate text
    model.eval()

    start = torch.zeros(
        (1, 1),
        dtype=torch.long,
        device=device
    )

    generated = model.generate(start, 500)
    sample = tok.decode(generated[0, 1:].tolist())

    print("\nGenerated text:\n")
    print(sample)

    # Save report
    report = (
        "# Day 2 — Bigram Language Model\n\n"
        f"- Training loss: {losses['train']:.4f}\n"
        f"- Validation loss: {losses['val']:.4f}\n"
        f"- Training steps: {max_steps}\n"
        f"- Learning rate: {learning_rate}\n\n"
        "## Generated Text\n\n"
        f"```text\n{sample}\n```\n"
    )

    Path("results/day2.md").write_text(
        report, encoding="utf-8"
    )

    return model, losses


if __name__ == "__main__":
    train()
