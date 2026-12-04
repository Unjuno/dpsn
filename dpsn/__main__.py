"""Reproducible CPU XOR learning experiment."""
import argparse
import platform
import time

import torch
from torch import nn

from .core import DenseCollector, Recorder


def xor_labels(x):
    return (x[:, 0] * x[:, 1] > 0).long()


def run(args):
    if args.steps < 1 or args.every < 1 or args.batch < 1 or args.lr <= 0 or args.delay < 0:
        raise ValueError("Invalid training settings")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    rng = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(),
                          nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    optimizer = (torch.optim.Adam if args.optimizer == "adam" else torch.optim.SGD)(
        model.parameters(), lr=args.lr
    )
    axis = (torch.arange(16, dtype=torch.float32) + 0.5) / 8 - 1
    probe = torch.cartesian_prod(axis, axis)
    labels = xor_labels(probe)
    collector = DenseCollector(model, probe)
    meta = {"experiment": "xor", "seed": args.seed, "steps": args.steps,
            "batch": args.batch, "sample_every": args.every, "lr": args.lr,
            "optimizer": args.optimizer, "device": "cpu", "dtype": "float32",
            "torch": torch.__version__, "python": platform.python_version(),
            "probe": "fixed 16x16 grid; mean absolute post-update activation",
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "gradient_semantics": "last backward before recorded optimizer step",
            "delta_semantics": "one optimizer step, not interval cumulative"}
    started = time.perf_counter()
    with Recorder(args.out, collector.header(meta), overwrite=args.overwrite) as rec:
        rec.write(collector.frame(0, labels))
        for step in range(1, args.steps + 1):
            x = torch.rand(args.batch, 2, generator=rng) * 2 - 1
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x), xor_labels(x))
            if not torch.isfinite(loss):
                rec.write({"type": "event", "step": step, "name": "nonfinite_loss"})
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in model.parameters()):
                rec.write({"type": "event", "step": step, "name": "nonfinite_gradient"})
                raise FloatingPointError("Nonfinite gradient")
            sample = step % args.every == 0 or step == args.steps
            previous = collector.before_step() if sample else None
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                rec.write({"type": "event", "step": step, "name": "nonfinite_parameter"})
                raise FloatingPointError("Nonfinite parameter")
            if sample:
                frame = collector.frame(step, labels, previous, loss.item(),
                                        time.perf_counter() - started)
                rec.write(frame)
                if args.delay:
                    time.sleep(args.delay)
        print(f"Recorded {args.steps} steps to {args.out}")
        print(f"Final probe accuracy: {frame['metrics']['eval_accuracy']:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/xor.jsonl")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--delay", type=float, default=0,
                        help="Seconds to wait after each recorded frame for live viewing")
    parser.add_argument("--overwrite", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
