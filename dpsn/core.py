"""CPU-friendly dense-network collector and append-only recording format."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn

SCHEMA = "dpsn/1"
# Fixed absolute scales, not per-frame normalization.
DEFAULT_SCALES = {"weight": 1.0, "gradient": 0.1, "delta": 0.01, "activation": 1.0}


class DenseCollector:
    """Observe a chain of Linear blocks with optional pointwise activations.

    Each weight and bias is an edge. Coordinates and edge ordering never change.
    Activations are mean absolute values on a fixed probe, after the optimizer step.
    Gradients refer to the immediately preceding backward pass.
    The caller owns the optimizer and its step.
    """

    def __init__(self, model: nn.Sequential, probe: torch.Tensor):
        self.model = model
        self.probe = probe.detach().clone()
        modules = list(model.children())
        if not modules or not isinstance(modules[0], nn.Linear):
            raise ValueError("Expected a Sequential starting with Linear")
        self.blocks = []
        for i, module in enumerate(modules):
            if isinstance(module, nn.Linear):
                self.blocks.append([i, module, module])
            elif isinstance(module, (nn.ReLU, nn.Tanh, nn.Sigmoid, nn.Identity)):
                self.blocks[-1][2] = module
            else:
                raise ValueError(f"Unsupported module: {type(module).__name__}")
        widths = [self.blocks[0][1].in_features] + [
            block[1].out_features for block in self.blocks
        ]
        if self.probe.ndim != 2 or self.probe.shape[1] != widths[0]:
            raise ValueError("Probe must be [examples, input features]")
        self.nodes = []
        self.edges = []
        self.params = []
        self.slices = []
        for layer, width in enumerate(widths):
            for i in range(width):
                angle = 2 * math.pi * i / max(width, 1)
                y = 0.0 if width == 1 else 0.9 * math.cos(angle)
                z = 0.0 if width == 1 else 0.9 * math.sin(angle)
                self.nodes.append({
                    "id": f"L{layer}:{i}", "label": f"L{layer}:{i}",
                    "layer": layer, "kind": "unit",
                    "xyz": [2.0 * layer, y, z],
                })
        for layer, (module_index, linear, _) in enumerate(self.blocks):
            if linear.in_features != widths[layer]:
                raise ValueError("Incompatible dense layers")
            name = str(module_index)
            self.params.append(linear.weight)
            self.slices.append((name + ".weight", linear.weight.numel()))
            for j in range(linear.out_features):
                for i in range(linear.in_features):
                    self.edges.append({
                        "id": f"{name}.weight[{j},{i}]",
                        "source": f"L{layer}:{i}", "target": f"L{layer+1}:{j}",
                        "parameter": name + ".weight", "index": [j, i],
                    })
            if linear.bias is not None:
                bias_id = f"B{layer}"
                self.nodes.append({
                    "id": bias_id, "label": bias_id, "layer": layer,
                    "kind": "bias", "xyz": [2.0 * layer, -1.4, 0.0],
                })
                self.params.append(linear.bias)
                self.slices.append((name + ".bias", linear.bias.numel()))
                for j in range(linear.out_features):
                    self.edges.append({
                        "id": f"{name}.bias[{j}]", "source": bias_id,
                        "target": f"L{layer+1}:{j}", "parameter": name + ".bias",
                        "index": [j],
                    })
        if sum(p.numel() for p in self.params) != sum(p.numel() for p in model.parameters()):
            raise ValueError("Unsupported or shared model parameters")
        self.widths = widths

    def header(self, metadata: dict) -> dict:
        return {
            "type": "header", "schema": SCHEMA, "metadata": metadata,
            "graph": {"nodes": self.nodes, "edges": self.edges, "widths": self.widths},
            "scales": dict(DEFAULT_SCALES),
        }

    @torch.no_grad()
    def weights(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1).cpu() for p in self.params]).clone()

    @torch.no_grad()
    def before_step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Call after backward and before optimizer.step()."""
        if any(p.grad is None for p in self.params):
            raise RuntimeError("Missing gradient; call after backward()")
        return self.weights(), torch.cat([
            p.grad.detach().reshape(-1).cpu() for p in self.params
        ]).clone()

    @torch.no_grad()
    def probe_forward(self) -> tuple[torch.Tensor, list[float]]:
        observed = []
        handles = [
            end.register_forward_hook(
                lambda _m, _i, output: observed.append(output.detach().abs().mean(0).cpu())
            )
            for _, _, end in self.blocks
        ]
        states = [(m, m.training) for m in self.model.modules()]
        try:
            self.model.eval()
            output = self.model(self.probe)
        finally:
            for handle in handles:
                handle.remove()
            for module, training in states:
                module.training = training
        values = [self.probe.abs().mean(0).cpu(), *observed]
        if len(values) != len(self.widths):
            raise RuntimeError("Unexpected number of observed blocks")
        activations = torch.cat(values).tolist()
        activations += [1.0] * sum(n["kind"] == "bias" for n in self.nodes)
        return output, activations

    def frame(self, step: int, labels: torch.Tensor, previous=None,
              train_loss=None, elapsed_s=0.0) -> dict:
        weights = self.weights()
        output, activations = self.probe_forward()
        eval_loss = nn.functional.cross_entropy(output, labels).item()
        accuracy = (output.argmax(-1) == labels).float().mean().item()
        gradient = None if previous is None else previous[1].tolist()
        delta = None if previous is None else (weights - previous[0]).tolist()
        frame = {
            "type": "frame", "step": step, "elapsed_s": elapsed_s,
            "weight": weights.tolist(), "gradient": gradient, "delta": delta,
            "activation": activations,
            "metrics": {"train_loss_pre": train_loss, "eval_loss": eval_loss,
                        "eval_accuracy": accuracy},
        }
        # Do not silently serialize NaN/Inf as if they were valid observations.
        json.dumps(frame, allow_nan=False)
        return frame


class Recorder:
    """Flush one complete JSON line per record, for live reads and offline replay."""

    def __init__(self, path: str | Path, header: dict, overwrite=False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w" if overwrite else "x", encoding="utf-8")
        try:
            self.write(header)
        except Exception:
            self.file.close()
            raise

    def write(self, item: dict):
        self.file.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
        self.file.flush()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()


def read_run(path: str | Path):
    """Ignore an incomplete final line of a live recording, never other errors."""
    data = Path(path).read_text(encoding="utf-8")
    lines = data.split("\n")[:-1]
    records = [json.loads(line) for line in lines if line.strip()]
    if not records or records[0].get("schema") != SCHEMA:
        raise ValueError("Missing or incompatible DPSN header")
    return records[0], [r for r in records[1:] if r["type"] == "frame"]
