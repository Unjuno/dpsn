# Research roadmap

## P0 — dense models (v0.1)
- Full weight/bias graph with stable tensor indices.
- Record gradient, one-step optimizer delta and fixed-probe activations.
- Live polling and offline replay; fixed display scales; video export.
- Verify indexing, activation semantics, update identity and reproducibility.
- Follow-up: matched-seed normal learning, underfitting, excessive learning rate, XOR task reversal; synchronized multi-run comparison and event annotations.

## P1 — Transformer (next)
- One-layer modular-addition Transformer, 4 heads; architecture and training configuration to be validated against published grokking experiments.
- Hierarchical graph: embedding, residual stream, heads, MLP blocks, unembedding.
- Add fixed-probe Fourier/circuit metrics. Use causal interventions separately from magnitude plots.

## P2 — reinforcement learning (next)
- 5x5 GridWorld; DQN with 25 -> 32 -> 32 -> 4.
- Track online and target network identity separately, TD loss, return, epsilon, environment and optimizer step.
- Change reward location in a controlled experiment to study adaptation.
- Include repeated seeds and independent evaluation.

## Research validation
Compare video-assisted discovery with conventional scalar logging using held-out runs and pre-registered hypotheses.
Do not claim causal importance from weight magnitudes or animation alone.
Do not infer a phase transition from a single trajectory.
