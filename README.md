# Muon & Compression Lab

An experimental PyTorch notebook study exploring **Muon** (momentum orthogonalized via Newton–Schulz iterations, originally introduced by Keller Jordan et al.) paired with **gradient/tensor compression**, **error feedback**, and **honest wire-byte accounting**.

## What This Repo Covers

- **From-Scratch Muon Optimizer:** Implements `Muon` and `newton_schulz_trace` for 2D matrix parameters, tracking singular value spectra and orthogonality defects across iterations.
- **Compression & Error Feedback:** Compares sparsification (`topk`) and symmetric quantization ordering (`sparse_then_quant` vs. `quant_then_sparse`) with an `ErrorFeedbackBuffer`.
- **Honest Wire-Byte Accounting:** Accounts for serialized index bytes and block-wise scale overhead rather than reporting naive sparsity/bit-width ratios alone.
- **Benchmarks & Visualizations:** Evaluates optimizers and compression ablations on a 2D quadratic, a compact MLP, and a character-level NanoGPT on Tiny Shakespeare.

## Visuals

![NanoGPT Benchmark Summary](nanogpt_benchmark%20(1).png)

![Joint Ablation Curves](joint_ablation_curves.gif)

![NanoGPT Curves](nanogpt_curves%20(1).gif)

## Key Takeaways

- **Optimization vs. Runtime:** On a 400-step Tiny Shakespeare NanoGPT run, Hybrid Muon + AdamW achieved lower final validation loss (`1.5797`) than AdamW alone (`1.7044`), while taking longer wall-clock time (`460.62s` vs. `23.75s`) due to Newton–Schulz matrix iterations and diagnostic logging.
- **Compression + Error Feedback:** Compressing 2D updates with error feedback helps preserve convergence while reducing transmitted update bytes; fill in your exact final joint-ablation numbers (`val_loss`, `cum_wire_kib`, and `elapsed_s`) from `joint_ablation_results.json` here if desired.

## References

- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., & Bernstein, J. (2024). *Muon: An optimizer for hidden layers in neural networks*. https://kellerjordan.github.io/posts/muon/
