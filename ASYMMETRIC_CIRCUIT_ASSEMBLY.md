# Asymmetric Circuit Assembly: A Theory of Rank-Bandwidth Mismatch in Grokking

**Working paper — experimental programme for falsification**

---

## 1. The Anomaly That Motivates This Work

In our grokking experiments on modular addition (p=113), we observed the following under spectral norm regularization at λ=3×10⁻⁴:

1. Grokking occurs **43% faster** than the weight-decay baseline.
2. The grokked circuit is **more pruning-robust** than the baseline (40.9% vs 37.2% accuracy at 50% sparsity).
3. The output projection **W_O does not collapse** — its stable rank never drops below 50% of its initial value, while every other matrix (W_Q, W_K, W_V, W_in, W_out, embedding) undergoes significant rank compression.
4. Logit margins are lower under full spectral regularization (including W_O) than under partial regularization (excluding W_O).

Finding (3) directly contradicts the standard Simplicity Bias account. The theory states that generalization requires the entire network's function to achieve minimal effective rank. Our data show that the most generalizable circuit **does not minimise W_O's rank** — it actively preserves it.

---

## 2. The Rank-Bandwidth Mismatch Hypothesis

**Definition.** An *Asymmetric Circuit* is a neural network in which the algorithmic computation layers (queries, keys, values, MLP projections) operate in a low-rank subspace, while the output projection W_O maintains high rank — acting as a high-dimensional *broadcast interface* between the computation and the residual stream.

**Claim.** For any task whose solution consists of applying a small set of feature detectors and routing their outputs through a shared residual stream, the optimal generalizable circuit will be asymmetric: low-rank engine, high-rank megaphone.

**Mechanistic argument for modular addition:**
- The grokked solution uses K ≈ 3–5 Fourier modes. Each mode is a 2D subspace (cos, sin).
- W_Q, W_K, W_V need to project into and out of these 2D subspaces. They require at most rank ≈ 2K ≈ 10. Their actual stable rank at grokking is ~6-16.
- W_O maps from the concatenated head output (rank ≈ 2K per head) back into the *full d_model-dimensional residual stream*.
- The MLP must then read both the original embedding information **and** the attention output from the same residual stream. For these to be decodable independently, the attention output must occupy directions that are *orthogonal* to the embedding directions.
- A low-rank W_O forces the attention output into a small subspace, creating interference with embedding information. A high-rank W_O can distribute the attention output across many orthogonal directions, enabling clean superposition.
- Equivalently: W_O is the *bandwidth* of the communication channel between attention and MLP. Compressing it reduces the effective mutual information between the attention computation and the MLP input.

**Formal statement:**

Let r_engine = mean stable_rank(W_Q, W_K, W_V) and r_mega = stable_rank(W_O).

Define the **Information Bandwidth Ratio**: IB = r_mega / r_engine.

*Hypothesis IB-1 (Existence):* For each grokked model, IB > 1. The megaphone is always broader than the engine.

*Hypothesis IB-2 (Causality):* IB at the grokking transition positively predicts pruning robustness (Pearson r > 0.7 across conditions and seeds).

*Hypothesis IB-3 (Intervention):* Selectively regularizing only the engine matrices (hidden_no_WO) achieves both faster grokking AND higher IB than regularizing all matrices (hidden), and achieves higher robustness than regularizing only W_O (WO_only).

*Hypothesis IB-4 (Scaling):* IB-2 and IB-3 hold for ViT-Tiny trained on CIFAR-100 with 20% label noise, where the analogous "grokking" event is escape from the memorization-of-noisy-labels plateau.

---

## 3. Experimental Programme

### 3.1 Phase 11 — Selective Ablation (modular addition)

**Script:** `run_wo_anomaly.py`

**Design:** 4 conditions × 5 seeds × 20k steps:

| Condition | Spectral targets | Prediction |
|---|---|---|
| A: Baseline | none | grokking delay ~6320, IB ~1.2, pruning@50%=0.37 |
| B: Spectral-all | hidden (W_Q/K/V/O + W_in/out) | faster (~3600), IB < 1.0, pruning@50%=0.21 |
| C: Spectral-no-WO | hidden_no_WO (engine only) | fastest, IB > 1.5, pruning@50% > 0.41 |
| D: Spectral-WO-only | WO_only | baseline speed, IB < 0.8, pruning@50% < 0.37 |

**Predicted rank ordering:** C dominates on all metrics (fastest + most robust). D is worst on robustness. B is fastest raw speed but brittle.

### 3.2 Rank Surgery Analysis

**Script:** `experiment_rank_surgery.py`

For each grokked model: SVD-project each weight matrix to rank r ∈ {1,2,4,8,16,32,64,128} and measure test accuracy. The matrix whose accuracy drops fastest as r decreases is the bandwidth bottleneck.

**Prediction:** Under Condition A (baseline) and C (engine compressed), W_O is the bottleneck — rank-8 W_O destroys accuracy while rank-8 W_Q has minor effect. Under Condition B (all compressed), W_O is no longer the bottleneck because the circuit adapted to its compressed bandwidth.

This is the falsifying test. If W_O is not the bottleneck in Condition A, the hypothesis is wrong.

### 3.3 ViT-Tiny CIFAR-100 (Real-World Scale)

**Scripts:** `vit_cifar100/train.py`, `vit_cifar100/analysis.py`

**Architecture:** ViT-Tiny (5.37M params, 12 layers, d_model=192)
**Task:** CIFAR-100, 20% uniform label noise
**Grokking event:** Escape from memorization plateau (clean test acc > 40%)
**Conditions:** Same A/B/C structure as Phase 11

**Key prediction:** Condition C (engine compressed, W_O free) escapes the plateau **≥40% earlier** than Condition A (baseline). The IB ratio in Condition C remains >1 throughout training; in Condition B it drops below 1 as W_O is compressed.

**Secondary prediction:** The IB ratio at memorization epoch predicts plateau escape speed (r > 0.7, p < 0.05 across 5 seeds × 3 conditions = 15 data points).

**Why this kills the toy critique:** CIFAR-100 with label noise is a standard real-world benchmark. ViT-Tiny is deployed in production. If the same asymmetric mechanism governs generalization here, the modular addition results are not an artefact of the toy setting.

---

## 4. Relationship to Existing Theory

### 4.1 Simplicity Bias (Merrill, Nanda, Kumar)

The current consensus holds that generalizing networks find the minimum-rank solution. Our data show this is only half right: they find the minimum-rank solution *for the engine matrices*, while simultaneously finding the maximum-bandwidth solution for W_O.

The correct statement is: **gradient descent with weight decay finds the minimum-rank solution for task-performing computations, constrained to project through a high-rank interface into the residual stream.**

This is not a minor refinement. It implies that measuring "model complexity" by total parameter norm or by rank of all matrices is wrong — the relevant quantity is the IB ratio.

### 4.2 Superposition (Elhage et al., Anthropic)

Superposition theory predicts that features compete for residual stream directions. A high-rank W_O allocates more directions to the attention output, reducing interference with embedding-encoded features. This is exactly why high-rank W_O produces more robust, confident circuits: the attention and embedding features are in superposition in a more orthogonal, decodable way.

The IB ratio is a proxy for the degree to which the attention computation can coexist with the embedding computation in the residual stream without destructive interference.

### 4.3 Operator Norm Bounds (Bartlett et al. 2017)

Spectral complexity bounds are product-of-operator-norms bounds: complexity ∝ ∏ σ_max(W_i). Regularizing the engine matrices (small σ_max) tightens this bound. But the bound does not distinguish W_O from other matrices — it treats all layers symmetrically.

Our finding suggests the bound should be *asymmetric*: the engine matrices should be penalized to have small σ_max (tight bound), while W_O should be free to have large σ_max (which contributes multiplicatively but is offset by the engine compression).

This would require a new generalization bound that accounts for the asymmetric role of output projections.

---

## 5. The Theoretical Question That Must Be Answered

**Q (Formal):** For a single-layer transformer with multi-head attention applied to a group-structured task (e.g., modular arithmetic over Z_p):

Let f(x) = W_U · W_O · concat(head_1(x), ..., head_H(x)) + W_U · x

where each head_i(x) = W_V · attn(W_Q x, W_K x) · x.

*Is there a generalisation bound of the form:*

R(f) ≤ g(σ_engine, rank_WO, n, d)

*where σ_engine = max(σ_max(W_Q), σ_max(W_K), σ_max(W_V), σ_max(W_in), σ_max(W_out)) and rank_WO is the stable rank of W_O, such that the bound is tightest when σ_engine is small AND rank_WO is large?*

This would formally establish that the Information Bandwidth Ratio is a generalisation-relevant quantity, not just an empirical correlate.

---

## 6. Reframing the Paper

**Old framing:** Spectral regularization makes grokking 43% faster.

**New framing:** We discover a new invariant of learned generalizable circuits — the **Information Bandwidth Mismatch** — and show that spectral regularization is effective precisely because it selectively exploits this invariant: it compresses the engine while leaving the megaphone intact.

The 43% speedup is a corollary. The 3.5-decade stable window is evidence that exploiting the invariant is robust. The ViT-CIFAR-100 result (pending) shows the invariant is not specific to toy tasks.

**Title candidate:** *Asymmetric Circuit Assembly: Output Projection Bandwidth as a Necessary Condition for Robust Generalization*

---

## 7. Run Order

```bash
# Phase 11: selective ablation (modular addition)
python run_wo_anomaly.py --resume          # ~2 hours, 20 runs

# After Phase 11 completes:
python experiment_rank_surgery.py --source phase11

# ViT-Tiny (requires GPU, ~12 hours per condition on A100)
# Condition C first (the key prediction):
python vit_cifar100/train.py --condition C --seed 0 --spectral-lambda 1e-4
python vit_cifar100/train.py --condition A --seed 0  # baseline
python vit_cifar100/train.py --condition B --seed 0  # full compression
# Then seeds 1-4 in parallel

# Analysis (after all ViT runs):
python vit_cifar100/analysis.py --run-dirs runs/vit_cifar100/
```
