---
language:
- pl
tags:
- knowledge-distillation
- optimal-transport
- moe
- oprd-link
- research
---

# OPRD-Link · Instruktor Lotnictwa 7B 2 → Poziomka Run15

**40 dense blocks → 16 MoE blocks · 256 dimensions · two frozen transport plans**

How do you supervise a 16-block student with all 40 blocks of a teacher? This release maps each student block to a distribution over teacher blocks. It tracks both the state a block produces and the change it makes to the residual stream.

`link.pt` is a **training adapter** for [OPRD-Link](https://github.com/adamo1139/OPRD-Link). It requires both original checkpoints during distillation. It cannot generate text or be merged as a LoRA. The trained student runs independently.

| Role | Checkpoint | Architecture |
|---|---|---|
| Teacher | [Instruktor Lotnictwa 7B 2](https://huggingface.co/cpral/instruktor-lotnictwa-7B-2-hf) | Dense, 40 blocks |
| Student | [Poziomka Run15, step 5214](https://huggingface.co/cpral/poziomka_instruct_eksperyment_bieg15_5214) | MoE, 16 blocks, 4.12B total, ~1.15B active |

## Where does each block look?

![Two transport plans with student blocks on rows and teacher blocks on columns](transport.png)

Each row sums to 100%. Brighter cells carry more supervision. Both plans use the same color scale. The effective number of links is the exponential of each row’s entropy, averaged over student blocks.

| Calibration diagnostic | Hidden states | Residual changes |
|---|---:|---:|
| Mean cosine across all pairs, fit | @hidden_fit_cos@ | @delta_fit_cos@ |
| Mean cosine across all pairs, held out | @hidden_cos@ | @delta_cos@ |
| Shifted-token control | @hidden_shifted@ | @delta_shifted@ |
| Transport-weighted cosine | @hidden_weighted_cos@ | @delta_weighted_cos@ |
| Effective teacher blocks per student block | @hidden_links@ | @delta_links@ |

The plans share **@overlap@%** of their mass. The shifted control pairs student positions with cyclically displaced teacher positions within each batch. The held-out split also determines the transport costs, so these numbers measure calibration. Answer quality and knowledge transfer require separate evaluation, including [Łodyga](https://github.com/adamo1139/lodyga).

## Calibration recipe

Run15 generated one response per conversation for 4,096 Polish training prompts, at temperature 1 with up to 256 new tokens. Up to 64 positions per response were sampled across its length. The split kept conversations disjoint.

- **3,276 conversations** supplied @fit_tokens@ positions for fitting.
- **820 conversations** supplied @val_tokens@ positions for transport estimation.

Each signal has independent PCA bases, orthogonal Procrustes maps and scale factors for 640 block pairs. Four permutations per pair arrange the coordinates into 32 groups of eight. Matching uses weight and activation statistics, including available routing features. Balanced Sinkhorn transport uses ε = 0.05 and gap weight 1. Both plans remain fixed during training.

## Inspect the adapter

Run inside the [source repository](https://github.com/adamo1139/OPRD-Link) with its training dependencies installed.

```python
from huggingface_hub import hf_hub_download
from geometry import load_link

path = hf_hub_download("@repo@", "link.pt")
link = load_link(path, "student", "cpu")
for signal in ("hidden", "delta"):
    print(signal, link[signal]["plan"].shape)
```

Set `LINK_ADAPTER` to the downloaded path for `bash run_rig.sh train` on a configured rig. The loader checks checkpoint file hashes. See [training instructions](https://github.com/adamo1139/OPRD-Link#trening-ucznia) and the [research draft in Polish](https://github.com/adamo1139/OPRD-Link/blob/main/WIP_OPRD_Link.md).

## Files and scope

- `link.pt` contains the frozen maps in the custom `oprd-link-1` format.
- `report.json` contains aggregate calibration statistics and both full plans.
- `manifest.json` records calibration settings, model file hashes and the adapter SHA-256.

This release excludes prompts, generated sequences and base model checkpoints. It targets this specific checkpoint pair and shared token IDs. Changing either model requires recalibration. Consult the respective model cards for upstream usage terms.
