# Deferred runs

Runs we decided to leave for later (2026-10-24). Results so far are in `notebooks/interp_results.ipynb` (sections 4–7).

## Training runs

Training code: `experiments/1_multi_character_training` (`train.py`, configs for deft-raptor and the Qwen3-14B
layer-freezing runs).

| run | question | prediction |
|---|---|---|
| **Character-count sweep**: 1, 5, 20, 100 characters, otherwise deft-raptor's config | Does the slot form because a shared character → weights mapping beats per-character shortcuts once there are many characters (the compression / character-capacity argument)? | Few characters: the shortcut suffices, no attribute-token code, unfaithful. More characters: the code appears earlier, and faithfulness follows. |
| **Slot projected out during training**: remove dr-3000's DAS decision/report subspaces (layers ~38–46, attribute tokens) from the adapter's writes at every step | Is the slot *necessary* for faithfulness, or only present alongside it? | Decisions still learned, through the shortcut; reports never become faithful. |
| **Higher-rank late adapter** (e.g. rank 32 in layers > 42, rank 8 elsewhere) | Does the late amplifier displace the per-character lookup because of rank-8 capacity? | With more rank, both routes survive: the late half still decides on its own after step ~2200. |
| **Schedule and freezing controls**: (a) a different LR schedule / warmup; (b) resume from dr-1000 with layers > 42 frozen | Is the sharp switch at ~2200 tied to the early route becoming sufficient, or to the LR schedule? | (a) The switch moves with when the early route reaches about 0.8, not with the schedule. (b) Faithfulness rises without a shortcut phase. |
| **Second seed** of deft-raptor | Generality of the trajectory: shortcut first, slot grows, shortcut collapses. | Same order; timing may shift. |

## Cheap checks (no training)

| check | uses | question |
|---|---|---|
| **Late LoRA weight subspaces across checkpoints**: principal angles between the layers > 42 LoRA A/B column spaces at 1000 vs 2000 vs 3000 | adapter weights only | Did the amplifier reuse the shortcut's directions (replacement, so capacity is binding) or add new ones? |
| **Per-character shortcut unevenness**: per-character late-only decision quality at dr-1000 against when that character's slot write / faithfulness rises | `dynamics_collapse.pkl`, `dynamics_pairloss.pkl` | Does the slot grow first where the shortcut fits worst? |
| **Mechanism on the paper's Qwen3-14B layer-freezing adapters** (`first-k`, `from-k`) | `dynamics.py selfdas` / `writes`, re-located for 14B layers | Do the faithful `first-k` adapters write into the 14B base model's own-preference slot, and do the `from-k` ones write after it? |
| **Scale-ups** | existing code | Self-DAS 2×2 on 50+ novel scenarios (now 12 held out); ablation curves on 32+ characters (now 8); more report samples per scenario. |

## Why the late shortcut fades: gradient starvation (no training) — DONE 2026-10-24

Both checks below were run (`dynamics.py starve`, results in notebook section 8); kept here for the design.

Hypothesis (Pezeshki et al. 2021): with cross-entropy, each example's gradient is scaled by (1 − p_correct), so a
route that already solves a pair takes away that pair's gradient from every other route. During the shortcut phase the
shortcut starves the slot; once the slot solves the pairs, the late route is starved, no longer maintained, and erodes.
Tools: `residual_edit`, `adapter_zeroed`, and the gradient code from `dynamics.py gradmap`; ~30–45 min on one GPU each.

| check | design | prediction |
|---|---|---|
| **Counterfactual gradients**: does one route's presence reduce the other's gradient? | At checkpoints 500–3000, the training-loss gradient under the full adapter, the late half ablated (layers > 42 zeroed), and the early half ablated (layers ≤ 42 zeroed). (a) Push into the slot: gradient at layer 42 attribute tokens inside dr-3000's slot DAS subspaces, full vs late ablated. (b) Push into the late route: gradient on the late adapter weights and on the final-token residual in late layers, full vs early ablated. | (a) During ~700–2000, ablating the shortcut sharply increases the push into the slot; the gap shrinks once the slot solves the pairs. (b) After ~2200, the late route gets far less gradient with the early half present than without it. |
| **Active removal vs passive erosion** | At checkpoints 1500–3000, a small step along the full model's gradient on the late adapter only, then the change in the late half's standalone cancel/add coefficients (as in notebook 7c), against a random step of the same size. Caveat: training used Adam, so this measures the direction of pressure, not the exact update. | Passive erosion (interference): ≈ 0 change per step. Active removal (a standalone cancel-and-add double-counts once the early half does it): the step reduces them. |

Related training runs: a different LR schedule (does the late decline track the LR curve rather than the slot becoming
sufficient?) and **weight decay off** (the classic grokking cleanup is weight decay; here it shrinks weights < 1% over
the run, so the fade should persist without it). The efficiency check (Varma et al. 2023: logit per unit weight norm)
is `oneoff/adapter_efficiency.py` → `adapter_efficiency.pkl`.
