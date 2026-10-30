# Findings: spiking attempts stopped; rate model (spec §16) passed

- **Date:** 2026-10-30
- **Branch:** `feat/fly-learns-words` (awaiting merge)
- **Spec:** `docs/superpowers/specs/2026-10-27-fly-learns-words-design.md` (§14 amendment)
- **Outcome (historical, spiking attempts):** stopped as agreed. In the connectome-based model, learning did not reproduce the published directions, and the gate does not loosen its assertions. The chat app on `main` is unaffected.

**Current status:** the Lab now runs the connectome-wired rate model of the memory centre (spec §16). Its pre-registered gate passed once: appetitive +0.533, aversive −0.396, extinction −0.396→−0.150, specificity +0.008. Tasks 6–8 (vault, Lab API, Lab page) are done and the branch is awaiting merge. Everything below is the history of the spiking attempts and is kept as written.

## What was built (on the branch, reviewed)

Tasks 1–4 of the plan are complete and reviewed:
- memory config with an MBON valence table (Aso et al. 2014b);
- stable word → odor coding;
- the KC→MBON depression rule with per-word memory;
- the T-maze and the experiment protocols.

Task 5 (memory-centre circuit, PN-targeted odors, MBON background input, expected-PI gate) is in commit `0b98c9c`. It was audited and its unit tests pass (164), but it has not been through a task review.

## What the probes and gate showed

| Model | KC active per word | Word overlap (Jaccard) | Trial time | Learning |
|---|---|---|---|---|
| Whole brain, ORN input | 44–50% | 0.91–0.95 | ~10 s | moves, but not word-specific |
| Whole brain, KC→KC removed | 42–46% | 0.89–0.93 | ~10.6 s | unrelated word moves 96% as much |
| Whole brain, PN-direct input | 45–49% | 0.93–0.97 | ~10 s | — |
| Memory centre only, no MBON background | 0–9% | 0.006–0.03 | ~0.7 s | none (MBONs silent, 0.02 Hz) |
| **Memory centre + 12 Hz MBON background (gate)** | **6.3–8.0% ✓** | low ✓ | **0.77 s ✓** | **appetitive −0.013 ✗, aversive −0.000 ✗** |

The gate's results on the final model:
- **Passed:** naive |PI| ≤ 0.054, specificity Δ −0.001, KC sparseness, speed. Extinction passed only vacuously.
- **Failed:** appetitive expected PI −0.013 (needs > +0.2) and aversive expected PI −0.000 (needs < −0.2).
- **Robustness:** across odor rates 300/400 Hz, background 8/15 Hz, η 0.1–1.0 and every β, appetitive stays ≤ 0 (down to −0.77) and aversive never goes below −0.2.

## Interpretation

1. **The whole-brain antennal lobe saturates.** Any odor, even injected directly into projection neurons, spreads to about 96% of glomeruli. The likely cause is that the model treats every cholinergic synapse as excitatory and local inhibition can't contain it. Every word reaches the memory centre as the same input. The published model (Shiu et al. 2024) was validated on gustatory and grooming circuits, not olfaction.
2. **The isolated memory centre gives a realistic sparse, odor-specific KC code**, which is a positive result. With a measured spontaneous MBON rate (Hafez et al. 2023, about 12 Hz), MBONs fire realistically.
3. **The learning direction comes out wrong or flat.** Much of the odor-evoked approach drive comes from MBON09, an approach output in a reward (PAM) compartment. Appetitive depression therefore removes approach drive, and the PPL1-compartment outputs barely change. Possible causes, untested:
   - the per-type valence signs, which are group phenotypes from split-GAL4 lines;
   - the group-mean drive readout;
   - MBON inputs from outside the memory centre that this circuit omits.

   Changing any of these after seeing the result would be tuning toward the expected answer, which the gate exists to prevent.
4. **Natural mode can't run in the memory-centre circuit**, because the taste neurons for sugar and bitter aren't in it. In the whole brain, sugar barely drives PAM (6.6 Hz vs 6.4 Hz).
5. **(Historical; fixed by `arm_seeds`, spec §15.5.) Sampled 10/100-fly PIs share a seed across arms**, which produced a spurious bias of about −0.12. This should be fixed before any sampled PI is shown to users.

## If this is picked up again

- Decide **in advance**, from the literature and not from these results, how valence is read out: a compartment-level balance per Aso 2014b, or a different MBON subset. Re-run the gate once, unchanged.
- Alternatively, model the missing MBON inputs from outside the memory centre, or fix the antennal-lobe balance in the whole brain, then return to whole-brain learning.
- (Historical, as of the spiking stop: Tasks 6–8 were not started; they are now done, see Current status.) Tasks 6–8 (Obsidian vault, Lab API, Lab page) were not started. Their design stays valid if learning is fixed.

## Evidence

The full tables are in the SDD workspace reports (`task-5-report.md`, `task-5b-report.md`, git-ignored). The calibration sweep script is `scripts/calibrate_memory.py`.

## Addendum: pre-registered second attempt (spec §15)

The readout was re-derived from the literature, committed (`6436e88`), then implemented with β calibrated on naive flies only (`617673d`, β = 0.00123). The gate ran once.

**Signs from dopamine identity:** 54 rows +1, 31 rows −1, 11 rows 0.

**Gate results:**

| Check | Result |
|---|---|
| KC fraction | 6.3–8.0% ✓ |
| Naive expected PI | −0.037…+0.150 ✓ |
| Specificity | +0.001 ✓ |
| Trial time | 0.74 s ✓ |
| **Appetitive** | **+0.012 ✗** (sign now correct, magnitude far too small) |
| **Aversive** | **−0.003 ✗** |
| **Extinction** | **✗** |

**Why:** learning shifts the summed MBON drive by about 20 Hz, while innate differences between untrained odors are about 245 Hz (sun/moon). A β that keeps naive flies indifferent therefore makes learned changes invisible; PI 0.2 would need roughly 330 Hz of learned change. In this connectome circuit, innate odor-specific MBON responses dominate learned ones.

**Outcome:** per §15, the connectome-spiking learning feature stops here. Next step, if any: option 2, a classic rate-based mushroom-body model, possibly constrained by the connectome's PN→KC and KC→MBON wiring.

## Rate-model attempt (spec §16): gate PASSED

Connectome-wired rate model, calibration committed in `ca2cc30` (naive flies only), gate run once at seed 0: KC active fraction 5.0–9.8%; naive expected PI −0.098..+0.150; appetitive +0.533; aversive −0.396; extinction −0.396 → −0.150; specificity +0.008; 0.01 s/trial.

## Robustness check (informational, after the rate-model gate)

`scripts/robustness_rate.py`, committed parameters, nothing retuned. Words were fixed before running. Fresh naive pairs: tree/fish, book/rain, fire/bird, milk/stone, night/gold (seeds 0–4). Fresh CS+/CS− pairs: honey/smoke, coffee/garlic, lemon/rose (seed 0). Counts are inside the §14 thresholds.

| Check | In threshold | Range |
|---|---|---|
| KC fraction, 5 gate words x seeds 1–4 | 18/20 | 0.048–0.096 |
| Naive expected PI, gate pairs x seeds 1–4 | 17/20 | −0.101..+0.163 |
| Naive expected PI, 5 fresh pairs x seeds 0–4 | 15/25 | −0.141..+0.173 |
| Appetitive, seeds 1–4 | 4/4 | +0.533..+0.543 |
| Aversive, seeds 1–4 | 4/4 | −0.404..−0.393 |
| Extinction lowers \|PI\|, seeds 1–4 | 4/4 | −0.147..−0.157 (from ≈ −0.40) |
| Appetitive, 3 fresh CS+/CS− pairs, seed 0 | 3/3 | +0.442..+0.579 |
| Aversive, 3 fresh CS+/CS− pairs, seed 0 | 3/3 | −0.462..−0.314 |
| Specificity delta, seeds 1–4 | 4/4 | +0.008..+0.009 |

Reading: learning, extinction and specificity are robust across seeds and new words. The naive-indifference check is not. The expected PI barely moves with seed (a given pair gives nearly the same value each time), so the failures are word-pair-specific innate biases, not noise. The gate pair apple/pear sits at the edge (+0.149..+0.163, failing at 3 of 4 new seeds), and 2 of the 5 fresh pairs (about +0.16 to +0.17) exceed 0.15. KC sparseness fails for 2 of 20 draws (0.048 and 0.049 just under 0.05). The seed-0 pass therefore had little margin on the naive and KC checks.
