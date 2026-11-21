# Starter Fly — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** People who clone the repo get a fly that already knows a few words and answers, seeded automatically into an empty vault, plus a Lab button to start over from it.

**Architecture:** `starter/` (committed) is a small vault snapshot made by `scripts/build_starter_fly.py`, which runs real Lab experiments and answer training into a temporary vault. `Vault.seed_from()` copies it into an empty vault at startup; `LabService.start_from_starter()` archives the current memory then seeds. Answer memory is stored by synapse root IDs (like word memory) so it doesn't depend on one machine's array order.

**Spec:** the approved design in conversation 2026-11-21 (auto-seed when the vault is empty + "Start from the starter fly" button; contents: honey/smoke, น้ำผึ้ง/ควัน; answers หิว→กิน, ง่วง→นอน, กลัว→บิน, hungry→eat, sleepy→sleep, scared→fly).

## Global Constraints
- Never overwrite existing memory: seeding happens only when the vault has no `Words/*.md`, no `Memory/*.npz` and no `Answers/answers.npz`.
- The button archives first (same as Reset fly), nothing is deleted.
- Starter content comes from the real rate model with fixed seeds; the build script refuses to write if any trained answer is wrong.
- Old full-length `answers.npz` files still load.
- New text in English and Thai; script tags `?v=6`.

## Review Focus
1. Vault with only `Welcome.md`/`.obsidian`/`Archive`/`Experiments` → counts as empty and is seeded. (Task 2 test.)
2. Vault with one learned word → never seeded. (Task 2 test.)
3. `starter/` missing (someone deleted it) → server starts normally, button reports "not available". (Task 2/3 tests.)
4. Starter built for other wiring (synapse key not found) → the vault skips it with a warning instead of crashing. (Task 1 test.)

---

### Task 1: Answer memory stored by synapse root IDs
- Files: `flybrain/answer_store.py`, `flybrain/lab.py` (`_load_answers`), `tests/test_answer_store.py`, `tests/test_lab.py`
- Interfaces: `save(root, items, factors, result, syn_key)` writes `pre_root`, `post_root`, `factor` for factors ≠ 1 (plus `meta`); `load(root, syn_key) -> dict | None`, `syn_key` = `mcfg.syn_key` (`[S, 2]` root IDs). Old files with a full `factors` array of length S still load. Unknown synapse pair → `AnswerStoreError("... doesn't match this brain's wiring ...")`.
- [ ] Tests: round trip (factors equal); file holds only changed synapses; old full-format file loads; unknown pair raises; wrong-length old file raises. Watch fail → implement → pass → full suite → commit `refactor: answer memory stored by synapse root IDs`.

### Task 2: Seeding the vault from `starter/`
- Files: `flybrain/vault.py` (`is_empty() -> bool`, `seed_from(src: Path) -> bool`), `flybrain/lab.py` (`start_from_starter() -> str` archive path; `starter_available` in `memory()`), `flybrain/api.py` (`STARTER_DIR = PROJECT_ROOT / "starter"`; seed in `_build_lab`; `POST /api/lab/starter` same-origin → `{"archive"}`; 404 "The starter fly isn't in this copy of the project" when missing), tests in `tests/test_vault.py`, `tests/test_lab.py`, `tests/test_api.py`.
- `seed_from` copies `Words/`, `Memory/`, `Answers/`, `Experiments/`, `Fly.md` from `src` only when `is_empty()`; returns whether it copied; existing files are never replaced.
- [ ] Tests: empty vault (with Welcome.md, .obsidian, Archive, Experiments) seeded; vault with a word not seeded; seeded vault syncs the starter words; `start_from_starter` archives then seeds; missing starter → False / 404; same-origin enforced. Fail → implement → pass → commit `feat: seed an empty vault from the starter fly`.

### Task 3: Build the starter fly
- Files: `scripts/build_starter_fly.py`, `starter/**` (generated, committed), `.gitignore` (make sure `starter/` is tracked), `docs/dataset.md` (starter fly is derived data; regenerate with the script).
- Script: real model (as `_build_lab`), temp vault, `LabService` jobs in memory mode: appetitive `honey` vs `smoke`, aversive `smoke` vs `honey`, appetitive `น้ำผึ้ง` vs `ควัน`, aversive `ควัน` vs `น้ำผึ้ง`; then `start_answers` with the 6 items; refuse to write unless answers score 6/6; copy the temp vault's `Words/ Memory/ Answers/ Experiments/ Fly.md` to `starter/`.
- [ ] Run it; check `starter/` size (< 1 MB) and contents; full suite; commit `feat: starter fly (real-model memory snapshot)`.

### Task 4: Lab button + README
- Files: `web/lab.html` (button beside Reset fly), `web/lab.js` (confirm, POST, status, reload memory + answers), `web/i18n.js`, `web/style.css`, version `?v=6`, `README.md` (starter fly lines).
- [ ] Browser check on the scratch-vault server: fresh scratch vault is seeded at startup (memory panel shows 4 words, answers 6 of 6); chat "หิวข้าวมั้ย" answers กิน; button archives and re-seeds; Thai and English. Commit `feat: Lab button to start from the starter fly`.
