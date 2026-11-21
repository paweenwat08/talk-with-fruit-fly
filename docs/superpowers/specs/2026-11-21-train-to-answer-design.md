# Train the fly to answer — design

## Intent

The person wants to *talk* with the fly and get an answer back in words ("หิวไหม" → "กิน"), with
the answer chosen by the fly's own brain model, not written by us. They chose to stay strictly with
what the brain does: the fly can't understand language, but it can be **trained like an animal**
to pick one answer word for a cue word, and then pick it again when asked in chat.

## What the spike showed (2026-11-21, throwaway, not in the repo)

Rate model of the mushroom body (the Lab's model, spec §16), 3 flies per row, 4 training epochs.
Training: smell(cue + answer) together; correct pair with reward (PAM), wrong pair with punishment
(PPL1). Every answer was right for one cue and wrong for others, so only the *pair* carried
information. Test: smell(cue + each answer); the answer with the highest MBON approach drive wins.

| task | chance | before | after |
|---|---|---|---|
| 3 cues × 3 answers (Thai) | 33% | 33% | 100% (3/3 flies) |
| 6 × 3 | 33% | 50% | 100% |
| 10 × 4 | 25% | 13% | 100% |
| 15 × 4 | 25% | 27% | 56% |
| 20 × 4 (also with 10 epochs) | 25% | 22% | 30% |

So the model memorises up to about 10 cue→answer pairs; beyond that memories interfere, and more
practice doesn't help. It only answers trained cues.

## Goals

1. **Lab: "Train it to answer" panel.** The person lists up to **10 questions**. Each has one **cue
   word** (e.g. หิว), one **right answer** and **1–3 wrong answers** (2–4 options in total).
   Pre-filled example: หิว → กิน (นอน, บิน); ง่วง → นอน (กิน, บิน); กลัว → บิน (กิน, นอน).
   "Train" runs a background job (progress: trial i of n), then tests every question and shows
   ✓/✗ per question and the overall score, plus the honest limit text: it memorises pairs, it
   doesn't understand them; about 10 questions at most.
2. **Chat: the fly answers.** If a chat message contains a trained cue word (same word finder the
   chat already uses for learned words: substring for Thai, whole word otherwise), the card shows
   an answer block: the chosen word, and "82 of 100 flies picked it", plus a small line saying the
   cue was picked out of the message by the app and the brain chose the answer. The usual sense
   reaction (hearing, taste…) still runs and shows as today. No cue found: card unchanged.
3. **Memory that lasts.** Saved in the vault in its own folder `Answers/`: `Answers/Answers.md`
   (readable in Obsidian: table of cue, right answer, options, last test result, date) and
   `Answers/answers.npz` (synapse factors + the training list). "Reset fly" archives `Answers/`
   with everything else. The memory panel shows "Trained answers: N questions, X% correct".
4. **Thai and English** for every new text (web/i18n.js), script version bump to `?v=3`.

## Non-goals

- Answering cues that were never trained, or understanding meaning (similar words don't help:
  odors come from spelling).
- Free-text or sentence answers; answers outside the trained options.
- The whole-brain spiking model (the Lab's rate model only, as for word learning).
- More than 10 questions (blocked in the UI and the API).
- The template "fly voice" idea (separate, later).

## Anti-goals (a failure even if it works)

- Any answer not chosen by the brain model (no fallback text dressed up as the fly's answer).
- Wording that suggests the fly understands the question.
- Training answers changing the existing learned words or their T-maze results (and vice versa).
- Writing the user's real vault during tests (tests use `FLYBRAIN_VAULT` scratch paths).

## Constraints

- One simulation at a time: training and chat answers go through `FlyService.run_exclusive`, and
  training runs under the Lab lock like other Lab jobs.
- Words follow the Lab word rule (`normalize_word`, 1–30 chars). A cue may not also be one of its
  own options; options within a question must differ; cues must differ from each other.
- The vault's `Memory/` folder is read as learned words, so answer memory must not go there.
- Localhost only, as today.

## Approaches (decided with the person)

- **Matching chat to a trained question:** cue words (picked) vs exact whole sentences. Exact
  sentences fail on any typo ("หิวไหม" vs "หิวข้าวมั้ย" smell completely different). Cue words
  match any message containing the word; the app finds the word, the brain picks the answer.
- **Where the answer memory lives:** vault `Answers/` folder (picked) vs server memory only
  (lost on restart) vs merged with the learned-word memory (closest to biology, but answers and
  word preferences would disturb each other and the spike's capacity numbers would no longer hold).

## How it works (decided)

- **Training** always starts from an empty answer memory and trains the whole list (as in the
  spike): epochs = 4; each epoch visits every (cue, option) pair once in a shuffled order;
  reward (PAM at `dan_rate_hz`) for the right option, punishment (PPL1) for wrong ones; `learn()`
  updates one factor vector. Trials = 4 × total options (≤ 160 for 10 × 4).
- **Answering**: weights = base + the answer memory only (learned words not applied). For each
  option, one test arm of `test_trials` flies smelling cue + option (MBON background as in the
  T-maze). Each fly gives the option its own brain drives most; report the count per option and
  the winner (most flies). *Changed during building:* the first version used the T-maze's walking
  noise, softmax(beta × drive). On the real model a trained pair's margin is ~30 drive units with a
  fly-to-fly spread of ~3, so every brain prefers the right answer, but beta (calibrated for word
  preferences hundreds of times larger) turned that into a near-random 30–40% vote and 1–2 of 3
  right. Answering has no maze to walk, so the walking noise is left out. Seeds derived from the cue and option words, so the same question gives
  the same answer until the memory changes; results cached per memory checksum.
- **Self-test after training** = the same answering procedure on every trained cue; "correct" when
  the winner is the right option.

## Settled during review (designer's calls, the person can overrule)

- Training always uses and saves to *this fly* (no "fresh fly" option for answers): the point is
  to keep the answers for chat.
- A failed or interrupted training job leaves the saved answer memory unchanged; chat keeps using
  the previous memory until a new one is saved.
- The answer block always shows the fly counts, even when the vote is close to chance; no
  confidence threshold hides it (honest over tidy).
- Sense chips (no typed text) never trigger an answer. If the Lab is unavailable, chat works as
  today with no answer block.
- A cue matches inside longer Thai words too (the chat's existing word finder: "กิน" is found in
  "กินน้ำ"); accepted, since it's the same rule learned words already use.

## Left to the builder

- Exact API shape (suggested: `POST /api/lab/answers/train`, `GET /api/lab/answers`, `answer`
  field on `/api/talk` responses; reuse `/api/lab/jobs/{id}` for progress).
- Panel layout inside the Lab page, and the answer block's look in the chat card (should match the
  existing card style and work at phone width).
- How the npz stores the training list; `Answers.md` wording.
- Test design: unit tests with a fake simulator for validation, storage and reset; one slow
  pre-registered check that 3 × 3 reaches 100% on the real model, like `test_learning_gate`.
- If a message contains two cues, answer the first one found (by position) only.
