# Feeling layer (part 2): teach the fly the feelings of your words

Date: 2026-10-31. Status: design approved in chat; awaiting spec review.
Builds on part 1 (`docs/superpowers/specs/2026-10-31-feeling-layer-design.md`, branch `feat/feeling-layer`).

## Goal

When a chat message carries a **Good** or **Bad** feeling, the result card offers to *teach* the fly
that feeling for one word of the message. One tap runs the Lab's existing learning (the
connectome-wired rate model of the mushroom body, spec §16) with reward or punishment dopamine,
saves the memory to the fly's vault, and reports what the fly learned. The next time the word comes
up in chat, the existing "Remembers 'X'" line shows it.

The fly still does not understand words: a word is a fixed smell, and dopamine pairing is how real
flies attach good or bad to a smell. The AI only suggests which word carries the feeling.

## Decisions (from the design conversation)

| Question | Decision |
|---|---|
| Which word is taught | The AI suggests it (B); the card also offers the message's words to pick from. |
| Strength | Percent sets pairings by part 1's levels: 15–39 → 2, 40–69 → 4, 70–100 → 6. |
| Where it runs | In the chat card (A): progress, then a result line and a "See it in the Lab" link. |
| How the word is marked | An optional `word` on Good/Bad feelings in the existing AI answer (approach 1). |

## What the person sees

Under the feeling bars, one row per **Good** or **Bad** feeling with percent ≥ 15:

`Teach the fly:  [die = Bad · 6 pairings]   or pick another word: unlimited · food · friends · die`

- The suggestion button appears only when the AI's word passed the check below.
- Word buttons: the message split on whitespace and punctuation; a token is kept if it is letters
  only (any script, with combining marks), 2–30 characters (the Lab's word limit, `odor.MAX_LEN`); duplicates removed (case-insensitive,
  NFC), in message order, at most 12. Thai has no spaces, so a long Thai phrase may yield no button;
  the AI's suggestion still works because it only needs to be found in the message.
- Tap → the row shows "Teaching… (saves to the fly's memory)" and every teach button on the page is
  disabled until it finishes. Then: "The fly learned: <approaches|avoids|ignores> '<word>'
  (PI <signed 2 decimals>) · saved to its memory · See it in the Lab" (link to `lab.html`).
  Approach/avoid/ignore come from the Lab's existing valence of the PI vs air.

Rules:
- Teaching always uses "This fly's memory" and saves. The tap is the consent; nothing is taught
  without it.
- Good → reward (PAM), Bad → punishment (PPL1). Other feelings never get a teach row.
- Repeated teaching adds up; teaching the opposite feeling pulls the memory back (existing Lab behavior).

## Data flow

```
message → translator → feelings; Good/Bad items may carry "word"
  → FlyService.talk keeps a word only if it is in the message (shared word matcher)
  → translation.feelings[i].teach = {word|null, signal, pairings}  (Good/Bad, percent ≥ 15)
    translation.words = picker list
card tap → POST /api/lab/teach {word, feeling, percent}
  → server computes signal + pairings itself; validates the word like the Lab does
  → LabService.start(ProtocolRequest("custom", cs_plus=word, cs_minus=None, signal, pairings,
                     extinction=0), fly="memory") → {job_id}
  → card polls GET /api/lab/jobs/{job_id} (existing) → result line
```

## Components

- **AI answer** (`flybrain/translator.py`): feeling items accept an optional `word` (string, ≤ 30
  characters). The prompt adds: "For good and bad only, also give `word`: the single word from the
  message that carries that feeling, exactly as written." `_tool` schema adds `word` (string) to the
  item, not required.
- **`flybrain/feelings.py`:** `clean` keeps `word` when it is a non-empty string for `good`/`bad`
  (ignored for others) and returns it separately; `teaching(feeling_id, percent) -> {"signal",
  "pairings"} | None` (good → reward, bad → punishment; pairings 2/4/6 by level; None under 15 or
  for other feelings).
- **`StimulusPlan.feeling_words: dict[str, str]`** (default `{}`): feeling id → suggested word.
- **Shared word matcher (`flybrain/words.py`, new):** `find(word, text) -> int` and
  `norm_text(text)` moved from `flybrain/lab.py` (Lab keeps using them); `pick_list(text) ->
  list[str]` for the picker (rules above).
- **`FlyService.talk`:** drops a `feeling_words` entry whose word `find` cannot locate in the message;
  the response adds `teach` per Good/Bad feeling and `translation.words` (empty when no Good/Bad
  feeling ≥ 15).
- **`POST /api/lab/teach`** (`flybrain/api.py`, Lab routes): body `{word: str ≤ 30, feeling:
  "good"|"bad", percent: int 0–100}`; same-origin guard as the settings POSTs (it writes the vault);
  `teaching()` None → 422; Lab missing → 503 (existing "Lab unavailable" message); a second job
  queues behind a running one (existing Lab behavior, no busy error); invalid word → 422 with the Lab's message; returns `{"job_id"}`.
- **Web (`web/app.js`, `web/style.css`):** the teach row, picker, progress, result line and errors.

## Edge cases

- AI word not in the message, or on a non-Good/Bad feeling → dropped; picker still shown.
- No picker words (emoji/numbers only) and no suggestion → no teach row.
- Lab unavailable → "The Lab isn't available right now." A job queued behind a running Lab
  experiment shows "Waiting for the Lab…" while its state is "queued". Job error → its text; a finished job without a
  vault note → "Teaching didn't finish; nothing was saved."
- Cross-site request to `/api/lab/teach` → 415/403, nothing taught.
- The page's own signal or pairings are never sent or trusted; only `word`, `feeling`, `percent`.
- Keywords and chips never produce Good/Bad, so they never show a teach row.

## Testing

- `feelings.teaching` boundaries and mapping; `clean` keeps `word` only for good/bad strings.
- `words`: "die" not found in "diet"; Thai substring found; `pick_list` (≤ 12, ≥ 2 chars, dedupe,
  order, digits/emoji dropped).
- Service: invented word dropped, real word kept; `teach` and `words` in the response.
- API with a fake Lab: correct `ProtocolRequest` (custom, cs_minus None, extinction 0, signal,
  pairings) and `fly="memory"`; page-sent pairings ignored; 415/403 cross-site; 503 no Lab;
  422 bad feeling or word.
- Browser on the scratch vault (`FLYBRAIN_VAULT` in the scratchpad, never `fruitflyVault/`): teach a
  word from a Bad message, see the result line, then mention the word and see "Remembers…".

## Out of scope

Teaching from the Lab page (it has its own form), undo/forget (Lab "Reset fly" exists), teaching
other feelings, Thai-specific word splitting beyond the Lab's current matcher.
