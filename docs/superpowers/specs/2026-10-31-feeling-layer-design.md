# Feeling layer (part 1): words → feelings → fly senses

Date: 2026-10-31. Status: design approved in chat; awaiting spec review.

## Goal

Make the chat translation visible and honest. Today the AI jumps from a message straight to fly
senses ("starve" → sugar · high) and nobody can see why. With this change the translator first
names **feelings with a strength** ("Hunger 60%, Bad 85%, Sweet craving 70%"), and a fixed,
visible table turns each feeling into what the fly brain can actually receive, or says honestly
that a fly can't feel it yet.

The fly still does not understand words. The AI does the reading; the feelings are the bridge;
the fly brain only reacts to senses. The card makes those three layers visible.

**Part 2 (separate design, later):** use Good / Bad feelings to *teach* the fly in the Lab
(reward / punishment dopamine), so it learns the feelings of your words. Nothing in this part
touches dopamine or the Lab.

## Decisions (from the design conversation)

| Question | Decision |
|---|---|
| What the layer does | Show the reasoning (option A). Brain input stays the 5 senses. |
| Feeling names | A fixed list (8 feelings), not free-form. |
| % → strength | Snap to the existing 3 levels; the bar keeps the exact %. |
| Keywords and chips | Produce feelings too (fixed 50%), so every card looks the same. |
| Card layout | Layout A: one list sorted by strength, each bar says where it goes. |
| Architecture | Approach 1: translators output feelings only; senses are derived by a fixed table. |

## The feelings — `config/feelings.yaml`

| id | Label | Meaning (given to the AI) | Fly receives |
|---|---|---|---|
| `sweet` | Sweet craving | wanting or enjoying something sweet or tasty | `sugar` |
| `thirst` | Thirst | wanting to drink; water, wetness | `water` |
| `disgust` | Disgust | something tastes bad, rotten or poisonous | `bitter` |
| `fear` | Fear | danger, a threat, something coming at you | `looming` |
| `touch` | Touch | being touched, poked, brushed, wind | `antenna_touch` |
| `good` | Good | pleasant, loving or rewarding in general | none: "can't feel this yet" |
| `bad` | Bad | unpleasant, sad or harmful in general | none: "can't feel this yet" |
| `hunger` | Hunger | being hungry or starving | none: "can't feel this yet" |

Each entry: `id`, `label`, `meaning`, `channel` (a channel id from `config/channels.yaml`, or
`null`). Loading fails fast if a `channel` is not a known channel id.

### Percent rules (one place: `flybrain/feelings.py`)

- The translator gives each feeling it finds an integer `percent` (0–100); absent feelings are omitted.
- `percent < 15` → shown on the card, not sent to the fly.
- 15–39 → `low`; 40–69 → `med`; 70–100 → `high`.
- Two feelings on the same channel (impossible with this list, guarded anyway): the stronger wins.
- Feelings whose `channel` is null are shown and never sent.

## Data flow

```
message
  → translator (Claude / Ollama / Local app / Online API / Keywords)
      → feelings [{id, percent}] + unmapped
  → feelings.to_plan(feelings)           # pure, uses config/feelings.yaml
      → StimulusPlan(channels=[(id, low|med|high)], unmapped, source, feelings=[...])
  → brain simulation (unchanged)
  → response "feelings": [{id, label, percent, sends: "looming · high" | null}]
  → result card: feeling bars (layout A)
```

## Components

- **`flybrain/feelings.py` (new):** `load_feelings(path)`, `normalize(raw)` (known ids only,
  percent clamped to 0–100 as an integer, duplicates merged keeping the higher), `level(percent)`,
  `to_channels(feelings)`, and `describe(feelings, config)` for the response (label, percent,
  `sends` text). Pure functions, no I/O beyond loading the YAML.
- **`StimulusPlan`** gains `feelings: list` (default empty) of `(id, percent)`, sorted by percent
  descending. `channels` keeps its shape, so the brain, cache and readouts are untouched.
- **Shared translator prompt and schema** (`flybrain/translator.py`, `flybrain/translators/_llm.py`):
  the tool / JSON schema asks for `feelings: [{id: enum, percent: 0..100}]` and `unmapped`;
  the system prompt lists each feeling's label and meaning. `_valid` / `normalize` validate
  feelings instead of channels; channels come from `feelings.to_channels`. Claude, Ollama,
  Local app and Online API all use this shared part.
- **Keyword translator:** each keyword list points to a feeling at a fixed 50% (sugar words →
  `sweet` 50, water → `thirst` 50, bitter → `disgust` 50, touch/wind → `touch` 50, looming →
  `fear` 50). Its source label adds "fixed strength". Keywords never produce good / bad / hunger.
- **Stimulate directly chips:** a chip keeps its configured intensity (`chip_intensity`), and the
  plan carries the feeling whose `channel` is the chip's channel at that level's representative
  percent (low 25, med 55, high 85), so the bar and what the fly received always agree.
- **API (`/api/talk`, `/api/stimulate`, `/api/settings/test`):** responses include
  `translation.feelings`: `[{id, label, percent, sends}]`, where `sends` is e.g.
  `"looming · high"`, `"not sent (under 15%)"`, or `null` for can't-feel-yet feelings.
- **Web (`web/app.js`, `web/style.css`):** layout A between the plain-words line and the behavior
  rows: label "Feelings in your words", rows sorted by percent with a bar, the %, and under it
  `→ sugar · high` or a greyed `→ the fly can't feel this yet`. The sense-chip row is removed
  (each bar names its sense). The settings Test result shows the same bars.

## Edge cases

- Unknown feeling id from the AI → dropped. No valid feelings left → one retry, then "The fly
  can't sense that." (existing unmapped path).
- `percent` missing or not a number → that feeling is dropped; a number outside 0–100 is
  clamped. Only when no valid feeling (and no `unmapped`) remains is the AI asked once more.
- Duplicate ids → merged, higher percent kept.
- Only can't-feel-yet feelings (e.g. Bad 85%, Hunger 60%): the card shows the greyed bars and
  "Your words had feelings, but none a fly can feel yet, so nothing was sent to its brain." No
  simulation runs.
- Translator unavailable → keyword fallback as today; it produces feelings too.
- The Lab, settings and the brain model are unaffected.

## Testing

- `feelings` unit: boundaries 14 / 15 / 39 / 40 / 69 / 70; unknown ids dropped; duplicates merged;
  clamping; can't-feel-yet never sent; YAML with an unknown channel fails to load.
- Each AI translator with fake replies returns feelings; channels follow the table; an invented
  feeling is dropped; invalid twice → unmapped.
- Keywords produce the right feeling at 50%; chips at their level's representative percent.
- API: `feelings` present with the right `sends` text; the only-can't-feel case skips the
  simulation.
- Browser: bars in light and dark, 375 px width, greyed rows, settings Test result.

## Out of scope

Thai feeling labels, user-editable feelings, dopamine, the Lab (part 2).
