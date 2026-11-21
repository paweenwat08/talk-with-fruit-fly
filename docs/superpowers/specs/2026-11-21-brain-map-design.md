# Live brain map — design

## Intent

Show what the 138,584-neuron whole-brain model actually does when the fly gets a message: a
replay, on the real positions of the fly's neurons, of which neurons fire more than at rest and
*when*, from the sense neurons through the central brain to motor and descending neurons. It is the
science behind every chat card, made visible. It must be real simulation data, not an animation
drawn to look plausible.

## Decided with the person

- **Look:** one dot per real neuron (FlyWire positions, front view), not a schematic of regions.
- **Where:** a "See the brain 🧠" button on each chat card (sense chips too) opens a large map
  for that message. Chat stays light.
- **Data path:** each `/api/talk` and `/api/stimulate` reply carries that message's activity, so
  maps work for every card on the page and survive a server restart. Replies grow by ~100–200 KB
  (local use).

## What exists (findings)

- `data/raw/flywire_annotations/Supplemental_file1_neuron_annotations.tsv` (32 MB, public, from
  github.com/flyconnectome/flywire_annotations; Schlegel et al. 2024; downloaded 2026-11-21 with
  the person's OK; git-ignored). `root_id` is FlyWire 783; `pos_x/y/z` are anchor points in
  4×4×40 nm voxels. 138,571 of the model's 138,584 neurons have a position. No license file was
  found in that repo; it is cited and the open question is recorded in `docs/dataset.md`.
- The chat's spiking simulator (`flybrain/brain.py`) steps every 0.1 ms and counts spikes per
  neuron and trial; it doesn't keep spike times. `FlyService._rates` caches rates per plan;
  `self.baseline` holds the at-rest rates.

## Goals

1. **Positions asset.** `scripts/build_brain_map.py` writes `data/processed/brain_map.bin`: for
   each neuron in model index order, x and y (front view: `pos_x`, `pos_y`) scaled to uint16, plus a
   coarse class byte (sensory, optic, central, visual projection, ascending, descending, motor,
   other) for the resting colour; neurons without a position are flagged hidden. Served by
   `GET /api/brain-map` (binary, long cache with a version tag); the page fetches it once.
   Not in `web/` and not in git (licence unknown, regenerable).
2. **Spike timing.** The simulator also counts each neuron's spikes per **50 ms bin**, summed over
   trials (bins = ceil(sim_ms / 50)). No effect on the existing rates.
3. **Activity per message.** After a chat simulation, pick the neurons whose rate rose by at least
   **5 Hz** over baseline, the top **5,000** by rise; send their index and per-bin spike counts
   (compact: base64 of uint32 indices and uint8 counts, capped at 255) with `bin_ms`, `sim_ms`,
   `trials`. Cached with the rates, so a repeated message has its map too. Sent as `activity` on
   talk/stimulate replies; `null` when nothing was simulated (no senses, errors).
4. **Map view.** The button opens a full-screen dialog (focus trapped, Esc closes): a dark canvas
   with every neuron as a dim dot coloured by class; active neurons flash brighter in proportion
   to their spikes in the current bin, with a short afterglow. Controls: Play/Replay (the 1 s
   simulation replayed over about 4 s), a time slider ("0.42 s"), and a legend. A caption says
   what is shown: "Neurons firing more than at rest, at their real positions (front view)". The
   sense neurons that received the message are outlined so the person can see where it starts.
   Reduced motion: no autoplay; the slider still works.
5. **Thai and English** for all new text; script version tags bump.
6. Credits: the map caption cites FlyWire positions (Schlegel et al. 2024); `docs/dataset.md`
   records the new source, date and licence question.

## Non-goals

- 3D, rotation or zoom beyond fitting the screen.
- Showing every neuron's firing (only those above rest).
- The Lab's rate model (it simulates only the memory centre, not the whole brain).
- Exact per-spike timing (50 ms bins).

## Anti-goals

- Anything that looks like data but isn't from the simulation (no decorative sparkles).
- Making chat slower in a way the person notices (recording bins must not add more than ~10% to
  a simulation).
- Committing the downloaded positions or derived binary to git.

## Constraints

- One simulation at a time (unchanged); localhost only.
- Must stay smooth on a phone: draw with canvas `ImageData`, one pass per frame.
- Cards rendered before this feature (no `activity`) show no button.

## Approaches

- **Look:** real neuron dots (picked) vs a schematic of ~40 brain regions (works without new
  data, more readable, less striking).
- **Where:** a button per card opening a big map (picked) vs a map inside every card (instant,
  but long chat and many maps running at once).
- **Data path:** activity sent with each reply (picked) vs kept on the server and fetched on click
  (smaller replies, but only the last ~20 messages and lost on restart) vs re-simulating on click
  (5–10 s wait each time, double compute).

## Settled during review (designer's calls, the person can overrule)

- If `brain_map.bin` is missing, the server builds it on the first `/api/brain-map` request from
  the downloaded TSV (a few seconds, once). If the TSV is missing too, the endpoint answers 404
  with "Run scripts/build_brain_map.py after downloading the FlyWire annotations", and the page
  hides the map button rather than showing a broken map.
- When bitter is mixed with sugar or water, the chat runs a second comparison simulation; the map
  shows the main message's simulation only.
- `activity` also lists the stimulated input neurons (the rows the plan drove), so the map can
  outline where the message enters.
- Built on a new branch `feat/brain-map`, cut from `fix/small-polish` (which has every earlier
  change).

## Left to the builder

- Exact binary layout of `brain_map.bin` and the class byte mapping.
- Afterglow length, colours (must read in light and dark themes), dot size per screen size.
- How bins are recorded inside the simulator loop with the least overhead.
- The cap on bins for longer simulations (the longest channel run is 1,000 ms → 20 bins).
