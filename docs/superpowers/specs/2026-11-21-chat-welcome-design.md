# Chat welcome, fly reactions, simpler UI, new logo — design (short)

**Why.** First-time visitors land on an empty chat and a fly that only glows. They should get a
reaction in one click, see the fly *do* something, and understand how the site works without reading.

**Goals**
- Welcome card in the empty chat: an idle fly, "Say hi — try one of these:", starter buttons from
  each channel's `example` in `config/channels.yaml` (sent as typed messages, so feelings show),
  plus "Teach it a word →" to the Lab.
- Fly motion per behavior (CSS only): feeding = proboscis dabs in a loop; escape = wings buzz,
  body crouches and hops; feeding suppressed by bitter = the fly flinches back once; grooming
  unchanged. Every fly has a gentle idle (antenna twitch, slight bob).
- Simpler UI: the hero explains the site in 3 steps (You say something → it becomes a taste,
  touch, sound or shadow → a map of 138,584 real fly neurons decides what it does); the chips
  label says "Or give it a sense directly"; behavior rows show name + state only, the Hz numbers
  stay under Details; the "Stimulus" label reads "You sent a sense directly".
- New logo (nav on Chat and Lab, plus a favicon): a top-down fly with red eyes inside a speech bubble.

**Non-goals.** No backend or API changes, no new libraries, Lab layout unchanged (logo only).

**Anti-goals.** No claim that the fly understands words; reduced-motion users get no animation.

**Approaches.** CSS keyframes on the existing SVG parts (picked: no weight, already the pattern
used for grooming) vs. a JS animation library (extra dependency for no gain).
