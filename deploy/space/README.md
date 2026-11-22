---
title: Talk with a fruit fly
emoji: 🪰
colorFrom: purple
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: cc-by-nc-4.0
short_description: Chat with a fly brain wired from the real FlyWire connectome
---

# Talk with a fruit fly 🪰

Type a message in English or Thai. An AI turns it into what a fly can sense (sugar, water, bitter,
a touch on the antenna, a shadow coming closer), and a model wired like a real fruit fly's brain
(about 140,000 neurons, from the [FlyWire](https://flywire.ai) connectome) decides what the fly does.

This is a model of how the brain is wired, not a recording of a living fly. It can't understand
words; it only reacts to those five senses. Made with AI (Claude Code).

Code and full project: https://github.com/paweenwat08/talk-with-fruit-fly

**Data:** FlyWire FAFB v783 (Dorkenwald et al. 2024, *Nature*; Schlegel et al. 2024),
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use only. The brain
weights and neuron positions in `data/processed/` are derived from it and carry the same licence.
Code: MIT.
