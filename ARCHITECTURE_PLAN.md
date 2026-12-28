# Random Story Production Architecture

The project creates original, fictional Roblox-inspired Shorts. Each cycle picks
an unused story seed, writes three spoken lines, generates one Agnes video, then
validates metadata and schedules through the shared publishing coordinator.

## Story pipeline

1. `story_seed_selector.py` chooses a fresh fictional seed from its local story bank
   and skips recently used seeds.
2. `orchestrator.py` asks the model for a strange world rule, escalating
   complication, and visual payoff. It enforces exactly 19, 20, and 20 words in
   the three lines, targeting 59 words over 12 seconds (about 4.9 words/second).
3. Agnes generates the original blocky scene and native audio. The audio prompt
   asks for the exact narration, game effects, ambience, and one continuous
   original instrumental background bed at a consistent low level.
4. The renderer preserves Agnes audio. Publishing keeps its existing artifact,
   metadata, duplicate, and scheduling safeguards.

## Learning and safety

The project may compare actual YouTube analytics across similar videos. Story
seeds are fiction prompts from the local seed bank. Their history is stored in
`learning/topics_used.json`. Secrets,
rendered videos, and private publishing state remain local and ignored by Git.
