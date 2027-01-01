# Random Story Production Architecture

The project creates original, fictional Roblox-inspired Shorts. Each cycle picks
an unused story seed, writes three spoken lines, generates one Agnes video, then
validates metadata and schedules through the shared publishing coordinator.

## Story pipeline

1. `story_seed_selector.py` chooses a fresh fictional seed from its local story bank
   and skips recently used seeds.
2. `orchestrator.py` asks the model for a strange world rule, escalating
   complication, and visual payoff. It enforces exactly 14 words in each of
   three lines, targeting 42 words over 12 seconds (3.5 words/second).
3. Agnes generates the original blocky scene and native audio. The audio prompt
   asks for the exact narration, game effects, ambience, and one continuous
   original instrumental bed at a consistent low level, pulsing at about 105 BPM
   (two spoken words per beat) with one seven-beat phrase per 14-word line.
4. The renderer preserves Agnes audio. Publishing keeps its existing artifact,
   metadata, duplicate, and scheduling safeguards.

## Learning and safety

The project may compare actual YouTube analytics across similar videos. Story
seeds are fiction prompts from the local seed bank. Their history is stored in
`learning/topics_used.json`. Secrets,
rendered videos, and private publishing state remain local and ignored by Git.
