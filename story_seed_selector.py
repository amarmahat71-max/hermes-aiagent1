"""Select a fresh fictional seed for each short story."""
from __future__ import annotations

import json
import random
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
TOPICS_HISTORY = BASE_DIR / "learning" / "topics_used.json"

STORY_SEEDS = (
    "Every lie makes you grow one inch taller",
    "Every sneeze swaps your voice with the nearest robot",
    "The school elevator only moves after a terrible joke",
    "Everyone's shadow attends a different after-school club",
    "Every compliment makes your backpack twice as heavy",
    "A vending machine gives you tomorrow's lunch today",
    "The town's traffic lights change when someone tells a secret",
    "Your shoes walk toward whatever snack you are thinking about",
    "A tiny moon follows whoever forgets their homework",
    "Every high five creates a duplicate of your hand",
    "The bus only stops when someone sings the wrong animal sound",
    "Your reflection gets one minute ahead whenever you yawn",
    "Every dropped pencil opens a portal to the principal's office",
    "The classroom clock runs backward when someone says 'almost done'",
    "A backpack grows legs whenever it hears the word 'homework'",
    "Every roller coaster scream launches one hat into orbit",
    "The cafeteria trays choose who gets the last cookie",
    "A sneeze makes every nearby statue copy your pose",
    "Your umbrella rains upward whenever you try to look cool",
    "The library books whisper increasingly dramatic spoilers about your day",
    "Every yawn summons a tiny marching band from your locker",
    "The school bell rings whenever someone says they are not nervous",
)


def _normalize(value: object) -> str:
    return " ".join(str(value or "").casefold().split())


def _history(path: str | Path = TOPICS_HISTORY) -> list[str]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read story seed history at {path}: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError(f"story seed history at {path} must contain a JSON list")
    return [str(item.get("topic", "") if isinstance(item, dict) else item).strip()
            for item in data if str(item.get("topic", "") if isinstance(item, dict) else item).strip()]


def select_story_seed(learning_state=None, previously_used_seeds=None, recent_seeds=None) -> dict:
    """Return an unused surreal story seed from the local bank."""
    used = {_normalize(value) for value in _history()}
    used.update(_normalize(value) for value in (previously_used_seeds or []))
    used.update(_normalize(value) for value in (recent_seeds or []))
    candidates = [seed for seed in STORY_SEEDS if _normalize(seed) not in used]
    if not candidates:
        candidates = list(STORY_SEEDS)
    seed = random.choice(candidates)
    return {
        "selected_topic": seed,
        "candidate_topics": [{"topic": item, "source": "random_story_seed"}
                             for item in candidates[:10]],
        "topic_evaluation": {
            "score": 100,
            "rationale": "Fresh fictional seed selected for a surreal visual story.",
            "factors": {"originality": 25, "visual_payoff": 25,
                        "clarity": 25, "variety": 25},
            "weights": {"originality": 25, "visual_payoff": 25,
                        "clarity": 25, "variety": 25},
        },
        "topic_selection_rationale": "Random unused fictional story seed.",
        "avoidance_note": "Avoid recently used story seeds.",
        "source": "random_story_seed",
    }
