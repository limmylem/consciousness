"""Optional display adapter: syllable tokens -> human text. OFF by default.

**Enabling it breaks the born-from-scratch premise** for what a human sees on the dashboard.
It is a translation layer for people only. It must never be used for decisions or learning:
nothing in `brain/` imports it (a test enforces it; it lives in `dashboard/`), and its output goes only to the
dashboard.

The default implementation is a lookup over the human-written lexicon in `configs/lexicon.yaml`
(the caregiver's words). A pretrained model could implement the same `translate` interface, but
the project ships none and the runtime has no network access to fetch one.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from bridge.schema import load_schema

ROOT = Path(__file__).resolve().parent.parent
WARNING = "adapter ON: human-written glosses, not learned by MIND (breaks the born-from-scratch premise)"


class Adapter:
    def __init__(self, lexicon: str | Path = "configs/lexicon.yaml"):
        p = Path(lexicon)
        p = p if p.is_absolute() else ROOT / p
        self.words: dict[str, str] = yaml.safe_load(p.read_text())["words"]
        self.syllables: list[str] = load_schema()["syllables"]

    def syllables_of(self, tokens: list[int]) -> str:
        return "".join(self.syllables[t - 1] for t in tokens if 0 < t <= len(self.syllables))

    def translate(self, tokens: list[int]) -> str:
        """Greedy longest-match of known words over the syllable string; unknown syllables pass through."""
        s = self.syllables_of(tokens)
        out: list[str] = []
        i = 0
        while i < len(s):
            for n in (8, 6, 4, 2):
                w = s[i : i + n]
                if len(w) == n and w in self.words:
                    out.append(self.words[w])
                    i += n
                    break
            else:
                out.append(s[i : i + 2])
                i += 2
        return " ".join(out)
