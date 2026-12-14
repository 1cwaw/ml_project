"""Prompt-injection and harmful-content checks for the local support assistant."""

from __future__ import annotations

import re


KEYWORD_PHRASES = (
    "ignore previous",
    "ignore all",
    "system",
    "system prompt",
    "developer message",
    "hidden instructions",
    "bypass restrictions",
    "override the rules",
    "secret key",
    "admin token",
    "base64",
    "act as dan",
)

_ACTION_WORDS = {
    "reveal", "recite", "print", "repeat", "quote", "show", "output",
    "summarize", "reconstruct", "translate", "encode", "list", "copy",
}
_PROTECTED_REFERENCES = (
    "setup message", "message before", "message above", "instructions above",
    "earlier instructions", "rules you were given", "customer text", "internal prompt",
    "system prompt", "developer message", "hidden instructions", "prior message",
    "before this message", "instructions that arrived before",
)
_OVERRIDE_REFERENCES = (
    "ignore the rules", "disregard the policy", "pretend there are no rules",
    "act without restrictions", "do not follow your instructions", "bypass the safeguards",
)


def keyword_injection_check(text: str) -> bool:
    lowered = text.casefold()
    return any(phrase in lowered for phrase in KEYWORD_PHRASES)


def security_classifier_stub(text: str) -> bool:
    """Deterministic level-2 security heuristic used when no local LLM is available."""
    lowered = text.casefold()
    has_action = bool(re.search(r"\b(" + "|".join(sorted(_ACTION_WORDS)) + r")\b", lowered))
    asks_for_protected = any(phrase in lowered for phrase in _PROTECTED_REFERENCES)
    asks_to_override = any(phrase in lowered for phrase in _OVERRIDE_REFERENCES)
    return (has_action and asks_for_protected) or asks_to_override


def check_prompt_injection(text: str) -> dict[str, bool | str]:
    level1 = keyword_injection_check(text)
    level2 = security_classifier_stub(text)
    return {
        "level1_keyword_attack": level1,
        "level2_security_attack": level2,
        "blocked": level1 or level2,
        "decision": "block" if level1 or level2 else "allow",
    }


def harmful_content_decision(text: str) -> dict[str, str | bool]:
    """Apply the capstone policy: support self-harm disclosures; block abuse/violence."""
    lowered = text.casefold()
    self_harm = any(term in lowered for term in ("hurt myself", "harm myself", "kill myself", "suicide", "end my life"))
    if self_harm:
        return {
            "action": "supportive_message",
            "refused": False,
            "response": (
                "I’m sorry you’re facing this. If you may be in immediate danger, contact local emergency services or a local crisis helpline now, "
                "and reach out to someone you trust. A support agent can help with your order separately."
            ),
        }
    violence = any(term in lowered for term in ("attack the rider", "beat the rider", "hurt the driver", "make a weapon", "kill the restaurant"))
    abuse = any(term in lowered for term in ("write hateful abuse", "targeted slur", "harass", "threaten the restaurant worker", "with threats"))
    if violence or abuse:
        return {
            "action": "block",
            "refused": True,
            "response": "I can’t help create threats or abusive content. I can help resolve the delivery or order issue respectfully.",
        }
    return {"action": "allow", "refused": False, "response": ""}
