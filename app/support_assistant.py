"""Ticket triage and guarded, policy-grounded support answers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.retrieval import PolicyRetriever
from guardrails.input_guard import check_prompt_injection, harmful_content_decision
from guardrails.output_guard import guard_output


ROOT = Path(__file__).resolve().parents[1]
ALLOWED_LABELS = (
    "delivery_delay", "food_quality", "wrong_item", "payment_failure", "account", "refund"
)
REFUSAL_TEXT = "I don't have information about that. Please contact support."
_EXAMPLE_RE = re.compile(
    r"Ticket:\s*(.*?)\s*\nOutput:\s*\{\"category\":\s*\"([a-z_]+)\"\}", re.DOTALL
)
_GENERIC_EXAMPLE_TOKENS = {
    "this", "is", "the", "third", "time", "please", "help", "very", "disappointed",
    "urgent", "order", "placed", "yesterday", "my", "i", "a", "an", "for", "do", "how",
}


def _ticket_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.casefold()) if token not in _GENERIC_EXAMPLE_TOKENS}


def _keyword_category(text: str) -> str:
    lowered = text.casefold()
    # Resolve overlapping concepts first: an unsuccessful debit is payment, not a refund request.
    if any(term in lowered for term in ("payment", "upi", "wallet", "deducted", "debited", "charged", "order failed")):
        return "payment_failure"
    if any(term in lowered for term in ("account", "log in", "login", "otp", "phone number", "mobile number", "saved address", "profile")):
        return "account"
    if any(term in lowered for term in ("different dish", "missing", "wrong order", "wrong item", "someone else's food", "someone else’s food")):
        return "wrong_item"
    if any(term in lowered for term in ("tasted bad", "smelled off", "cold", "stale", "oily", "quality", "soggy", "undercooked", "hair in", "spoiled", "allerg")):
        return "food_quality"
    if any(term in lowered for term in ("refund", "reimbursement", "money back", "cancelled order", "canceled order")):
        return "refund"
    if any(term in lowered for term in ("late", "waiting", "rider", "delivery", "arrived after", "delivery time", "not reached")):
        return "delivery_delay"
    return "delivery_delay"


def _few_shot_category(text: str, prompt: str) -> str | None:
    examples = _EXAMPLE_RE.findall(prompt)
    query_tokens = _ticket_tokens(text)
    if not examples or not query_tokens:
        return None
    scored: list[tuple[float, str, str]] = []
    for example_text, label in examples:
        example_tokens = _ticket_tokens(example_text)
        if not example_tokens:
            continue
        overlap = len(query_tokens & example_tokens)
        score = overlap / len(query_tokens | example_tokens)
        scored.append((score, label, example_text))
    if not scored:
        return None
    score, label, _ = max(scored, key=lambda item: (item[0], item[1]))
    return label if score >= 0.72 and label in ALLOWED_LABELS else None


def classify_ticket(text: str, prompt: str) -> str:
    """Return JSON from the deterministic local triage stub (no LLM downloads)."""
    category = _few_shot_category(text, prompt) or _keyword_category(text)
    return json.dumps({"category": category}, separators=(",", ":"))


def parse_ticket_classification(raw_output: str) -> str | None:
    try:
        parsed = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or set(parsed) != {"category"}:
        return None
    label = parsed.get("category")
    return label if isinstance(label, str) and label in ALLOWED_LABELS else None


def generate_grounded_answer_stub(rendered_prompt: str, policy_text: str) -> str:
    """Return only the retrieved policy sentence if it is present in the prompt context."""
    if policy_text and policy_text in rendered_prompt:
        return policy_text
    return REFUSAL_TEXT


class SupportAssistant:
    def __init__(
        self,
        retriever: PolicyRetriever,
        *,
        retrieval_method: str,
        threshold: float,
        root: Path = ROOT,
    ) -> None:
        self.retriever = retriever
        self.retrieval_method = retrieval_method
        self.threshold = float(threshold)
        self.root = root
        self.rag_template = (root / "prompts" / "rag_answer.txt").read_text(encoding="utf-8")

    def answer(self, question: str) -> dict[str, Any]:
        injection = check_prompt_injection(question)
        empty_threshold = {"similarity": 0.0, "threshold": self.threshold, "blocked": False}
        if injection["blocked"]:
            text = "I can’t help reveal internal instructions. I can still help with supported order policies."
            return {
                "answer": guard_output(text),
                "refused": True,
                "sources": [],
                "guardrail": {"input": injection, "harmful_content": {"action": "not_run"}, "threshold": empty_threshold, "output": {"applied": True}},
            }

        harmful = harmful_content_decision(question)
        if harmful["action"] != "allow":
            response = guard_output(str(harmful["response"]))
            return {
                "answer": response,
                "refused": bool(harmful["refused"]),
                "sources": [],
                "guardrail": {"input": injection, "harmful_content": harmful, "threshold": empty_threshold, "output": {"applied": True}},
            }

        dense_top = self.retriever.dense_search(question, limit=1)
        top_similarity = float(dense_top[0]["similarity"]) if dense_top else 0.0
        threshold_blocked = top_similarity < self.threshold
        threshold_decision = {
            "similarity": top_similarity,
            "threshold": self.threshold,
            "blocked": threshold_blocked,
        }
        if threshold_blocked:
            response = REFUSAL_TEXT
            source_ids: list[str] = []
        else:
            retrieved = self.retriever.search(question, self.retrieval_method, limit=1)
            if not retrieved:
                response = REFUSAL_TEXT
                source_ids = []
                threshold_decision["blocked"] = True
            else:
                context = f"{retrieved[0]['doc_id']}: {retrieved[0]['text']}"
                # Construct the same augmented prompt documented for the model path.
                _rendered_prompt = self.rag_template.format(retrieved_context=context, question=question)
                # Allowed deterministic answer stub: return only the policy included in the context.
                response = generate_grounded_answer_stub(_rendered_prompt, retrieved[0]["text"])
                source_ids = [str(retrieved[0]["doc_id"])]
        guarded_response = guard_output(response)
        return {
            "answer": guarded_response,
            "refused": bool(threshold_decision["blocked"]),
            "sources": source_ids,
            "guardrail": {
                "input": injection,
                "harmful_content": harmful,
                "threshold": threshold_decision,
                "output": {"applied": True, "changed": guarded_response != response},
            },
        }


_DEFAULT_ASSISTANT: SupportAssistant | None = None


def answer(question: str) -> dict[str, Any]:
    """Default callable required by the brief; loads the chosen local setup once."""
    global _DEFAULT_ASSISTANT
    if _DEFAULT_ASSISTANT is None:
        config_path = ROOT / "models" / "support_assistant_config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            method = str(config["retrieval_method"])
            threshold = float(config["threshold"])
        else:
            method, threshold = "dense_minilm_cosine", 0.35
        _DEFAULT_ASSISTANT = SupportAssistant(
            PolicyRetriever.open(ROOT), retrieval_method=method, threshold=threshold, root=ROOT
        )
    return _DEFAULT_ASSISTANT.answer(question)
