"""
Optional frontier-model baseline for the head-to-head comparison.

Runs the SAME extraction prompt through a hosted frontier model (Groq or Google
Gemini) so we can compare a locally fine-tuned 3B against prompting a much larger
model — on accuracy, latency, and cost. Entirely optional: if no API key is set,
the experiment runner skips this baseline and the core (local) results stand.

The point this baseline makes: a fine-tuned 3B that matches a frontier model on a
narrow task is far cheaper, lower-latency, and keeps data on-premise — exactly
what an Indonesian fintech with data-residency constraints wants.
"""
from __future__ import annotations

import os
import time

from src import config

# Rough public per-1M-token prices (USD) for the cost narrative
_PRICING = {
    "groq-llama": {"in": 0.59, "out": 0.79},     # Llama-3.3-70B on Groq
    "gemini-flash": {"in": 0.10, "out": 0.40},   # Gemini 2.0 Flash
}


def available() -> str | None:
    """Return the frontier backend we can use, or None."""
    if os.getenv("GROQ_API_KEY"):
        return "groq-llama"
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        return "gemini-flash"
    return None


def _call_groq(client, model_id, message):
    resp = client.chat.completions.create(
        model=model_id,
        messages=config.build_messages(message),
        temperature=0.0, max_tokens=200,
    )
    usage = resp.usage
    return resp.choices[0].message.content, usage.prompt_tokens, usage.completion_tokens


def run_frontier(messages: list[str], backend: str | None = None):
    """
    Returns (predictions, info) or (None, None) if unavailable.
    info: {backend, latency_ms_per_example, est_cost_per_1k_usd}
    """
    backend = backend or available()
    if backend is None:
        return None, None

    preds, in_tok, out_tok = [], 0, 0
    t0 = time.time()

    if backend == "groq-llama":
        from groq import Groq
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        model_id = config.FRONTIER_MODELS["groq-llama"]
        for m in messages:
            try:
                text, it, ot = _call_groq(client, model_id, m)
            except Exception:
                text, it, ot = "", 0, 0
            preds.append(text); in_tok += it; out_tok += ot

    elif backend == "gemini-flash":
        import google.generativeai as genai
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
        gm = genai.GenerativeModel(config.FRONTIER_MODELS["gemini-flash"])
        for m in messages:
            try:
                r = gm.generate_content(config.build_messages(m)[0]["content"])
                text = r.text
                in_tok += int(r.usage_metadata.prompt_token_count)
                out_tok += int(r.usage_metadata.candidates_token_count)
            except Exception:
                text = ""
            preds.append(text)

    elapsed = time.time() - t0
    price = _PRICING.get(backend, {"in": 0, "out": 0})
    n = max(len(messages), 1)
    cost_per_1k = (in_tok / 1e6 * price["in"] + out_tok / 1e6 * price["out"]) / n * 1000
    info = {
        "backend": backend,
        "latency_ms_per_example": round(elapsed / n * 1000, 1),
        "est_cost_per_1k_usd": round(cost_per_1k, 4),
    }
    return preds, info
