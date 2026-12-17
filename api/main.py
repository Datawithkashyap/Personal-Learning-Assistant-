import json
import os
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from litellm import acompletion
from pydantic import BaseModel
from sqlalchemy import text

from db.database import SessionLocal
from db.redis_state import (
    get_session_state,
    increment_hint_level,
    r as redis_client,
    save_session_state,
    check_rate_limit,
)
from middleware.router import REASONING_MODEL
from middleware.safety import guard_input
from rag.retriever import retrieve_state_aware_context

app = FastAPI(title="Personalized Learning Assistant API", version="1.0.0")


class TutorTurnRequest(BaseModel):
    user_id: uuid.UUID
    session_id: str
    concept_id: str
    message: str


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
def health_check():
    with SessionLocal() as db:
        db.execute(text("SELECT 1"))
    redis_ok = redis_client.ping()
    return {"status": "ok", "postgres": True, "redis": redis_ok}


@app.post("/api/v1/tutor/stream")
async def stream_tutor_turn(req: TutorTurnRequest):
    # 1. Rate limit check
    if not check_rate_limit(str(req.user_id), max_requests=30, window_seconds=60):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again shortly.")

    # 2. Presidio PII masking + prompt-injection guard
    guard = guard_input(req.message)
    if not guard.allowed:
        async def blocked_stream():
            yield sse_event(
                "blocked",
                {"reason": guard.block_reason, "pii_detected": guard.pii_detected},
            )
        return StreamingResponse(blocked_stream(), media_type="text/event-stream")

    # 3. Load session context & escalate hint_level (1 -> 2 -> 3)
    session_state = get_session_state(req.session_id)
    hint_level = increment_hint_level(req.session_id)

    # 4. State-aware RAG retrieval conditioned on mastery & weak prerequisites
    rag_ctx = retrieve_state_aware_context(
        user_id=req.user_id,
        target_concept_id=req.concept_id,
        user_query=guard.sanitized_text,
        top_k=3,
    )

    chunks_text = "\n\n".join(
        f"[{c['concept_id']} | {c['source_ref']}]\n{c['content']}"
        for c in rag_ctx["chunks"]
    )

    socratic_policy = {
        1: "Give a concise Socratic hint and ask 1 guiding question. Do NOT reveal the final answer.",
        2: "Give a partial worked step targeting the learner's misconception, then ask them to complete the next step.",
        3: "Provide a clear, complete explanation grounded in the retrieved curriculum chunks.",
    }[hint_level]

    system_prompt = (
        "You are an adaptive Socratic AI tutor.\n"
        f"Target Concept: {rag_ctx['target_concept']} (mastery={rag_ctx['target_mastery']:.2f})\n"
        f"Weak Prerequisites: {rag_ctx['weak_prerequisites']}\n"
        f"Active Misconceptions: {rag_ctx['active_misconceptions']}\n"
        f"Pedagogical Policy (Hint Level {hint_level}): {socratic_policy}\n\n"
        f"GROUNDED CURRICULUM:\n{chunks_text}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    for turn in session_state.get("turn_history", [])[-6:]:
        messages.append(turn)
    messages.append({"role": "user", "content": guard.sanitized_text})

    async def event_generator():
        yield sse_event(
            "metadata",
            {
                "hint_level": hint_level,
                "weak_prerequisites": rag_ctx["weak_prerequisites"],
                "pii_masked": guard.pii_detected,
                "sources": [c["source_ref"] for c in rag_ctx["chunks"]],
            },
        )

        full_reply = []
        stream = await acompletion(
            model=REASONING_MODEL,
            messages=messages,
            temperature=0.3,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                full_reply.append(delta)
                yield sse_event("token", {"text": delta})

        reply_text = "".join(full_reply)

        # Persist updated turn history in Redis (2h TTL)
        updated_state = get_session_state(req.session_id)
        history = updated_state.get("turn_history", [])
        history.append({"role": "user", "content": guard.sanitized_text})
        history.append({"role": "assistant", "content": reply_text})
        updated_state["turn_history"] = history[-12:]
        updated_state["active_concept_id"] = req.concept_id
        save_session_state(req.session_id, updated_state)

        yield sse_event("done", {"hint_level": hint_level, "chars": len(reply_text)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")
