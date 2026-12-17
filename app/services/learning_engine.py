import time
import json
import base64
from datetime import datetime, timezone
from fsrs import Scheduler, Card, Rating
from litellm import completion, completion_cost
from sqlalchemy.orm import Session
from app.core.config import settings
from app.core.models import LearnerMastery, TurnTelemetry

scheduler = Scheduler()

def update_bkt_and_fsrs(
    db: Session,
    learner_id: str,
    concept_id: str,
    is_correct: bool,
    hint_level: int,
    new_misconceptions: list[str]
) -> dict:
    record = db.query(LearnerMastery).filter_by(learner_id=learner_id, concept_id=concept_id).first()
    if not record:
        record = LearnerMastery(
            learner_id=learner_id,
            concept_id=concept_id,
            mastery_prob=0.25,
            misconception_tags=[],
            fsrs_card_json=Card().to_dict(),
            consecutive_max_hints=0,
            needs_mentor_review=False
        )
        db.add(record)

    prev_p = record.mastery_prob
    p_transit, p_slip, p_guess = 0.15, 0.10, 0.20
    if is_correct:
        p_learned = (prev_p * (1 - p_slip)) / (prev_p * (1 - p_slip) + (1 - prev_p) * p_guess)
    else:
        p_learned = (prev_p * p_slip) / (prev_p * p_slip + (1 - prev_p) * (1 - p_guess))
    new_p = round(min(0.99, max(0.01, p_learned + (1 - p_learned) * p_transit)), 4)
    record.mastery_prob = new_p

    tags = set(record.misconception_tags or [])
    for tag in new_misconceptions:
        if tag:
            tags.add(tag)
    record.misconception_tags = list(tags)

    card = Card.from_dict(record.fsrs_card_json) if record.fsrs_card_json else Card()
    if not is_correct:
        rating = Rating.Again
    elif hint_level >= 2:
        rating = Rating.Hard
    elif hint_level == 1:
        rating = Rating.Good
    else:
        rating = Rating.Easy

    card, _ = scheduler.review_card(card, rating)
    record.fsrs_card_json = card.to_dict()
    record.next_review_at = card.due

    if hint_level >= 3:
        record.consecutive_max_hints = (record.consecutive_max_hints or 0) + 1
    elif is_correct and hint_level == 0:
        record.consecutive_max_hints = 0

    if record.consecutive_max_hints >= 2 and (new_p - prev_p) < 0.05:
        record.needs_mentor_review = True

    record.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(record)

    return {
        "learner_id": learner_id,
        "concept_id": concept_id,
        "mastery_prob": record.mastery_prob,
        "misconception_tags": record.misconception_tags,
        "next_review_at": record.next_review_at.isoformat(),
        "needs_mentor_review": record.needs_mentor_review
    }

def logged_llm_call(db: Session, learner_id: str, route_tier: str, messages: list, hint_level: int = 0) -> str:
    model = {
        "fast_model": settings.FAST_MODEL,
        "reasoning_model": settings.REASONING_MODEL,
        "vision": settings.VISION_MODEL
    }.get(route_tier, settings.FAST_MODEL)

    t0 = time.perf_counter()
    try:
        resp = completion(model=model, messages=messages, timeout=45)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        usage = getattr(resp, "usage", None)
        p_tok = getattr(usage, "prompt_tokens", 0) or 0
        c_tok = getattr(usage, "completion_tokens", 0) or 0
        try:
            cost = float(completion_cost(completion_response=resp))
        except Exception:
            cost = 0.0
        content = resp.choices[0].message.content
    except Exception as llm_err:
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        p_tok, c_tok, cost = 0, 0, 0.0
        content = json.dumps({
            "is_correct": False,
            "misconception_tags": ["llm_fallback_triggered"],
            "feedback": f"Model fallback active ({type(llm_err).__name__}): Review key concept boundaries."
        })

    log = TurnTelemetry(
        learner_id=learner_id,
        route_tier=route_tier,
        model_name=model,
        latency_ms=latency_ms,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        estimated_cost_usd=cost,
        hint_level=hint_level
    )
    db.add(log)
    db.commit()
    return content

def analyze_handwritten_image(db: Session, learner_id: str, image_bytes: bytes, mime_type: str, prompt: str) -> str:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Analyze this student's handwritten work, identify misconceptions, and respond with a Socratic hint and a Mermaid flowchart if helpful. Student note: {prompt}"},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}}
            ]
        }
    ]
    return logged_llm_call(db, learner_id, "vision", messages, hint_level=1)
