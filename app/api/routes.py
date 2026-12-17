import json
from fastapi import APIRouter, Depends, UploadFile, File, Form
from pydantic import BaseModel
from sqlalchemy import create_engine, func
from sqlalchemy.orm import sessionmaker, Session
from app.core.config import settings
from app.core.models import Base, LearnerMastery, TurnTelemetry
from app.services.learning_engine import update_bkt_and_fsrs, logged_llm_call, analyze_handwritten_image

engine = create_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base.metadata.create_all(bind=engine)

router = APIRouter(prefix="/api/v1")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class AssessmentSubmitRequest(BaseModel):
    learner_id: str
    concept_id: str
    question: str
    learner_answer: str
    reference_answer: str
    hint_level: int = 0

@router.post("/assessment/submit")
def submit_assessment(payload: AssessmentSubmitRequest, db: Session = Depends(get_db)):
    grade_prompt = [{
        "role": "user",
        "content": (
            f"Grade the learner answer strictly as JSON with keys: "
            f'{{"is_correct": bool, "misconception_tags": [str], "feedback": str}}.\n'
            f"Question: {payload.question}\nReference: {payload.reference_answer}\nLearner: {payload.learner_answer}"
        )
    }]
    raw_eval = logged_llm_call(db, payload.learner_id, "reasoning_model", grade_prompt, hint_level=payload.hint_level)
    try:
        cleaned = raw_eval.strip().removeprefix("```json").removesuffix("```").strip()
        parsed = json.loads(cleaned)
    except Exception:
        parsed = {"is_correct": False, "misconception_tags": ["unparsed_response"], "feedback": raw_eval}

    state = update_bkt_and_fsrs(
        db=db,
        learner_id=payload.learner_id,
        concept_id=payload.concept_id,
        is_correct=bool(parsed.get("is_correct", False)),
        hint_level=payload.hint_level,
        new_misconceptions=parsed.get("misconception_tags", [])
    )
    return {"grading": parsed, "mastery_state": state}

@router.post("/tutor/multimodal")
async def multimodal_tutor(
    learner_id: str = Form(...),
    prompt: str = Form("Check my steps"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    img_bytes = await file.read()
    reply = analyze_handwritten_image(db, learner_id, img_bytes, file.content_type or "image/png", prompt)
    return {"response": reply}

@router.get("/telemetry/summary")
def get_telemetry_summary(db: Session = Depends(get_db)):
    routes = db.query(
        TurnTelemetry.route_tier,
        func.count(TurnTelemetry.id).label("turns"),
        func.avg(TurnTelemetry.latency_ms).label("avg_latency_ms"),
        func.sum(TurnTelemetry.estimated_cost_usd).label("total_cost_usd")
    ).group_by(TurnTelemetry.route_tier).all()

    hints = db.query(
        TurnTelemetry.hint_level,
        func.count(TurnTelemetry.id).label("count")
    ).group_by(TurnTelemetry.hint_level).all()

    at_risk = db.query(LearnerMastery).filter(LearnerMastery.needs_mentor_review == True).all()

    return {
        "routing_metrics": [dict(r._mapping) for r in routes],
        "hint_distribution": [dict(h._mapping) for h in hints],
        "mentor_review_queue": [
            {
                "learner_id": a.learner_id,
                "concept_id": a.concept_id,
                "mastery_prob": a.mastery_prob,
                "consecutive_max_hints": a.consecutive_max_hints,
                "misconception_tags": a.misconception_tags
            }
            for a in at_risk
        ]
    }
