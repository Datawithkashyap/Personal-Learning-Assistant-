from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, Boolean, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class LearnerMastery(Base):
    __tablename__ = "learner_mastery"
    id = Column(Integer, primary_key=True, index=True)
    learner_id = Column(String, index=True, nullable=False)
    concept_id = Column(String, index=True, nullable=False)
    mastery_prob = Column(Float, default=0.25)
    misconception_tags = Column(JSON, default=list)
    fsrs_card_json = Column(JSON, default=dict)
    next_review_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    consecutive_max_hints = Column(Integer, default=0)
    needs_mentor_review = Column(Boolean, default=False)
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

class TurnTelemetry(Base):
    __tablename__ = "turn_telemetry"
    id = Column(Integer, primary_key=True, index=True)
    learner_id = Column(String, index=True)
    route_tier = Column(String)       # "fast_model" vs "reasoning_model" vs "vision"
    model_name = Column(String)
    latency_ms = Column(Float)
    prompt_tokens = Column(Integer, default=0)
    completion_tokens = Column(Integer, default=0)
    estimated_cost_usd = Column(Float, default=0.0)
    hint_level = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
