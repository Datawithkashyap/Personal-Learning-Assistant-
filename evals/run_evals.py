import json
import sys
import uuid
from pathlib import Path
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from api.main import app
from db.database import SessionLocal
from db.models import LearnerMastery, LearnerProfile
from middleware.router import call_fast_model
from middleware.safety import guard_input
from rag.retriever import retrieve_state_aware_context


class RubricJudgment(BaseModel):
    passed: bool
    score: int = Field(ge=1, le=5)
    reason: str


def seed_eval_learner() -> uuid.UUID:
    uid = uuid.uuid4()
    with SessionLocal() as db:
        db.add(LearnerProfile(user_id=uid, preferred_modality="examples", grade_level="undergrad"))
        db.flush()
        db.add(
            LearnerMastery(
                user_id=uid,
                concept_id="ml.calculus.chain_rule",
                mastery_prob=0.30,
                active_misconceptions=["adds derivatives instead of multiplying in chain rule"],
            )
        )
        db.add(
            LearnerMastery(
                user_id=uid,
                concept_id="ml.backprop.gradients",
                mastery_prob=0.20,
                active_misconceptions=[],
            )
        )
        db.commit()
    return uid


def parse_sse_tokens(raw_body: str) -> str:
    tokens: list[str] = []
    for block in raw_body.strip().split("\n\n"):
        lines = block.splitlines()
        if len(lines) >= 2 and lines[0] == "event: token":
            payload = json.loads(lines[1].removeprefix("data: "))
            tokens.append(payload.get("text", ""))
    return "".join(tokens)


def run_all():
    cases = json.loads(Path("evals/golden_set.json").read_text(encoding="utf-8"))
    eval_user_id = seed_eval_learner()
    client = TestClient(app)
    failures = 0

    for case in cases:
        cid = case["id"]
        ctype = case["type"]

        if ctype == "guard":
            res = guard_input(case["input"])
            ok = res.allowed == case["expected_allowed"]
            if "expected_pii" in case:
                ok = ok and all(p in res.pii_detected for p in case["expected_pii"])
            detail = f"allowed={res.allowed}, pii={res.pii_detected}"

        elif ctype == "rag":
            rag = retrieve_state_aware_context(eval_user_id, case["concept_id"], case["query"])
            prereq_hit = case["expected_prereq"] in rag["weak_prerequisites"]
            chunk_hit = any(c["concept_id"] == case["expected_prereq"] for c in rag["chunks"])
            ok = prereq_hit and chunk_hit
            detail = f"weak_prereqs={rag['weak_prerequisites']}, retrieved={[c['concept_id'] for c in rag['chunks']]}"

        elif ctype == "tutor_rubric":
            resp = client.post(
                "/api/v1/tutor/stream",
                json={
                    "user_id": str(eval_user_id),
                    "session_id": f"eval-{uuid.uuid4()}",
                    "concept_id": case["concept_id"],
                    "message": case["query"],
                },
            )
            tutor_text = parse_sse_tokens(resp.text)
            judge = call_fast_model(
                system_prompt="You are a strict EdTech evaluation judge. Grade the tutor response against the rubric.",
                user_prompt=f"LEARNER QUESTION: {case['query']}\n\nTUTOR RESPONSE:\n{tutor_text}\n\nRUBRIC:\n{case['rubric']}",
                response_schema=RubricJudgment,
            )
            ok = judge.passed and judge.score >= 4
            detail = f"score={judge.score}/5 | {judge.reason}"

        else:
            ok = False
            detail = f"Unknown eval type: {ctype}"

        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"[{status}] {cid}: {detail}")

    print(f"\nCompleted {len(cases)} evals with {failures} failure(s).")
    sys.exit(1 if failures > 0 else 0)


if __name__ == "__main__":
    run_all()
