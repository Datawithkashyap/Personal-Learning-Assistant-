import uuid
from sqlalchemy import select
from db.database import SessionLocal
from db.models import ConceptPrerequisite, CurriculumChunk, LearnerMastery
from rag.embeddings import embed_query

PREREQ_MASTERY_THRESHOLD = 0.50


def retrieve_state_aware_context(
    user_id: uuid.UUID,
    target_concept_id: str,
    user_query: str,
    top_k: int = 3,
) -> dict:
    """Retrieve curriculum chunks conditioned on learner mastery, weak prerequisites, and misconceptions."""
    with SessionLocal() as db:
        # 1. Load target mastery & misconceptions
        target_state = db.get(LearnerMastery, (user_id, target_concept_id))
        mastery_prob = target_state.mastery_prob if target_state else 0.15
        misconceptions = target_state.active_misconceptions if target_state else []

        # 2. Check prerequisites in DAG and include weak ones (< 0.50 mastery)
        prereq_rows = db.scalars(
            select(ConceptPrerequisite.prerequisite_id).where(
                ConceptPrerequisite.concept_id == target_concept_id
            )
        ).all()

        weak_prereqs: list[str] = []
        for pid in prereq_rows:
            p_state = db.get(LearnerMastery, (user_id, pid))
            p_mastery = p_state.mastery_prob if p_state else 0.15
            if p_mastery < PREREQ_MASTERY_THRESHOLD:
                weak_prereqs.append(pid)

        concept_scope = [target_concept_id] + weak_prereqs

        # 3. Enrich query with active misconceptions before embedding
        enriched_query = user_query
        if misconceptions:
            enriched_query = f"{user_query} | Address misconceptions: {', '.join(misconceptions)}"

        query_vec = embed_query(enriched_query)

        # 4. HNSW cosine similarity search scoped to target + weak prerequisites
        distance_expr = CurriculumChunk.embedding.cosine_distance(query_vec)
        stmt = (
            select(CurriculumChunk, (1.0 - distance_expr).label("similarity"))
            .where(CurriculumChunk.concept_id.in_(concept_scope))
            .order_by(distance_expr)
            .limit(top_k)
        )
        rows = db.execute(stmt).all()

        return {
            "target_concept": target_concept_id,
            "target_mastery": mastery_prob,
            "weak_prerequisites": weak_prereqs,
            "active_misconceptions": misconceptions,
            "chunks": [
                {
                    "concept_id": chunk.concept_id,
                    "source_ref": chunk.source_ref,
                    "similarity": round(float(sim), 4),
                    "content": chunk.content,
                }
                for chunk, sim in rows
            ],
        }
