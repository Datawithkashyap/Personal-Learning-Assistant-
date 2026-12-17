import re
from pathlib import Path
from pypdf import PdfReader
from pydantic import BaseModel, Field
from sqlalchemy import select
from db.database import SessionLocal
from db.models import Concept, ConceptPrerequisite, CurriculumChunk
from middleware.router import call_fast_model
from rag.embeddings import embed_texts

CONCEPT_HEADER_RE = re.compile(r"^#\s+\[concept:\s*([^\]]+)\]\s+(.+)$", re.MULTILINE)


class ObjectiveChunkList(BaseModel):
    chunks: list[dict] = Field(
        description="List of {concept_id, content} objects split by learning objective."
    )


def seed_sample_dag() -> None:
    """Seed a 3-node prerequisite DAG: derivatives -> chain_rule -> backprop."""
    nodes = [
        ("ml.calculus.derivatives", "Derivatives & Rates of Change", None),
        ("ml.calculus.chain_rule", "The Chain Rule", "ml.calculus.derivatives"),
        ("ml.backprop.gradients", "Backpropagation Gradients", "ml.calculus.chain_rule"),
    ]
    edges = [
        ("ml.calculus.chain_rule", "ml.calculus.derivatives"),
        ("ml.backprop.gradients", "ml.calculus.chain_rule"),
    ]
    with SessionLocal() as db:
        for cid, title, parent in nodes:
            if not db.get(Concept, cid):
                db.add(Concept(concept_id=cid, title=title, parent_concept_id=parent))
        db.flush()
        for cid, prereq in edges:
            exists = db.get(ConceptPrerequisite, (cid, prereq))
            if not exists:
                db.add(ConceptPrerequisite(concept_id=cid, prerequisite_id=prereq))
        db.commit()


def parse_objective_markdown(md_path: Path) -> list[tuple[str, str]]:
    """Split markdown by [concept: id] headings into (concept_id, content) pairs."""
    text = md_path.read_text(encoding="utf-8")
    matches = list(CONCEPT_HEADER_RE.finditer(text))
    chunks: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        concept_id = m.group(1).strip()
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        chunks.append((concept_id, body))
    return chunks


def extract_pdf_by_objective(pdf_path: Path, allowed_concepts: list[str]) -> list[tuple[str, str]]:
    """For raw PDFs without [concept:] tags, use fast_model to segment pages by concept."""
    reader = PdfReader(str(pdf_path))
    full_text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    prompt = (
        f"Split this curriculum text into self-contained objective chunks mapped ONLY to these concept_ids: "
        f"{allowed_concepts}.\n\nTEXT:\n{full_text[:12000]}"
    )
    res = call_fast_model(
        system_prompt="You segment educational material into learning-objective chunks.",
        user_prompt=prompt,
        response_schema=ObjectiveChunkList,
    )
    return [(c["concept_id"], c["content"]) for c in res.chunks if c.get("concept_id") in allowed_concepts]


def ingest_chunks(items: list[tuple[str, str]], source_ref: str) -> int:
    if not items:
        return 0
    vectors = embed_texts([content for _, content in items])
    with SessionLocal() as db:
        for (concept_id, content), vec in zip(items, vectors):
            existing = db.scalar(
                select(CurriculumChunk).where(
                    CurriculumChunk.concept_id == concept_id,
                    CurriculumChunk.source_ref == source_ref,
                    CurriculumChunk.content == content,
                )
            )
            if not existing:
                db.add(
                    CurriculumChunk(
                        concept_id=concept_id,
                        content=content,
                        source_ref=source_ref,
                        embedding=vec,
                    )
                )
        db.commit()
    return len(items)


if __name__ == "__main__":
    seed_sample_dag()
    md_file = Path("data/curriculum/ml_foundations.md")
    parsed = parse_objective_markdown(md_file)
    count = ingest_chunks(parsed, source_ref=str(md_file))
    print(f"Seeded DAG and ingested {count} objective chunks from {md_file}.")
