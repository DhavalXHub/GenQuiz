"""
seed_academy.py — Curriculum & Question Bank Seeder for GenQuiz Academy.

Populates:
- 4 Subjects: Generative AI, Edge Computing, Computer Vision, Big Data Analytics
- 5 Units per subject (20 units total)
- 2 Topics per unit (40 topics total) with in-depth learn markdown and objectives
- 2 Subtopics per topic (80 subtopics total)
- High-quality, curated technical question bank across MCQ, True/False, and Short Answer
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, Dict, List

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.database import AsyncSessionLocal, create_tables
from backend.app.models import (
    AcademySubject,
    AcademyUnit,
    AcademyTopic,
    AcademySubtopic,
    AcademyQuestion,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Subject Specifications
# ---------------------------------------------------------------------------
SUBJECTS = [
    {
        "id": "genai",
        "name": "Generative AI",
        "code": "CS-GAI-701",
        "description": "Foundations of language modelling, Transformers, attention mechanisms, fine-tuning (LoRA/QLoRA), RAG architectures, latent diffusion, and autonomous agents.",
        "icon": "Sparkles",
        "order_idx": 1,
    },
    {
        "id": "edge",
        "name": "Edge Computing",
        "code": "CS-EDG-604",
        "description": "Distributed edge-fog-cloud architectures, IoT communication protocols (MQTT, CoAP), edge silicon (Coral TPU, Jetson), embedded AI model compression, and zero-trust security.",
        "icon": "Cpu",
        "order_idx": 2,
    },
    {
        "id": "cv",
        "name": "Computer Vision",
        "code": "CS-CV-602",
        "description": "Digital image processing, spatial filtering, invariant feature descriptors (SIFT, ORB), deep CNN architectures (ResNet, MobileNet), object detection (YOLO, Faster R-CNN), and Vision Transformers.",
        "icon": "Eye",
        "order_idx": 3,
    },
    {
        "id": "bigdata",
        "name": "Big Data Analytics",
        "code": "CS-BDA-608",
        "description": "Distributed storage (HDFS), distributed computing (MapReduce, YARN), Apache Spark RDDs & DataFrames, streaming ingestion (Kafka), NoSQL databases, and modern Lakehouse table formats.",
        "icon": "Database",
        "order_idx": 4,
    },
]

# ---------------------------------------------------------------------------
# Curriculum Data Definition
# ---------------------------------------------------------------------------
# Each subject contains 5 units, each unit has 2 topics, each topic has 2 subtopics.
from .curriculum_data import CURRICULUM_DATA, QUESTION_BANK_SEEDS


async def seed_curriculum_and_questions(db: AsyncSession, force_reseed: bool = False) -> Dict[str, int]:
    """
    Seeds subjects, units, topics, subtopics, and curated question bank into the database.
    """
    logger.info("Checking existing Academy records...")

    # Check if subjects already seeded
    res = await db.execute(select(func.count(AcademySubject.id)))
    subject_count = res.scalar() or 0

    if subject_count > 0 and not force_reseed:
        res_q = await db.execute(select(func.count(AcademyQuestion.id)))
        question_count = res_q.scalar() or 0
        logger.info(f"Academy already seeded with {subject_count} subjects and {question_count} questions. Skipping re-seed.")
        return {"subjects": subject_count, "questions": question_count}

    if force_reseed and subject_count > 0:
        logger.info("Force reseed enabled — cleaning existing academy records...")
        await db.execute(AcademyQuestion.__table__.delete())
        await db.execute(AcademySubtopic.__table__.delete())
        await db.execute(AcademyTopic.__table__.delete())
        await db.execute(AcademyUnit.__table__.delete())
        await db.execute(AcademySubject.__table__.delete())
        await db.commit()

    # 1. Insert Subjects
    for s_data in SUBJECTS:
        subject = AcademySubject(
            id=s_data["id"],
            name=s_data["name"],
            code=s_data["code"],
            description=s_data["description"],
            icon=s_data["icon"],
            order_idx=s_data["order_idx"],
        )
        db.add(subject)

    await db.flush()

    # 2. Insert Units, Topics, Subtopics
    unit_count = 0
    topic_count = 0
    subtopic_count = 0

    for subject_id, units in CURRICULUM_DATA.items():
        for u_idx, u_data in enumerate(units, start=1):
            unit_id = f"{subject_id}_u{u_idx}"
            unit = AcademyUnit(
                id=unit_id,
                subject_id=subject_id,
                unit_number=u_data["unit_number"],
                title=u_data["title"],
                description=u_data["description"],
                order_idx=u_idx,
            )
            db.add(unit)
            unit_count += 1
            await db.flush()

            for t_idx, t_data in enumerate(u_data["topics"], start=1):
                topic_id = f"{subject_id}_t{u_idx}_{t_idx}"
                topic = AcademyTopic(
                    id=topic_id,
                    unit_id=unit_id,
                    topic_number=t_data["topic_number"],
                    title=t_data["title"],
                    description=t_data["description"],
                    learning_objectives_json=json.dumps(t_data.get("learning_objectives", [])),
                    key_takeaways_json=json.dumps(t_data.get("key_takeaways", [])),
                    learn_content_markdown=t_data.get("learn_content_markdown", ""),
                    order_idx=t_idx,
                )
                db.add(topic)
                topic_count += 1
                await db.flush()

                for s_idx, s_data in enumerate(t_data["subtopics"], start=1):
                    subtopic_id = s_data["id"]
                    subtopic = AcademySubtopic(
                        id=subtopic_id,
                        topic_id=topic_id,
                        subtopic_number=s_data["subtopic_number"],
                        title=s_data["title"],
                        description=s_data["description"],
                        order_idx=s_idx,
                    )
                    db.add(subtopic)
                    subtopic_count += 1

    await db.flush()

    # 3. Insert Questions
    question_insert_count = 0
    for q_data in QUESTION_BANK_SEEDS:
        q_obj = AcademyQuestion(
            id=str(uuid.uuid4()),
            subtopic_id=q_data["subtopic_id"],
            topic_id=q_data["topic_id"],
            unit_id=q_data["unit_id"],
            subject_id=q_data["subject_id"],
            question_text=q_data["question_text"],
            question_type=q_data.get("question_type", "mcq"),
            options_json=json.dumps(q_data["options"]) if q_data.get("options") else None,
            correct_answer=q_data["correct_answer"],
            explanation=q_data["explanation"],
            distractor_explanations_json=json.dumps(q_data.get("distractor_explanations", {})) if q_data.get("distractor_explanations") else None,
            difficulty=q_data.get("difficulty", "Medium"),
            bloom_level=q_data.get("bloom_level", "Understand"),
            source_reference=q_data.get("source_reference", "GenQuiz Academic Master Reference"),
            tags_json=json.dumps(q_data.get("tags", [])),
        )
        db.add(q_obj)
        question_insert_count += 1

    await db.commit()
    logger.info(
        f"Seeding completed successfully: {len(SUBJECTS)} subjects, {unit_count} units, "
        f"{topic_count} topics, {subtopic_count} subtopics, {question_insert_count} questions."
    )
    return {
        "subjects": len(SUBJECTS),
        "units": unit_count,
        "topics": topic_count,
        "subtopics": subtopic_count,
        "questions": question_insert_count,
    }


async def main():
    await create_tables()
    async with AsyncSessionLocal() as session:
        res = await seed_curriculum_and_questions(session, force_reseed=True)
        print("Done:", res)


if __name__ == "__main__":
    asyncio.run(main())
