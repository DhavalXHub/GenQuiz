"""
Regression tests for the restored Demo Dataset provider (`genquiz_dataset.csv`).

Verifies:
- Provider discovery reports `demo` available when `genquiz_dataset.csv` is loaded,
  and honestly `available: False` when the dataset is missing or empty.
- Demo generation works offline with zero LLM/API keys (never invokes `LLMService.generate_json`),
  independent of process cwd, returning valid MCQs conforming to the integration schema.
- Respects difficulty prioritization and strict MCQ filtering, honors requested counts,
  never fabricates filler questions when matching records are insufficient, and explains shortfalls.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app import integration_main as im
from backend.app.config import settings
from backend.app.services import quiz_service

TOKEN = "t" * 48
SAMPLE_PDF = Path(__file__).resolve().parents[2] / "sample_documents" / "attention_and_transformers.pdf"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _reset_dm(monkeypatch):
    monkeypatch.setenv("GENQUIZ_SERVICE_TOKEN", TOKEN)
    monkeypatch.setattr(quiz_service, "_DATASET_MANAGER", None)
    yield
    monkeypatch.setattr(quiz_service, "_DATASET_MANAGER", None)


async def test_demo_provider_discovery_reflects_dataset_presence(tmp_path, monkeypatch):
    async with AsyncClient(transport=ASGITransport(app=im.app), base_url="http://test") as client:
        # Present on package root (even when cwd is elsewhere) -> available True
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(settings, "project_root", PROJECT_ROOT)
        r_ok = await client.get("/api/integration/providers", headers={"X-Service-Token": TOKEN})
        assert r_ok.status_code == 200
        assert r_ok.json()["providers"]["demo"]["available"] is True

        # Missing CSV -> available False (never advertises a broken demo option)
        monkeypatch.setattr(quiz_service, "_DATASET_MANAGER", None)
        monkeypatch.setattr(settings, "project_root", tmp_path)
        r_miss = await client.get("/api/integration/providers", headers={"X-Service-Token": TOKEN})
        assert r_miss.status_code == 200
        assert r_miss.json()["providers"]["demo"]["available"] is False


async def test_demo_generation_offline_no_keys_from_unrelated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "project_root", PROJECT_ROOT)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    async with AsyncClient(transport=ASGITransport(app=im.app), base_url="http://test") as client:
        with SAMPLE_PDF.open("rb") as fh:
            up = await client.post(
                "/api/documents/upload",
                headers={"X-Service-Token": TOKEN},
                files={"file": ("notes.pdf", fh, "application/pdf")},
            )
        assert up.status_code in (200, 201), up.text
        doc_id = up.json()["document_id"]

        with patch("llm_service.LLMService.generate_json", side_effect=AssertionError("Demo must not call LLM")):
            gen = await client.post(
                "/api/quizzes/generate",
                headers={"X-Service-Token": TOKEN},
                json={
                    "document_id": doc_id,
                    "question_count": 5,
                    "difficulty": "medium",
                    "question_types": ["MCQ"],
                    "provider": "demo",
                },
            )
            assert gen.status_code in (200, 201), gen.text
            data = gen.json()
            assert data["provider"] == "demo"
            assert data["is_demo_mode"] is True
            assert len(data["questions"]) == 5
            for q in data["questions"]:
                assert q["question_type"] == "MCQ"
                assert set(q["options"].keys()) == {"A", "B", "C", "D"}
                assert q["correct_answer"] in {"A", "B", "C", "D"}

            # Batch continuation excludes already-delivered questions cleanly without duplicates.
            cont = await client.post(
                f"/api/quizzes/{data['quiz_id']}/continue",
                headers={"X-Service-Token": TOKEN},
                json={"additional_count": 3},
            )
            assert cont.status_code == 200, cont.text
            cont_data = cont.json()
            texts = [q["question"] for q in cont_data["questions"]]
            assert len(texts) == 8
            assert len(set(texts)) == 8


async def test_demo_respects_topic_difficulty_and_partial_shortfall(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "project_root", PROJECT_ROOT)
    async with AsyncClient(transport=ASGITransport(app=im.app), base_url="http://test") as client:
        with SAMPLE_PDF.open("rb") as fh:
            doc_id = (
                await client.post(
                    "/api/documents/upload",
                    headers={"X-Service-Token": TOKEN},
                    files={"file": ("notes.pdf", fh, "application/pdf")},
                )
            ).json()["document_id"]

        # "Prompt engineering" only has 3 MCQs in genquiz_dataset.csv -> asking for 5 must return 3 honestly.
        res = await client.post(
            "/api/quizzes/generate",
            headers={"X-Service-Token": TOKEN},
            json={
                "document_id": doc_id,
                "topic": "Prompt engineering",
                "question_count": 5,
                "difficulty": "medium",
                "question_types": ["MCQ"],
                "provider": "demo",
            },
        )
        assert res.status_code in (200, 201), res.text
        body = res.json()
        assert body["is_demo_mode"] is True
        assert body["delivery_status"] == "partial"
        assert len(body["questions"]) == 3
        assert body["remaining_count"] == 2
        assert any("insufficient matching" in n.lower() for n in body["validation_notes"])

        # General topic with Easy difficulty picks all 8 Easy MCQs before relaxing difficulty.
        res_easy = await client.post(
            "/api/quizzes/generate",
            headers={"X-Service-Token": TOKEN},
            json={
                "document_id": doc_id,
                "question_count": 10,
                "difficulty": "easy",
                "question_types": ["MCQ"],
                "provider": "demo",
            },
        )
        assert res_easy.status_code in (200, 201), res_easy.text
        easy_body = res_easy.json()
        assert len(easy_body["questions"]) == 10
        assert sum(1 for q in easy_body["questions"] if q["difficulty"] == "Easy") == 8
        assert any("matched easy" in n.lower() for n in easy_body["validation_notes"])
