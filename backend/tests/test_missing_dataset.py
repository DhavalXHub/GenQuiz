"""
Regression tests for missing optional seed dataset (`genquiz_dataset.csv`) in cloud deploys.

Covers:
  - Strict default preserved: DatasetManager(missing) raises FileNotFoundError.
  - Graceful optional mode: DatasetManager(missing, allow_missing=True) yields empty DataFrame & [].
  - Project-relative resolution (independent of process cwd) for DatasetManager() and get_dataset_manager().
  - QuizGenerator.build_system_prompt([]) omits dangling reference-examples block.
  - Live Groq quiz generation through backend.app.integration_main:app succeeds without genquiz_dataset.csv.
  - Demo mode returns HTTP 400 DEMO_DATASET_UNAVAILABLE instead of crashing when CSV is absent.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app import integration_main as im
from backend.app.config import settings
from backend.app.services import quiz_service
from dataset import DEFAULT_DATASET_PATH, DatasetManager
from llm_service import LLMService
from quiz_generator import QuizGenerator

TOKEN = "t" * 48
SAMPLE_PDF = Path(__file__).resolve().parents[2] / "sample_documents" / "attention_and_transformers.pdf"


def test_dataset_manager_strict_default_still_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        DatasetManager(str(tmp_path / "does_not_exist.csv"))


def test_dataset_manager_allow_missing_degrades_gracefully(tmp_path):
    dm = DatasetManager(str(tmp_path / "does_not_exist.csv"), allow_missing=True)
    assert dm.is_available is False
    assert dm.has_records is False
    assert dm.validation_report.get("missing_file") is True
    assert dm.get_few_shot_examples(target_topic="Transformers") == []
    assert dm.get_topic_matching_records("Transformers").empty
    assert dm.filter_records(topic="Transformers").empty


def test_dataset_manager_default_path_is_package_relative(tmp_path, monkeypatch):
    # Even when launched from an unrelated cwd (like /opt/render/...), default resolves next to dataset.py.
    monkeypatch.chdir(tmp_path)
    assert os.path.isabs(DEFAULT_DATASET_PATH)
    if os.path.exists(DEFAULT_DATASET_PATH):
        dm = DatasetManager()
        assert dm.is_available is True
        assert dm.has_records is True
        assert len(dm.get_few_shot_examples(limit=2)) == 2


def test_get_dataset_manager_succeeds_when_csv_absent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "project_root", tmp_path)
    monkeypatch.setattr(quiz_service, "_DATASET_MANAGER", None)
    dm = quiz_service.get_dataset_manager()
    assert dm.is_available is False
    assert dm.has_records is False
    assert Path(dm.csv_path) == tmp_path / "genquiz_dataset.csv"


def test_build_system_prompt_handles_empty_examples(tmp_path):
    dm = DatasetManager(str(tmp_path / "missing.csv"), allow_missing=True)
    gen = QuizGenerator(dm, LLMService(provider="groq"))
    empty_prompt = gen.build_system_prompt([])
    assert "REFERENCE EXAMPLES FROM GENQUIZ VERIFIED DATASET" not in empty_prompt
    assert "None supplied" in empty_prompt

    ex = {
        "question_id": "EX-1",
        "topic": "Attention",
        "question": "Why scale dot products?",
        "question_type": "MCQ",
        "options": {"A": "Speed", "B": "Stable gradients", "C": "Memory", "D": "Size"},
        "correct_answer": "B",
        "explanation": "Prevents softmax saturation.",
        "difficulty": "Medium",
    }
    full_prompt = gen.build_system_prompt([ex])
    assert "REFERENCE EXAMPLES FROM GENQUIZ VERIFIED DATASET" in full_prompt
    assert "DATASET IN-CONTEXT EXAMPLES" in full_prompt


async def test_integration_generate_succeeds_without_dataset_and_demo_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("GENQUIZ_SERVICE_TOKEN", TOKEN)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "project_root", tmp_path)
    monkeypatch.setattr(quiz_service, "_DATASET_MANAGER", None)

    fake_payload = {
        "title": "Transformers Quiz",
        "topic": "Attention",
        "difficulty": "Medium",
        "questions": [
            {
                "question_id": "Q1",
                "question": "What mechanism allows Transformers to weigh token relationships?",
                "question_type": "MCQ",
                "options": {
                    "A": "Self-attention",
                    "B": "Convolutional pooling",
                    "C": "Recurrent hidden states",
                    "D": "Decision trees",
                },
                "correct_answer": "A",
                "explanation": "Self-attention computes relevance scores across tokens.",
                "topic": "Self-attention",
                "difficulty": "Medium",
                "source_page": 1,
                "source_section": "Attention",
                "evidence": "Self-attention",
            }
        ],
    }

    async with AsyncClient(transport=ASGITransport(app=im.app), base_url="http://test") as client:
        with SAMPLE_PDF.open("rb") as fh:
            up = await client.post(
                "/api/documents/upload",
                headers={"X-Service-Token": TOKEN},
                files={"file": ("attention_and_transformers.pdf", fh, "application/pdf")},
            )
        assert up.status_code in (200, 201), up.text
        doc_id = up.json()["document_id"]

        with patch("llm_service.LLMService.generate_json", return_value=(fake_payload, None)), \
             patch("llm_service.LLMService.has_active_credentials", return_value=True):
            gen = await client.post(
                "/api/quizzes/generate",
                headers={"X-Service-Token": TOKEN},
                json={
                    "document_id": doc_id,
                    "question_count": 1,
                    "difficulty": "medium",
                    "question_types": ["MCQ"],
                    "provider": "groq",
                },
            )
        assert gen.status_code in (200, 201), gen.text
        body = gen.json()
        assert body["provider"] == "groq"
        assert body["dataset_example_ids"] == []
        assert len(body["questions"]) == 1

        demo = await client.post(
            "/api/quizzes/generate",
            headers={"X-Service-Token": TOKEN},
            json={
                "document_id": doc_id,
                "question_count": 1,
                "difficulty": "medium",
                "question_types": ["MCQ"],
                "provider": "demo",
            },
        )
        assert demo.status_code == 400, demo.text
        assert "DEMO_DATASET_UNAVAILABLE" in demo.json()["detail"]
