"""
export_utils.py - Comprehensive PDF & Word DOCX Assessment Report Generator.

Supports:
- PDF generation using ReportLab with custom 2-pass NumberedCanvas ("Page X of Y").
- Word (.docx) generation using python-docx with editorial typography and academic styling.
- Three specialized export modes:
    1. 'with_answers': Full assessment with questions, solutions, explanations, citations,
       and optional student performance evaluation results.
    2. 'questions_only': Printable student assessment worksheet with question numbering,
       MCQ checkboxes, True/False radio circles, and blank write-in areas for Short Answer.
       Contains NO answers, explanations, or score summaries.
    3. 'answer_key': Instructor grading key and solution rubric with a quick-reference
       structured summary table and detailed question-by-question rationales.
"""

from __future__ import annotations

import html
import io
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# ReportLab imports
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# python-docx imports
import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from quiz_generator import GeneratedQuestion, GeneratedQuiz


# ==============================================================================
# Helper Utilities
# ==============================================================================

def _clean_str(text: Any) -> str:
    """Escapes XML entities, normalizes unicode punctuation, and strips trailing whitespace for safe ReportLab markup."""
    if text is None:
        return ""
    val = str(text).strip()
    # Normalize unicode punctuation for ReportLab core fonts
    val = (
        val.replace("\u2011", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "--")
        .replace("\u00a0", " ")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    return html.escape(val)


def _format_provenance(q: GeneratedQuestion) -> Optional[str]:
    """Formats exact document provenance citation string."""
    has_page = getattr(q, "source_page", None) is not None
    raw_sec = getattr(q, "source_section", None)
    has_sec = bool(
        raw_sec
        and str(raw_sec).strip()
        and str(raw_sec).strip().lower() not in {"general", "general overview", "context"}
    )
    if has_page and has_sec:
        return f"Page {q.source_page} | Section: {str(raw_sec).strip()}"
    elif has_page:
        return f"Page {q.source_page}"
    elif has_sec:
        return f"Section: {str(raw_sec).strip()}"
    return None


# ==============================================================================
# ReportLab NumberedCanvas for PDF Page Numbering (Page X of Y)
# ==============================================================================

class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas that dynamically calculates the total number of pages
    and prints 'Page X of Y' on each page footer with running header on subsequent pages.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_decorations(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))

        # Running header on pages 2+
        if self._pageNumber > 1:
            self.drawString(40, 755, "GenQuiz 2.0 — Assessment Document")
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(40, 748, 572, 748)

        # Running footer on all pages
        self.drawString(40, 25, "GenQuiz 2.0 • AI-Powered Grounded Educational Assessment")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(572, 25, page_str)
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(40, 35, 572, 35)

        self.restoreState()


# ==============================================================================
# PDF Generation Function
# ==============================================================================

def generate_assessment_pdf(
    quiz: GeneratedQuiz,
    mode: str = "with_answers",
    document_filename: Optional[str] = None,
    evaluation: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Renders quiz questions into a formatted PDF document.

    Modes:
      - 'with_answers': Complete assessment with questions, solutions, citations, and evaluation.
      - 'questions_only': Printable student worksheet with checkboxes/write-in spaces.
      - 'answer_key': Instructor grading key with quick-reference table and rationales.
    """
    # Backward compatibility: if 2nd arg was evaluation dict
    if isinstance(mode, dict) and evaluation is None:
        evaluation = mode
        mode = "with_answers"

    mode = mode.lower().strip() if mode else "with_answers"
    if mode not in {"with_answers", "questions_only", "answer_key"}:
        mode = "with_answers"

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=48,
        bottomMargin=48,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#243B35"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#4B5563"),
        spaceAfter=10,
    )
    section_style = ParagraphStyle(
        "DocSec",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1F2937"),
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True,
    )
    q_title_style = ParagraphStyle(
        "QTitle",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=14,
        fontName="Helvetica-Bold",
        textColor=colors.HexColor("#1F2937"),
        spaceBefore=6,
        spaceAfter=3,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "QBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#374151"),
        spaceAfter=3,
    )
    option_style = ParagraphStyle(
        "QOption",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1F2937"),
        leftIndent=12,
        spaceAfter=2,
    )
    meta_style = ParagraphStyle(
        "QMeta",
        parent=styles["Italic"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#6B7280"),
        spaceAfter=4,
    )
    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1F2937"),
    )
    table_header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )

    story = []

    # -------------------------------------------------------------------------
    # Mode-Specific Document Header
    # -------------------------------------------------------------------------
    doc_source_str = f" | Source Document: <b>{_clean_str(document_filename)}</b>" if document_filename else ""

    if mode == "questions_only":
        story.append(Paragraph(f"{_clean_str(quiz.title)} — Student Worksheet", title_style))
        story.append(
            Paragraph(
                f"Subject / Topic: <b>{_clean_str(quiz.topic)}</b> | Target Difficulty: <b>{_clean_str(quiz.difficulty)}</b> | Total Questions: <b>{len(quiz.questions)}</b>{doc_source_str}",
                subtitle_style,
            )
        )
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceAfter=10))

        # Student Name / Date Fill-in Card
        fill_data = [
            [
                Paragraph("<b>Student Name:</b> ___________________________", body_style),
                Paragraph("<b>Date:</b> ______________", body_style),
                Paragraph(f"<b>Score:</b> _____ / {len(quiz.questions)}", body_style),
            ]
        ]
        fill_table = Table(fill_data, colWidths=[240, 150, 142])
        fill_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                    ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#E2E8F0")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(fill_table)
        story.append(Spacer(1, 8))

        # Instructions
        instructions = (
            "<b>Directions:</b> Read each question carefully. For Multiple Choice and True/False questions, "
            "mark your selection in the checkbox provided. For Short Answer questions, write concise and legible "
            "responses in the designated answer area."
        )
        story.append(Paragraph(instructions, meta_style))
        story.append(Spacer(1, 6))

    elif mode == "answer_key":
        story.append(Paragraph("GenQuiz — Instructor Answer Key & Solution Guide", title_style))
        story.append(
            Paragraph(
                f"Assessment: <b>{_clean_str(quiz.title)}</b> | Topic: <b>{_clean_str(quiz.topic)}</b> | Difficulty: <b>{_clean_str(quiz.difficulty)}</b>{doc_source_str}",
                subtitle_style,
            )
        )
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceAfter=10))

        # Quick Reference Summary Table
        story.append(Paragraph("Quick-Reference Scoring Key", section_style))
        table_rows = [
            [
                Paragraph("<b>#</b>", table_header_style),
                Paragraph("<b>Type</b>", table_header_style),
                Paragraph("<b>Topic</b>", table_header_style),
                Paragraph("<b>Correct Answer</b>", table_header_style),
                Paragraph("<b>Document Citation</b>", table_header_style),
            ]
        ]
        for idx, q in enumerate(quiz.questions, 1):
            prov = _format_provenance(q) or "—"
            c_ans = q.correct_answer
            if q.question_type == "MCQ" and q.options and c_ans in q.options:
                c_ans = f"[{c_ans}] {q.options[c_ans][:30]}..." if len(q.options[c_ans]) > 30 else f"[{c_ans}] {q.options[c_ans]}"

            table_rows.append(
                [
                    Paragraph(str(idx), table_cell_style),
                    Paragraph(_clean_str(q.question_type), table_cell_style),
                    Paragraph(_clean_str(q.topic), table_cell_style),
                    Paragraph(f"<b>{_clean_str(c_ans)}</b>", table_cell_style),
                    Paragraph(_clean_str(prov), table_cell_style),
                ]
            )

        key_table = Table(table_rows, colWidths=[24, 68, 120, 180, 140])
        key_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B35")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 4),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(key_table)
        story.append(Spacer(1, 12))
        story.append(Paragraph("Detailed Grounded Rationales & Explanations", section_style))

    else:
        # Default: 'with_answers' mode
        story.append(Paragraph("GenQuiz — Assessment & Performance Report", title_style))
        story.append(
            Paragraph(
                f"Topic: <b>{_clean_str(quiz.topic)}</b> | Target Difficulty: <b>{_clean_str(quiz.difficulty)}</b>{doc_source_str}",
                subtitle_style,
            )
        )
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceAfter=10))

        # Evaluation summary block if student submitted evaluation
        if evaluation:
            pct = evaluation.get("percentage", 0.0)
            corr = evaluation.get("earned_points", evaluation.get("correct_count", 0))
            tot = evaluation.get("total_questions", len(quiz.questions))
            status_text = "PASSED" if evaluation.get("passed") else "NEEDS REVIEW"
            status_color = "#16A34A" if evaluation.get("passed") else "#DC2626"

            summary_data = [
                [
                    Paragraph("<b>Total Score:</b>", body_style),
                    Paragraph(f"{corr:.1f} / {tot:.1f} ({pct}%)", body_style),
                    Paragraph("<b>Assessment Status:</b>", body_style),
                    Paragraph(f"<font color='{status_color}'><b>{status_text}</b></font>", body_style),
                ]
            ]
            t = Table(summary_data, colWidths=[90, 150, 120, 150])
            t.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#E2E8F0")),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(t)
            story.append(Spacer(1, 8))

            weak = evaluation.get("weak_topics", [])
            strong = evaluation.get("strong_topics", [])
            if weak or strong:
                if strong:
                    story.append(Paragraph(f"• <b>Mastered Topics:</b> {_clean_str(', '.join(strong))}", meta_style))
                if weak:
                    story.append(Paragraph(f"• <b>Review Topics:</b> {_clean_str(', '.join(weak))}", meta_style))
                story.append(Spacer(1, 6))

        story.append(Paragraph("Questions & Grounded Solutions", section_style))

    # -------------------------------------------------------------------------
    # Render Questions
    # -------------------------------------------------------------------------
    details_map = {}
    if evaluation:
        details_map = {item["question_id"]: item for item in evaluation.get("detailed_results", [])}

    for i, q in enumerate(quiz.questions, 1):
        q_elements = []

        q_head = f"<b>Question {i}</b> &nbsp;<font color='#6B7280'>({_clean_str(q.question_type)} — {_clean_str(q.topic)})</font>"
        q_elements.append(Paragraph(q_head, q_title_style))
        q_elements.append(Paragraph(_clean_str(q.question), body_style))

        if mode == "questions_only":
            # Printable Student Format
            if q.question_type == "MCQ" and q.options:
                for opt_k in ["A", "B", "C", "D"]:
                    if opt_k in q.options:
                        opt_v = q.options[opt_k]
                        q_elements.append(Paragraph(f"[ &nbsp; ] &nbsp;<b>({opt_k})</b> {_clean_str(opt_v)}", option_style))
            elif q.question_type == "True/False":
                q_elements.append(Paragraph("[ &nbsp; ] &nbsp;<b>True</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; [ &nbsp; ] &nbsp;<b>False</b>", option_style))
            elif q.question_type == "Short Answer":
                q_elements.append(Paragraph("<i>Answer:</i>", meta_style))
                # Add ruled box for student handwriting
                box_data = [[""]]
                write_box = Table(box_data, colWidths=[532], rowHeights=[45])
                write_box.setStyle(
                    TableStyle(
                        [
                            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                        ]
                    )
                )
                q_elements.append(write_box)

            q_elements.append(Spacer(1, 8))

        elif mode == "answer_key":
            # Instructor Detailed Rationale
            q_elements.append(Paragraph(f"<b>Expected Answer:</b> <font color='#16A34A'><b>{_clean_str(q.correct_answer)}</b></font>", body_style))
            if q.question_type == "MCQ" and q.options and q.correct_answer in q.options:
                q_elements.append(Paragraph(f"<b>Full Option:</b> {_clean_str(q.options[q.correct_answer])}", meta_style))
            q_elements.append(Paragraph(f"<b>Explanation & Grounding:</b> {_clean_str(q.explanation)}", meta_style))
            prov = _format_provenance(q)
            if prov:
                q_elements.append(Paragraph(f"<b>Document Citation:</b> {_clean_str(prov)}", meta_style))
            q_elements.append(Spacer(1, 8))

        else:
            # Full 'with_answers' mode
            if q.options and q.question_type == "MCQ":
                for opt_k, opt_v in q.options.items():
                    is_correct_opt = (opt_k.upper() == q.correct_answer.strip().upper())
                    bullet = f"<b>[{opt_k}]</b>"
                    if is_correct_opt:
                        q_elements.append(Paragraph(f"{bullet} <font color='#15803D'><b>{_clean_str(opt_v)} ✓</b></font>", option_style))
                    else:
                        q_elements.append(Paragraph(f"{bullet} {_clean_str(opt_v)}", option_style))

            detail = details_map.get(q.question_id)
            if detail:
                u_ans = detail.get("user_answer", "—")
                score = detail.get("score", 1.0 if detail.get("is_correct") else 0.0)
                if score >= 0.8:
                    c_label = "<font color='#16A34A'><b>Correct (1.0 pt)</b></font>"
                elif score >= 0.3:
                    c_label = f"<font color='#D97706'><b>Partial Credit ({score:.1f} pts)</b></font>"
                else:
                    c_label = "<font color='#DC2626'><b>Incorrect (0.0 pts)</b></font>"

                q_elements.append(Paragraph(f"<b>Your Answer:</b> {_clean_str(u_ans)} — {c_label}", body_style))
                q_elements.append(Paragraph(f"<b>Expected Answer:</b> {_clean_str(q.correct_answer)}", body_style))
                feedback = detail.get("feedback")
                if feedback:
                    q_elements.append(Paragraph(f"<b>Feedback:</b> {_clean_str(feedback)}", meta_style))
            else:
                q_elements.append(Paragraph(f"<b>Expected Answer:</b> <font color='#15803D'><b>{_clean_str(q.correct_answer)}</b></font>", body_style))

            q_elements.append(Paragraph(f"<b>Document Explanation:</b> {_clean_str(q.explanation)}", meta_style))
            prov = _format_provenance(q)
            if prov:
                q_elements.append(Paragraph(f"<b>Document Source:</b> {_clean_str(prov)}", meta_style))
            q_elements.append(Spacer(1, 8))

        # Use KeepTogether so question headers are never orphaned across pages
        story.append(KeepTogether(q_elements))

    doc.build(story, canvasmaker=NumberedCanvas)
    buffer.seek(0)
    return buffer.getvalue()


# ==============================================================================
# Word (.docx) Generation Function
# ==============================================================================

def _set_cell_background(cell, fill_hex: str):
    """Sets background shading of a docx table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def _set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Sets internal padding for a docx table cell in dxa (1 pt = 20 dxa)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tc_pr.append(tc_mar)


def generate_assessment_docx(
    quiz: GeneratedQuiz,
    mode: str = "with_answers",
    document_filename: Optional[str] = None,
    evaluation: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Renders quiz questions into an editable Microsoft Word (.docx) document
    using python-docx with editorial typography and academic styling.
    """
    mode = mode.lower().strip() if mode else "with_answers"
    if mode not in {"with_answers", "questions_only", "answer_key"}:
        mode = "with_answers"

    doc = docx.Document()

    # Page Margins (0.75 in / 54 pt)
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

        # Header / Footer
        footer = section.footer
        f_p = footer.paragraphs[0]
        f_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        f_run = f_p.add_run("GenQuiz 2.0 • AI-Powered Educational Assessment")
        f_run.font.name = "Calibri"
        f_run.font.size = Pt(8.5)
        f_run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # -------------------------------------------------------------------------
    # Document Header & Title
    # -------------------------------------------------------------------------
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(4)
    title_p.paragraph_format.keep_with_next = True

    if mode == "questions_only":
        title_run = title_p.add_run(f"{quiz.title} — Student Assessment")
    elif mode == "answer_key":
        title_run = title_p.add_run("GenQuiz — Instructor Answer Key & Rubric")
    else:
        title_run = title_p.add_run(f"{quiz.title} — Assessment Report")

    title_run.bold = True
    title_run.font.name = "Calibri"
    title_run.font.size = Pt(18)
    title_run.font.color.rgb = RGBColor(0x24, 0x3B, 0x35)

    # Metadata subtitle
    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(12)
    doc_source_text = f" | Document: {document_filename}" if document_filename else ""
    sub_run = sub_p.add_run(
        f"Topic: {quiz.topic} | Difficulty: {quiz.difficulty} | Total Questions: {len(quiz.questions)}{doc_source_text}"
    )
    sub_run.font.name = "Calibri"
    sub_run.font.size = Pt(9.5)
    sub_run.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)

    # -------------------------------------------------------------------------
    # Mode-Specific Information Blocks
    # -------------------------------------------------------------------------
    if mode == "questions_only":
        # Student Name / Date Fill-in Table
        meta_table = doc.add_table(rows=1, cols=3)
        meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
        meta_table.autofit = False

        c0, c1, c2 = meta_table.rows[0].cells
        c0.width = Inches(3.2)
        c1.width = Inches(1.8)
        c2.width = Inches(2.0)

        for cell in (c0, c1, c2):
            _set_cell_background(cell, "F8FAFC")
            _set_cell_margins(cell, top=140, bottom=140, left=180, right=180)

        p0 = c0.paragraphs[0]
        r0 = p0.add_run("Student Name: _______________________")
        r0.font.name = "Calibri"
        r0.font.size = Pt(9.5)

        p1 = c1.paragraphs[0]
        r1 = p1.add_run("Date: ____________")
        r1.font.name = "Calibri"
        r1.font.size = Pt(9.5)

        p2 = c2.paragraphs[0]
        r2 = p2.add_run(f"Score: _____ / {len(quiz.questions)}")
        r2.font.name = "Calibri"
        r2.font.size = Pt(9.5)

        # Instructions paragraph
        inst_p = doc.add_paragraph()
        inst_p.paragraph_format.space_before = Pt(8)
        inst_p.paragraph_format.space_after = Pt(12)
        inst_run = inst_p.add_run(
            "Directions: Read each question carefully. For Multiple Choice and True/False questions, "
            "mark the box next to your choice. For Short Answer questions, write concise and legible "
            "answers in the designated writing boxes."
        )
        inst_run.italic = True
        inst_run.font.name = "Calibri"
        inst_run.font.size = Pt(9.0)
        inst_run.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

    elif mode == "answer_key":
        # Quick-Reference Summary Table
        head_p = doc.add_paragraph()
        head_p.paragraph_format.space_before = Pt(8)
        head_p.paragraph_format.space_after = Pt(6)
        head_p.paragraph_format.keep_with_next = True
        h_run = head_p.add_run("Quick-Reference Scoring Key")
        h_run.bold = True
        h_run.font.name = "Calibri"
        h_run.font.size = Pt(12)
        h_run.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)

        summary_table = doc.add_table(rows=1, cols=5)
        summary_table.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr_cells = summary_table.rows[0].cells
        hdr_titles = ["#", "Type", "Topic", "Correct Answer", "Citation"]
        hdr_widths = [Inches(0.4), Inches(1.1), Inches(1.6), Inches(2.4), Inches(1.5)]

        for idx, (cell, title, width) in enumerate(zip(hdr_cells, hdr_titles, hdr_widths)):
            cell.width = width
            _set_cell_background(cell, "243B35")
            _set_cell_margins(cell, top=120, bottom=120, left=140, right=140)
            p = cell.paragraphs[0]
            r = p.add_run(title)
            r.bold = True
            r.font.name = "Calibri"
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        for q_idx, q in enumerate(quiz.questions, 1):
            row_cells = summary_table.add_row().cells
            bg = "FFFFFF" if q_idx % 2 != 0 else "F8FAFC"
            prov = _format_provenance(q) or "—"
            c_ans = q.correct_answer
            if q.question_type == "MCQ" and q.options and c_ans in q.options:
                c_ans = f"[{c_ans}] {q.options[c_ans]}"

            row_vals = [str(q_idx), q.question_type, q.topic, c_ans, prov]
            for c, val, width in zip(row_cells, row_vals, hdr_widths):
                c.width = width
                _set_cell_background(c, bg)
                _set_cell_margins(c, top=80, bottom=80, left=120, right=120)
                p = c.paragraphs[0]
                r = p.add_run(val)
                r.font.name = "Calibri"
                r.font.size = Pt(8.5)
                r.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)

        doc.add_paragraph().paragraph_format.space_after = Pt(10)

    else:
        # Default: 'with_answers' mode with optional evaluation card
        if evaluation:
            pct = evaluation.get("percentage", 0.0)
            corr = evaluation.get("earned_points", evaluation.get("correct_count", 0))
            tot = evaluation.get("total_questions", len(quiz.questions))
            status_text = "PASSED" if evaluation.get("passed") else "NEEDS REVIEW"

            eval_table = doc.add_table(rows=1, cols=4)
            eval_table.alignment = WD_TABLE_ALIGNMENT.CENTER
            cells = eval_table.rows[0].cells
            col_widths = [Inches(1.5), Inches(2.0), Inches(1.8), Inches(1.7)]

            for c, w in zip(cells, col_widths):
                c.width = w
                _set_cell_background(c, "F8FAFC")
                _set_cell_margins(c, top=120, bottom=120, left=140, right=140)

            c0, c1, c2, c3 = cells
            p0 = c0.paragraphs[0]
            r0 = p0.add_run("Total Score:")
            r0.bold = True
            r0.font.size = Pt(9.5)

            p1 = c1.paragraphs[0]
            r1 = p1.add_run(f"{corr:.1f} / {tot:.1f} ({pct}%)")
            r1.font.size = Pt(9.5)

            p2 = c2.paragraphs[0]
            r2 = p2.add_run("Assessment Status:")
            r2.bold = True
            r2.font.size = Pt(9.5)

            p3 = c3.paragraphs[0]
            r3 = p3.add_run(status_text)
            r3.bold = True
            r3.font.size = Pt(9.5)
            if evaluation.get("passed"):
                r3.font.color.rgb = RGBColor(0x16, 0xA3, 0x4A)
            else:
                r3.font.color.rgb = RGBColor(0xDC, 0x26, 0x26)

            doc.add_paragraph().paragraph_format.space_after = Pt(8)

    # -------------------------------------------------------------------------
    # Render Questions
    # -------------------------------------------------------------------------
    details_map = {}
    if evaluation:
        details_map = {item["question_id"]: item for item in evaluation.get("detailed_results", [])}

    for i, q in enumerate(quiz.questions, 1):
        # Question header
        qp = doc.add_paragraph()
        qp.paragraph_format.space_before = Pt(8)
        qp.paragraph_format.space_after = Pt(2)
        qp.paragraph_format.keep_with_next = True

        r_num = qp.add_run(f"Question {i}. ")
        r_num.bold = True
        r_num.font.name = "Calibri"
        r_num.font.size = Pt(10.5)
        r_num.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)

        r_type = qp.add_run(f"({q.question_type} — {q.topic})\n")
        r_type.font.name = "Calibri"
        r_type.font.size = Pt(9)
        r_type.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

        r_body = qp.add_run(q.question)
        r_body.font.name = "Calibri"
        r_body.font.size = Pt(10)
        r_body.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

        if mode == "questions_only":
            if q.question_type == "MCQ" and q.options:
                for opt_k in ["A", "B", "C", "D"]:
                    if opt_k in q.options:
                        op = doc.add_paragraph()
                        op.paragraph_format.left_indent = Inches(0.25)
                        op.paragraph_format.space_before = Pt(1)
                        op.paragraph_format.space_after = Pt(1)
                        orun = op.add_run(f"☐  [{opt_k}]  {q.options[opt_k]}")
                        orun.font.name = "Calibri"
                        orun.font.size = Pt(9.5)
            elif q.question_type == "True/False":
                op = doc.add_paragraph()
                op.paragraph_format.left_indent = Inches(0.25)
                op.paragraph_format.space_before = Pt(2)
                op.paragraph_format.space_after = Pt(2)
                orun = op.add_run("☐  True              ☐  False")
                orun.font.name = "Calibri"
                orun.font.size = Pt(9.5)
            elif q.question_type == "Short Answer":
                sp = doc.add_paragraph()
                sp.paragraph_format.left_indent = Inches(0.25)
                sp.paragraph_format.space_before = Pt(2)
                sp.paragraph_format.space_after = Pt(2)
                srun = sp.add_run("Write your answer here:")
                srun.italic = True
                srun.font.size = Pt(8.5)
                srun.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

                write_table = doc.add_table(rows=1, cols=1)
                write_table.alignment = WD_TABLE_ALIGNMENT.CENTER
                w_cell = write_table.rows[0].cells[0]
                w_cell.width = Inches(7.0)
                _set_cell_background(w_cell, "F8FAFC")
                _set_cell_margins(w_cell, top=300, bottom=300, left=180, right=180)
                w_cell.paragraphs[0].add_run("")

            doc.add_paragraph().paragraph_format.space_after = Pt(6)

        elif mode == "answer_key":
            ap = doc.add_paragraph()
            ap.paragraph_format.left_indent = Inches(0.2)
            ap.paragraph_format.space_before = Pt(2)
            ap.paragraph_format.space_after = Pt(2)

            r_ans_lbl = ap.add_run("Expected Answer: ")
            r_ans_lbl.bold = True
            r_ans_lbl.font.size = Pt(9.5)

            r_ans_val = ap.add_run(f"{q.correct_answer}\n")
            r_ans_val.bold = True
            r_ans_val.font.size = Pt(9.5)
            r_ans_val.font.color.rgb = RGBColor(0x16, 0xA3, 0x4A)

            r_exp_lbl = ap.add_run("Explanation: ")
            r_exp_lbl.bold = True
            r_exp_lbl.font.size = Pt(9)
            r_exp_val = ap.add_run(f"{q.explanation}\n")
            r_exp_val.italic = True
            r_exp_val.font.size = Pt(9)
            r_exp_val.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)

            prov = _format_provenance(q)
            if prov:
                r_cit_lbl = ap.add_run("Citation: ")
                r_cit_lbl.bold = True
                r_cit_lbl.font.size = Pt(8.5)
                r_cit_val = ap.add_run(prov)
                r_cit_val.font.size = Pt(8.5)
                r_cit_val.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

        else:
            # Full 'with_answers' mode
            if q.question_type == "MCQ" and q.options:
                for opt_k, opt_v in q.options.items():
                    is_correct_opt = (opt_k.upper() == q.correct_answer.strip().upper())
                    op = doc.add_paragraph()
                    op.paragraph_format.left_indent = Inches(0.25)
                    op.paragraph_format.space_before = Pt(1)
                    op.paragraph_format.space_after = Pt(1)
                    orun = op.add_run(f"[{opt_k}]  {opt_v}")
                    orun.font.name = "Calibri"
                    orun.font.size = Pt(9.5)
                    if is_correct_opt:
                        orun.bold = True
                        orun.font.color.rgb = RGBColor(0x15, 0x80, 0x3D)

            detail = details_map.get(q.question_id)
            ap = doc.add_paragraph()
            ap.paragraph_format.left_indent = Inches(0.2)
            ap.paragraph_format.space_before = Pt(3)
            ap.paragraph_format.space_after = Pt(2)

            if detail:
                u_ans = detail.get("user_answer", "—")
                score = detail.get("score", 1.0 if detail.get("is_correct") else 0.0)
                r_u = ap.add_run(f"Your Answer: {u_ans}  ")
                r_u.bold = True
                r_u.font.size = Pt(9.5)

                if score >= 0.8:
                    r_badge = ap.add_run("(Correct — 1.0 pt)\n")
                    r_badge.font.color.rgb = RGBColor(0x16, 0xA3, 0x4A)
                elif score >= 0.3:
                    r_badge = ap.add_run(f"(Partial Credit — {score:.1f} pts)\n")
                    r_badge.font.color.rgb = RGBColor(0xD9, 0x77, 0x06)
                else:
                    r_badge = ap.add_run("(Incorrect — 0.0 pts)\n")
                    r_badge.font.color.rgb = RGBColor(0xDC, 0x26, 0x26)
                r_badge.bold = True
                r_badge.font.size = Pt(9.5)

                r_e = ap.add_run(f"Expected Answer: {q.correct_answer}\n")
                r_e.bold = True
                r_e.font.size = Pt(9.5)

                feedback = detail.get("feedback")
                if feedback:
                    r_f = ap.add_run(f"Feedback: {feedback}\n")
                    r_f.italic = True
                    r_f.font.size = Pt(9)
            else:
                r_e = ap.add_run(f"Expected Answer: {q.correct_answer}\n")
                r_e.bold = True
                r_e.font.size = Pt(9.5)
                r_e.font.color.rgb = RGBColor(0x15, 0x80, 0x3D)

            r_exp = ap.add_run(f"Explanation: {q.explanation}\n")
            r_exp.italic = True
            r_exp.font.size = Pt(9)
            r_exp.font.color.rgb = RGBColor(0x4B, 0x55, 0x63)

            prov = _format_provenance(q)
            if prov:
                r_prov = ap.add_run(f"Document Citation: {prov}")
                r_prov.font.size = Pt(8.5)
                r_prov.font.color.rgb = RGBColor(0x6B, 0x72, 0x80)

            doc.add_paragraph().paragraph_format.space_after = Pt(4)

    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)
    return bio.getvalue()
