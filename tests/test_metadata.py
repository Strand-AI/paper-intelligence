"""Tests for metadata.json handling across pipeline steps."""

import importlib.util
import sys
from pathlib import Path

from paper_intelligence.metadata import (
    read_metadata,
    update_metadata_steps,
    write_metadata,
)


def _load_convert_module():
    """Load tools/convert.py directly so the ML-heavy tools package is not imported."""
    name = "_pi_convert_under_test"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parent.parent / "paper_intelligence" / "tools" / "convert.py"
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=None
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "paper_intelligence.tools"
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _convert_metadata(paper_dir, pdf_hash="abc123"):
    return write_metadata(
        paper_dir=paper_dir,
        source_pdf="paper.pdf",
        steps_completed=["convert"],
        extra={"image_count": 3, "pdf_hash": pdf_hash},
    )


def test_update_steps_preserves_convert_fields(tmp_path):
    paper_dir = tmp_path / "paper"
    _convert_metadata(paper_dir)

    update_metadata_steps(paper_dir, "index")
    update_metadata_steps(paper_dir, "embed")

    meta = read_metadata(paper_dir)
    assert meta["pdf_hash"] == "abc123"
    assert meta["image_count"] == 3
    assert meta["source_pdf"] == "paper.pdf"
    assert meta["steps_completed"] == ["convert", "index", "embed"]


def test_find_duplicate_survives_step_updates(tmp_path):
    convert = _load_convert_module()
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 same content")
    paper_dir = tmp_path / "paper"
    _convert_metadata(paper_dir, pdf_hash=convert.pdf_hash(pdf))

    update_metadata_steps(paper_dir, "index")
    update_metadata_steps(paper_dir, "embed")

    other = tmp_path / "incoming.pdf"
    other.write_bytes(b"%PDF-1.4 same content")
    assert convert.find_duplicate(other, papers_dir=tmp_path) == "paper"


def test_explicit_extra_overrides_existing_values(tmp_path):
    paper_dir = tmp_path / "paper"
    _convert_metadata(paper_dir)

    write_metadata(paper_dir, extra={"pdf_hash": "new", "image_count": 7})

    meta = read_metadata(paper_dir)
    assert meta["pdf_hash"] == "new"
    assert meta["image_count"] == 7
    assert meta["source_pdf"] == "paper.pdf"
    assert meta["steps_completed"] == ["convert"]
