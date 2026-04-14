from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import fitz
from pypdf import PdfReader

from clio_model.paths import repo_root


@dataclass(frozen=True)
class PdfFormField:
    pdf_name: str
    field_name: str
    field_type: str
    source: str  # "pymupdf" | "pypdf"


def forms_dir() -> Path:
    return repo_root() / "data" / "forms"


def iter_pdf_paths(directory: Path | None = None) -> Iterator[Path]:
    root = directory or forms_dir()
    if not root.is_dir():
        return
    for p in sorted(root.glob("*.pdf")):
        if p.is_file():
            yield p


def _widget_type_name(t: int) -> str:
    names = {
        fitz.PDF_WIDGET_TYPE_BUTTON: "button",
        fitz.PDF_WIDGET_TYPE_CHECKBOX: "checkbox",
        fitz.PDF_WIDGET_TYPE_COMBOBOX: "combobox",
        fitz.PDF_WIDGET_TYPE_LISTBOX: "listbox",
        fitz.PDF_WIDGET_TYPE_RADIOBUTTON: "radiobutton",
        fitz.PDF_WIDGET_TYPE_SIGNATURE: "signature",
        fitz.PDF_WIDGET_TYPE_TEXT: "text",
        fitz.PDF_WIDGET_TYPE_UNKNOWN: "unknown",
    }
    return names.get(t, f"type_{t}")


def _fields_pymupdf(path: Path) -> list[PdfFormField]:
    out: list[PdfFormField] = []
    doc = fitz.open(path)
    try:
        for page in doc:
            widgets = page.widgets()
            if widgets is None:
                continue
            for w in widgets:
                if not w.field_name:
                    continue
                out.append(
                    PdfFormField(
                        pdf_name=path.name,
                        field_name=str(w.field_name),
                        field_type=_widget_type_name(int(w.field_type)),
                        source="pymupdf",
                    )
                )
    finally:
        doc.close()
    return out


def _fields_pypdf(path: Path) -> list[PdfFormField]:
    reader = PdfReader(str(path))
    raw = reader.get_fields() or {}
    out: list[PdfFormField] = []
    for name, meta in raw.items():
        if not name:
            continue
        ft = "/Tx"
        if isinstance(meta, dict):
            ft = meta.get("/FT", "/Tx")
        type_map = {"/Tx": "text", "/Btn": "button", "/Ch": "choice"}
        field_type = type_map.get(str(ft), str(ft))
        out.append(
            PdfFormField(
                pdf_name=path.name,
                field_name=str(name),
                field_type=field_type,
                source="pypdf",
            )
        )
    return out


def extract_fields_from_pdf(path: Path) -> list[PdfFormField]:
    """Lee campos AcroForm del PDF (rellenables). Intenta PyMuPDF y cae a pypdf."""
    path = path.resolve()
    fields = _fields_pymupdf(path)
    if fields:
        return fields
    return _fields_pypdf(path)


def infer_form_fields(directory: Path | None = None) -> list[PdfFormField]:
    """Recorre ``data/forms/*.pdf`` e infiere la lista de campos a rellenar por archivo."""
    directory = directory or forms_dir()
    if not directory.is_dir():
        return []
    seen: set[tuple[str, str]] = set()
    ordered: list[PdfFormField] = []
    for pdf in iter_pdf_paths(directory):
        for f in extract_fields_from_pdf(pdf):
            key = (f.pdf_name, f.field_name)
            if key in seen:
                continue
            seen.add(key)
            ordered.append(f)
    return ordered
