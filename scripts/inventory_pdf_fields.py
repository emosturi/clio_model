#!/usr/bin/env python3
"""
Paso 6.1 — Inventario de campos AcroForm en ``data/forms/*.pdf``.

Genera:
  - ``data/derived/form_fields_inventory.csv`` — un renglón por campo detectado.
  - ``data/derived/pdfs_resumen.csv`` — un renglón por PDF (total de campos, fuente).
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import fitz
from pypdf import PdfReader


@dataclass(frozen=True)
class FieldRow:
    pdf_file: str
    page: int  # 1-based; 0 = desconocido (solo pypdf sin página)
    field_name: str
    field_type: str
    source: str


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def forms_dir() -> Path:
    return repo_root() / "data" / "forms"


def derived_dir() -> Path:
    d = repo_root() / "data" / "derived"
    d.mkdir(parents=True, exist_ok=True)
    return d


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


def extract_fields_pymupdf(path: Path) -> list[FieldRow]:
    rows: list[FieldRow] = []
    doc = fitz.open(path)
    try:
        for i, page in enumerate(doc, start=1):
            widgets = page.widgets()
            if widgets is None:
                continue
            for w in widgets:
                if not w.field_name:
                    continue
                rows.append(
                    FieldRow(
                        pdf_file=path.name,
                        page=i,
                        field_name=str(w.field_name),
                        field_type=_widget_type_name(int(w.field_type)),
                        source="pymupdf",
                    )
                )
    finally:
        doc.close()
    return rows


def extract_fields_pypdf(path: Path) -> list[FieldRow]:
    reader = PdfReader(str(path), strict=False)
    raw = reader.get_fields() or {}
    rows: list[FieldRow] = []
    for name, meta in raw.items():
        if not name:
            continue
        ft = "/Tx"
        if isinstance(meta, dict):
            ft = meta.get("/FT", "/Tx")
        type_map = {"/Tx": "text", "/Btn": "button", "/Ch": "choice"}
        field_type = type_map.get(str(ft), str(ft))
        rows.append(
            FieldRow(
                pdf_file=path.name,
                page=0,
                field_name=str(name),
                field_type=field_type,
                source="pypdf",
            )
        )
    return rows


def extract_fields(path: Path) -> tuple[list[FieldRow], str | None]:
    """Devuelve (filas, mensaje_error) con error solo si no se pudo leer el PDF."""
    try:
        rows = extract_fields_pymupdf(path)
        if rows:
            return rows, None
        rows = extract_fields_pypdf(path)
        return rows, None
    except Exception as exc:  # noqa: BLE001
        return [], f"{type(exc).__name__}: {exc}"


def main() -> int:
    root = forms_dir()
    if not root.is_dir():
        print("No existe data/forms", file=sys.stderr)
        return 1

    pdfs = sorted(p for p in root.iterdir() if p.suffix.lower() == ".pdf")
    if not pdfs:
        print("No hay PDF en data/forms", file=sys.stderr)
        return 1

    all_rows: list[FieldRow] = []
    per_pdf: dict[str, list[FieldRow]] = {}
    pdf_errors: dict[str, str] = {}

    for pdf in pdfs:
        rows, err = extract_fields(pdf)
        if err is not None:
            pdf_errors[pdf.name] = err
            per_pdf[pdf.name] = []
            continue
        per_pdf[pdf.name] = rows
        all_rows.extend(rows)

    out_inv = derived_dir() / "form_fields_inventory.csv"
    with out_inv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pdf_file", "page", "field_name", "field_type", "source"])
        for r in sorted(all_rows, key=lambda x: (x.pdf_file, x.page, x.field_name)):
            w.writerow([r.pdf_file, r.page, r.field_name, r.field_type, r.source])

    out_sum = derived_dir() / "pdfs_resumen.csv"
    with out_sum.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "pdf_file",
                "n_campos",
                "fuente_campos",
                "nota",
            ]
        )
        for pdf in pdfs:
            name = pdf.name
            if name in pdf_errors:
                w.writerow([name, 0, "", pdf_errors[name]])
                continue
            rows = per_pdf.get(name, [])
            if not rows:
                w.writerow(
                    [
                        name,
                        0,
                        "",
                        "sin campos AcroForm leidos; puede ser PDF plano o solo imagen",
                    ]
                )
                continue
            src = rows[0].source
            w.writerow([name, len(rows), src, ""])

    print(f"Escrito: {out_inv} ({len(all_rows)} filas)")
    print(f"Escrito: {out_sum}")
    if pdf_errors:
        print("PDFs con error al leer:", file=sys.stderr)
        for k, v in sorted(pdf_errors.items()):
            print(f"  {k}: {v}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
