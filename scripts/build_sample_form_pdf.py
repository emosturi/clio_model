"""Genera un PDF de formulario de ejemplo con campos rellenables (sintético)."""

from __future__ import annotations

import sys
from pathlib import Path

import fitz


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "forms"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ejemplo_renta_vitalicia.pdf"

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 48), "Formulario ejemplo — renta vitalicia (datos ficticios)", fontsize=11)

    y = 90
    for label, fname in [
        ("Edad del afiliado:", "edad_afiliado"),
        ("Antigüedad (meses):", "antiguedad_meses"),
        ("Modalidad (código):", "modalidad_codigo"),
        ("Región (código):", "region_codigo"),
        ("Requiere revisión (0/1):", "requiere_revision"),
    ]:
        page.insert_text((72, y), label, fontsize=10)
        w = fitz.Widget()
        w.field_name = fname
        w.field_type = fitz.PDF_WIDGET_TYPE_TEXT
        w.rect = fitz.Rect(240, y - 10, 420, y + 8)
        page.add_widget(w)
        y += 44

    doc.save(out_path)
    doc.close()
    print("Escrito:", out_path)


if __name__ == "__main__":
    main()
    sys.exit(0)
