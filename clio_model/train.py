"""Entrenamiento baseline: inferir campos desde PDFs y mapearlos a columnas de cliente."""

from __future__ import annotations

from clio_model.form_fill import (
    default_artifacts_dir,
    export_filled_pdf,
    fill_affiliate_for_forms,
    save_form_fill_artifacts,
    train_field_column_mapper,
    train_form_fill_baseline,
)
from clio_model.forms.infer import infer_form_fields

__all__ = [
    "default_artifacts_dir",
    "export_filled_pdf",
    "fill_affiliate_for_forms",
    "infer_form_fields",
    "save_form_fill_artifacts",
    "train_field_column_mapper",
    "train_form_fill_baseline",
]
