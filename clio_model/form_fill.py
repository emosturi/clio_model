from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import fitz
import joblib
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from clio_model.data import load_sample_affiliates
from clio_model.forms.infer import PdfFormField, forms_dir, infer_form_fields
from clio_model.paths import repo_root


def gold_mapping_path() -> Path:
    return repo_root() / "data" / "samples" / "form_field_gold.csv"


def train_field_column_mapper(gold: pd.DataFrame) -> Pipeline:
    """Aprende a asignar el nombre de campo del PDF a una columna de cliente (supervisado)."""
    need = {"field_name", "gold_client_column"}
    missing = need - set(gold.columns)
    if missing:
        raise KeyError(f"Gold mapping CSV missing columns: {sorted(missing)}")

    X = gold["field_name"].astype(str)
    y = gold["gold_client_column"].astype(str)

    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=256),
            ),
            (
                "clf",
                LogisticRegression(max_iter=400, random_state=42),
            ),
        ]
    ).fit(X, y)


def _candidate_columns(affiliate_row: pd.Series) -> list[str]:
    return [str(c) for c in affiliate_row.index]


def map_field_to_column(
    model: Pipeline,
    field_name: str,
    candidate_columns: list[str],
    proba_floor: float = 0.28,
) -> tuple[str, float, str]:
    """
    Devuelve (columna_elegida, confianza_0_1, metodo) con metodo en {"modelo", "fuzzy"}.
    """
    proba = model.predict_proba([field_name])[0]
    i_best = int(proba.argmax())
    p_best = float(proba[i_best])
    clf: LogisticRegression = model.named_steps["clf"]
    pred_col = str(clf.classes_[i_best])

    if p_best >= proba_floor and pred_col in candidate_columns:
        return pred_col, p_best, "modelo"

    best = process.extractOne(
        field_name,
        candidate_columns,
        scorer=fuzz.token_set_ratio,
    )
    if best is None:
        return pred_col, p_best, "modelo"
    col, score, _ = best
    return str(col), float(score) / 100.0, "fuzzy"


def fill_affiliate_for_forms(
    affiliate_row: pd.Series,
    fields: list[PdfFormField],
    model: Pipeline,
) -> dict[str, dict[str, str]]:
    """Por cada PDF, mapa nombre_campo -> valor string desde la fila de afiliado."""
    candidates = _candidate_columns(affiliate_row)
    by_pdf: dict[str, dict[str, str]] = defaultdict(dict)
    for f in fields:
        col, _, _ = map_field_to_column(model, f.field_name, candidates)
        if col not in affiliate_row.index:
            val = ""
        else:
            raw = affiliate_row[col]
            val = "" if pd.isna(raw) else str(raw)
        by_pdf[f.pdf_name][f.field_name] = val
    return {k: dict(v) for k, v in by_pdf.items()}


def export_filled_pdf(
    pdf_path: Path,
    field_values: dict[str, str],
    out_path: Path,
) -> Path:
    """Escribe un PDF con los mismos campos y valores aplicados (PyMuPDF)."""
    doc = fitz.open(pdf_path)
    try:
        for page in doc:
            for w in page.widgets() or []:
                if w.field_name and w.field_name in field_values:
                    w.field_value = field_values[w.field_name]
                    w.update()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        doc.save(out_path)
    finally:
        doc.close()
    return out_path


def evaluate_mapper(
    model: Pipeline,
    gold: pd.DataFrame,
    affiliate_columns: list[str],
) -> dict[str, Any]:
    """Mide acierto de asignación campo->columna sobre el CSV gold."""
    y_true = gold["gold_client_column"].astype(str).tolist()
    y_pred: list[str] = []
    for _, row in gold.iterrows():
        col, _, _ = map_field_to_column(model, str(row["field_name"]), affiliate_columns)
        y_pred.append(col)
    return {
        "mapping_accuracy": float(accuracy_score(y_true, y_pred)),
        "n_pairs": len(y_true),
    }


def train_form_fill_baseline(
    affiliate_df: pd.DataFrame | None = None,
    forms_directory: Path | None = None,
    gold_path: Path | None = None,
    only_pdfs_with_gold: bool = True,
) -> dict[str, Any]:
    """
    1) Infiere campos desde ``data/forms/*.pdf``.
    2) Entrena un mapeo campo-PDF -> columna de cliente usando ``form_field_gold.csv``.
    3) Rellena la primera fila de afiliado y devuelve vista previa.

    Por defecto solo usa PDFs mencionados en el gold, para no rellenar formularios
    sin etiquetas de entrenamiento (evita mapeos arbitrarios en PDFs nuevos).
    """
    forms_directory = forms_directory or forms_dir()
    gold_path = gold_path or gold_mapping_path()
    affiliate_df = affiliate_df if affiliate_df is not None else load_sample_affiliates()

    all_fields = infer_form_fields(forms_directory)
    if not all_fields:
        raise FileNotFoundError(
            f"No hay PDFs con campos detectados en {forms_directory}. "
            "Añade PDFs rellenables o genera el ejemplo con: python scripts/build_sample_form_pdf.py"
        )

    gold = pd.read_csv(gold_path)
    if only_pdfs_with_gold:
        allowed_pdf = set(gold["pdf_file"].astype(str).unique())
        fields = [f for f in all_fields if f.pdf_name in allowed_pdf]
        missing = allowed_pdf - {f.pdf_name for f in all_fields}
        if missing:
            raise FileNotFoundError(
                "El gold referencia PDFs que no están en data/forms o sin campos leídos: "
                f"{sorted(missing)}"
            )
    else:
        fields = all_fields

    if not fields:
        raise FileNotFoundError(
            "No quedaron campos tras filtrar por gold. Revisa data/samples/form_field_gold.csv "
            f"y PDFs en {forms_directory}."
        )
    model = train_field_column_mapper(gold)

    affiliate_columns = [str(c) for c in affiliate_df.columns]
    metrics = evaluate_mapper(model, gold, affiliate_columns)
    metrics["inferred_fields"] = len(fields)
    metrics["inferred_fields_all_pdfs"] = len(all_fields)
    metrics["pdf_files_trained"] = sorted({f.pdf_name for f in fields})
    metrics["only_pdfs_with_gold"] = only_pdfs_with_gold

    first = affiliate_df.iloc[0]
    filled = fill_affiliate_for_forms(first, fields, model)

    return {
        "pipeline": model,
        "metrics": metrics,
        "inferred_fields_table": pd.DataFrame(
            [{"pdf": f.pdf_name, "field": f.field_name, "type": f.field_type, "source": f.source} for f in fields]
        ),
        "filled_preview": filled,
    }


def default_artifacts_dir() -> Path:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        out = Path("/kaggle/working") / "clio_outputs"
        out.mkdir(parents=True, exist_ok=True)
        return out
    out = repo_root() / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_form_fill_artifacts(bundle: dict[str, Any], base_dir: Path | None = None) -> dict[str, Path]:
    base_dir = base_dir or default_artifacts_dir()
    paths: dict[str, Path] = {}
    paths["mapper"] = base_dir / "field_column_mapper.joblib"
    joblib.dump(bundle["pipeline"], paths["mapper"])

    preview_path = base_dir / "filled_preview.json"
    preview_path.write_text(json.dumps(bundle["filled_preview"], indent=2, ensure_ascii=False), encoding="utf-8")
    paths["filled_preview_json"] = preview_path

    table_path = base_dir / "inferred_form_fields.csv"
    bundle["inferred_fields_table"].to_csv(table_path, index=False)
    paths["inferred_fields_csv"] = table_path

    # Un PDF de ejemplo relleno (si existe el origen)
    forms_root = forms_dir()
    for pdf_name, values in bundle["filled_preview"].items():
        src = forms_root / pdf_name
        if src.exists():
            out_pdf = base_dir / f"filled_{pdf_name}"
            export_filled_pdf(src, values, out_pdf)
            paths[f"filled_pdf__{pdf_name}"] = out_pdf

    return paths
