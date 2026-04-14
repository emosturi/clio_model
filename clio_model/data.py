from pathlib import Path

import pandas as pd

from clio_model.forms.infer import forms_dir
from clio_model.paths import repo_root


def sample_affiliates_path() -> Path:
    return repo_root() / "data" / "samples" / "synthetic_affiliates.csv"


def load_sample_affiliates() -> pd.DataFrame:
    path = sample_affiliates_path()
    if not path.exists():
        raise FileNotFoundError(f"Missing sample data: {path}")
    return pd.read_csv(path)


def pdf_forms_directory() -> Path:
    """Carpeta donde deben ir los PDF de aseguradoras (``data/forms``)."""
    return forms_dir()
