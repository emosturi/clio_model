"""Clio: inferencia de campos en PDFs y rellenado con datos de afiliados."""

from clio_model.forms.infer import infer_form_fields
from clio_model.paths import repo_root

__all__ = ["infer_form_fields", "repo_root"]
