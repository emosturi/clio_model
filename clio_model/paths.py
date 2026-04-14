from pathlib import Path


def repo_root() -> Path:
    """Directory at the root of this repository (contains requirements.txt or .git)."""
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "requirements.txt").exists() or (p / ".git").exists():
            return p
    return Path.cwd()
