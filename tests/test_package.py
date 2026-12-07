"""Release checks: the package version is consistent everywhere it appears."""

import tomllib
from pathlib import Path

import expagent
from expagent.cli import main

ROOT = Path(__file__).parents[1]


def test_version_matches_pyproject(capsys):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert expagent.__version__ == project["version"] == "0.1.0"
    assert project["scripts"]["expagent"] == "expagent.cli:main"
    try:
        main(["--version"])
    except SystemExit as exit_:
        assert exit_.code == 0
    assert capsys.readouterr().out.strip() == "expagent 0.1.0"
