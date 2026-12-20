"""Guard: the paper-trading cron must not run from an Orca-managed worktree.

The Orca sidebar cleanup deleted ~/orca/workspaces/swing-it/feature-combined-strategy three
times, silently dropping the 07:43 paper run. Cron now runs from a plain clone under ~/srv.
"""

from pathlib import Path

CRONTAB = Path(__file__).resolve().parents[1] / "deploy" / "crontab.simnode"


def _paper_lines() -> list[str]:
    lines = CRONTAB.read_text(encoding="utf-8").splitlines()
    return [ln for ln in lines if not ln.lstrip().startswith("#") and "paper_daily.sh" in ln]


def test_paper_cron_line_exists() -> None:
    assert len(_paper_lines()) == 1


def test_paper_cron_runs_outside_orca() -> None:
    (line,) = _paper_lines()
    assert "/orca/workspaces/" not in line
    assert "/home/young/srv/swing-it-paper/scripts/paper_daily.sh" in line
