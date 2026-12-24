"""단계 게이트 — 앞 단계 증거가 없으면 뒤 단계는 돌지 않는다.

연구마다 덧붙이기 전용 원장 ``research/logs/<study>/PIPELINE.jsonl`` 을 둔다. 한 줄이 단계 사건 하나다.
규칙의 이유와 범위는 ``docs/PIPELINE.md``, 결정 기록은 ``docs/superpowers/specs/2026-11-02-pipeline-gate.md``.

- 유효 상태는 ``pass``·``fail``·``skip``·``stale``·``pending`` 다. ``pass``·``skip`` 만 뒤를 연다.
- ``stale``: 앞 단계가 더 나중에 다시 적혔거나(되돌아가기), 증거 파일이 없거나 해시가 어긋났다.
- 원장은 해시 체인(`sha`·`prev`)이고, 읽을 때 행 규칙을 다시 검사한다. 손상은 조용히 건너뛰지 않고 막는다
  — ``TRIALS.jsonl`` 처럼 손상 줄을 무시하면 fail 한 줄이 사라져 게이트가 열린다.

게이트는 판정기가 아니다(GUARDRAILS §8). 기록의 순서와 증거 해시만 보고, 증거가 무엇을 말하는지는 읽지 않는다.
표준 라이브러리만 쓴다(`scripts/check_guardrails.py` 가 읽는다).
"""

from __future__ import annotations

import errno
import functools
import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Iterator, ParamSpec, TypeVar

from swing_it._jsonl import end_last_line
from swing_it.pipeline.stages import Stage

try:
    import fcntl
except ImportError:                             # Windows — 원장 잠금 없이 돈다(_ledgers_locked)
    fcntl = None  # type: ignore[assignment]

_P = ParamSpec("_P")
_R = TypeVar("_R")

__all__ = [
    "APPROVAL_MAX_AGE_DAYS",
    "APPROVAL_MAX_TERM_DAYS",
    "BACKFILL_CUTOFF",
    "LEDGER_NAME",
    "MONITORING_MAY_PRECEDE",
    "NOT_SKIPPABLE",
    "RESULT_STAGES",
    "LedgerCorrupt",
    "RecordRejected",
    "StageGateError",
    "StageState",
    "event_sha",
    "ledger_path",
    "list_studies",
    "read_events",
    "record_stage",
    "require_execution_approval",
    "require_stage",
    "sha256_file",
    "sha256_text",
    "study_states",
    "verify",
]

LEDGER_NAME = "PIPELINE.jsonl"
STATUSES = ("pass", "fail", "skip")
OPEN_STATUSES = ("pass", "skip")
#: 결과를 주장하는 단계 — pass 에 검증 문서가 필요하다.
RESULT_STAGES = frozenset({Stage.ALPHA_VALIDATION, Stage.FORECAST, Stage.BACKTEST})
#: 일부러 안 써도 되는 단계와 달리, 없으면 판정 자체가 거짓이 되는 단계.
NOT_SKIPPABLE = frozenset({Stage.UNIVERSE, Stage.DATA, Stage.ALPHA, Stage.COSTS, Stage.BACKTEST})
#: 페이퍼 북 모니터링은 판정을 기다리지 않는다 — 11단계는 이 두 단계가 pending 이어도 열린다. fail·stale 은 막는다.
MONITORING_MAY_PRECEDE = frozenset({Stage.BACKTEST, Stage.EXECUTION})
#: 소급 기록(``backfill``)은 게이트가 생기기 전 작업에만 있다. 이 날짜까지 적힌 줄을 읽기만 하고 새로 적는 길은 없다.
BACKFILL_CUTOFF = "2026-11-02"
#: 승인은 들은 지 이 일수 안에 적는다. 오래된 말을 끌어다 쓰지 못하게 한다.
APPROVAL_MAX_AGE_DAYS = 14
#: 승인의 만료는 승인일에서 이 일수 안이다. 그 뒤는 다시 묻는다.
APPROVAL_MAX_TERM_DAYS = 92

_STUDY = re.compile(r"[a-z][a-z0-9_]*\Z")
_VERIFIED_DOC = re.compile(r"(.+_verified|REVIEW_.+)\.md\Z")
_REVIEW_MARK = re.compile(r"리뷰|review", re.IGNORECASE)
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_KST = timezone(timedelta(hours=9))


def _now() -> datetime:
    """지금 시각(KST). 테스트가 monkeypatch 로 바꾼다.

    Returns:
        시간대가 붙은 현재 시각.
    """
    return datetime.now(_KST)


def _strict_day(value: Any) -> "date | None":
    """YYYY-MM-DD 만 받는다. ``date.fromisoformat`` 은 ``20261102``·``2026-W45-1`` 도 받는다.

    Args:
        value: 날짜 문자열이길 기대하는 임의의 값.

    Returns:
        정확히 YYYY-MM-DD 인 유효한 날짜면 ``date``, 아니면 ``None``.
    """
    if not isinstance(value, str) or not _ISO_DAY.match(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


class StageGateError(RuntimeError):
    """앞 단계가 열리지 않아 이 단계를 돌 수 없다. ``blockers`` 에 막은 단계들이 있다.

    Attributes:
        blockers: 막은 단계들의 상태(없으면 빈 튜플).
    """

    def __init__(self, message: str, blockers: "Iterable[StageState]" = ()) -> None:
        """오류 문장과 막은 단계들을 받는다.

        Args:
            message: 오류 문장.
            blockers: 막은 단계들의 상태.
        """
        super().__init__(message)
        self.blockers = tuple(blockers)


class RecordRejected(StageGateError):
    """규칙에 어긋나는 기록이라 적지 않았다."""


class LedgerCorrupt(StageGateError):
    """원장이 손상됐다. 복구 전까지 이 연구의 모든 단계가 막힌다."""


@dataclass(frozen=True)
class StageState:
    """한 단계의 유효 상태. ``why`` 는 stale 등의 이유, ``event`` 는 그 단계의 최신 줄.

    Attributes:
        stage: 단계.
        status: ``pass``·``fail``·``skip``·``stale``·``pending`` 중 하나.
        event: 그 단계의 최신 원장 줄. 기록이 없으면 ``None``.
        why: stale 등의 이유 문장들.
    """

    stage: Stage
    status: str
    event: "dict[str, Any] | None" = None
    why: tuple[str, ...] = ()

    @property
    def open(self) -> bool:
        """뒤 단계를 여는 상태(``pass``·``skip``)인지.

        Returns:
            열려 있으면 ``True``.
        """
        return self.status in OPEN_STATUSES

    def describe(self) -> str:
        """사람이 읽는 한 줄 설명. 이유가 있으면 이유를, 없으면 기록의 사유를 붙인다.

        Returns:
            ``"9단계 백테스트: stale — ..."`` 같은 문장.
        """
        reason = (self.event or {}).get("reason") or ""
        detail = "; ".join(self.why) or reason
        return f"{self.stage.label}: {self.status}" + (f" — {detail}" if detail else "")


def _repo_root() -> Path:
    """이 패키지가 든 레포의 루트.

    Returns:
        ``src/swing_it/pipeline/gate.py`` 에서 세 단계 위 폴더.
    """
    return Path(__file__).resolve().parents[3]


def _root(root: "Path | str | None") -> Path:
    """명시한 루트, 없으면 이 패키지가 든 레포의 루트.

    Args:
        root: 레포 루트. ``None`` 이면 :func:`_repo_root`.

    Returns:
        레포 루트 경로.
    """
    # 호출 시점에 찾는다 — 테스트가 monkeypatch 로 바꿀 수 있어야 한다(diagnostics.trials 와 같다).
    return Path(root) if root is not None else _repo_root()


def _check_study(study: str) -> str:
    """연구 이름이 소문자·숫자·밑줄인지 본다(원장 경로가 레포 밖으로 새지 않게).

    Args:
        study: 연구 이름.

    Returns:
        받은 이름 그대로.

    Raises:
        StageGateError: 이름이 문자열이 아니거나 규칙에 어긋날 때.
    """
    if not isinstance(study, str) or not _STUDY.match(study):
        raise StageGateError(f"연구 이름은 소문자·숫자·밑줄만 쓴다: {study!r}")
    return study


def _parse_stage(stage: Any, *, exc: type[StageGateError] = StageGateError) -> Stage:
    """:meth:`Stage.parse` 의 ``ValueError`` 를 게이트 오류로 바꾼다.

    Args:
        stage: 단계 번호·이름·``Stage``.
        exc: 모르는 단계일 때 올릴 예외 클래스.

    Returns:
        해당 ``Stage``.

    Raises:
        StageGateError: 모르는 단계일 때(``exc`` 로 준 하위 클래스).
    """
    try:
        return Stage.parse(stage)
    except ValueError as e:
        raise exc(str(e)) from None


def ledger_path(study: str, *, root: "Path | str | None" = None) -> Path:
    """``research/logs/<study>/PIPELINE.jsonl`` 경로(파일이 없어도 경로만 반환).

    Args:
        study: 연구 이름.
        root: 레포 루트. ``None`` 이면 이 패키지가 든 레포.

    Returns:
        원장 파일 경로.

    Raises:
        StageGateError: 연구 이름이 규칙에 어긋날 때.
    """
    return _root(root) / "research" / "logs" / _check_study(study) / LEDGER_NAME


def list_studies(*, root: "Path | str | None" = None) -> list[str]:
    """원장이 있는 연구 이름들.

    Args:
        root: 레포 루트. ``None`` 이면 이 패키지가 든 레포.

    Returns:
        정렬된 연구 이름 목록.
    """
    return sorted(p.parent.name for p in (_root(root) / "research" / "logs").glob(f"*/{LEDGER_NAME}"))


def sha256_text(text: str) -> str:
    """UTF-8 문자열의 SHA-256.

    Args:
        text: 해시할 문자열.

    Returns:
        16진 다이제스트.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """파일 바이트의 SHA-256.

    Args:
        path: 파일 경로.

    Returns:
        16진 다이제스트.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def event_sha(ev: dict[str, Any]) -> str:
    """줄 내용의 해시(``sha`` 필드 제외). 다음 줄의 ``prev`` 가 이 값을 가리킨다.

    Args:
        ev: 원장 줄 하나.

    Returns:
        키를 정렬한 JSON 의 SHA-256.
    """
    body = {k: v for k, v in ev.items() if k != "sha"}
    return sha256_text(json.dumps(body, ensure_ascii=False, sort_keys=True))


# --- 행 규칙 — 기록할 때와 읽을 때 같은 함수를 쓴다 ----------------------------------------


def _approval_problem(approval: Any) -> "str | None":
    """승인 한 건의 모양: 날짜·사용자의 말·만료·금액 상한. 한 바구니로 좁히려면 ``basket_hash`` 를 적는다. 재사용은 만료·금액·바구니로만 제한한다.

    Args:
        approval: 승인 기록(``date``·``quote``·``expires``·``max_amount_krw``·선택 ``basket_hash``).

    Returns:
        첫 번째 문제 문장. 문제가 없으면 ``None``.
    """
    if not isinstance(approval, dict):
        return "사용자 승인 기록(날짜·인용)이 없다 — 추론하지 않는다"
    quote = approval.get("quote")
    if not isinstance(quote, str) or not quote.strip():
        return "사용자 승인 인용문이 비었다 — 사용자의 말을 그대로 적는다"
    day = _strict_day(approval.get("date"))
    if day is None:
        return f"사용자 승인 날짜가 YYYY-MM-DD 가 아니다: {approval.get('date')!r}"
    if day > _now().date():
        return f"사용자 승인 날짜가 미래다: {day}"
    expires = _strict_day(approval.get("expires"))
    if expires is None:
        return f"사용자 승인 만료일이 YYYY-MM-DD 가 아니다: {approval.get('expires')!r}"
    if expires < day or expires > day + timedelta(days=APPROVAL_MAX_TERM_DAYS):
        return f"사용자 승인 만료일 {expires} 는 승인일부터 {APPROVAL_MAX_TERM_DAYS}일 안이어야 한다"
    amount = approval.get("max_amount_krw")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0 < amount < float("inf"):
        return f"사용자 승인 금액 상한(max_amount_krw)은 양수여야 한다: {amount!r}"
    basket = approval.get("basket_hash")
    if basket is not None and (not isinstance(basket, str) or not basket.strip()):
        return "사용자 승인 바구니 해시가 비었다"
    return None


def _approval_timing_problem(ev: dict[str, Any], events: list[dict[str, Any]]) -> "str | None":
    """승인과 판정의 순서. 승인은 9단계 pass 날 이후의 말이고, 적는 날에서 :data:`APPROVAL_MAX_AGE_DAYS` 안이어야 한다(소급 승인 금지).

    승인 모양은 :func:`_event_problems` 가 먼저 본 뒤에 부른다.

    Args:
        ev: 새로 적거나 읽은 줄.
        events: 그 줄 앞의 사건들(순서대로).

    Returns:
        문제 문장. 10단계 pass 가 아니거나 문제가 없으면 ``None``.
    """
    if ev.get("status") != "pass" or ev.get("stage") != int(Stage.EXECUTION):
        return None
    day = date.fromisoformat(ev["approval"]["date"])
    verdict = next((e for e in reversed(events) if e["stage"] == int(Stage.BACKTEST) and e["status"] == "pass"), None)
    if verdict is not None and day < date.fromisoformat(verdict["ts"][:10]):
        return f"승인 {day} 가 9단계 pass({verdict['ts'][:10]})보다 앞선다 — 판정을 보기 전의 말이다"
    age = (date.fromisoformat(str(ev["ts"])[:10]) - day).days
    if age > APPROVAL_MAX_AGE_DAYS:
        return f"승인 {day} 뒤 {age}일이 지났다({APPROVAL_MAX_AGE_DAYS}일 안에 적는다) — 다시 묻는다"
    return None


def _backfill_problem(backfill: Any, stage: Stage, written: str) -> "str | None":
    """소급 기록(``backfill``) 필드의 규칙. 게이트 이전 작업에만, 10단계는 쓸 수 없다.

    Args:
        backfill: 줄의 ``backfill`` 값(소급 날짜). ``None`` 이면 소급 기록이 아니다.
        stage: 줄의 단계.
        written: 줄이 적힌 시각(ISO 문자열).

    Returns:
        문제 문장. 문제가 없으면 ``None``.
    """
    if backfill is None:
        return None
    if stage is Stage.EXECUTION:
        return "10단계는 소급 기록을 쓸 수 없다 — 승인은 추론하지 않는다"
    day = _strict_day(backfill)
    if day is None:
        return f"소급 기록 날짜가 YYYY-MM-DD 가 아니다: {backfill!r}"
    if day > date.fromisoformat(BACKFILL_CUTOFF):
        return f"소급 기록은 게이트 이전 작업(≤ {BACKFILL_CUTOFF})에만 쓴다: {day}"
    if written[:10] > BACKFILL_CUTOFF:
        return f"소급 기록은 {BACKFILL_CUTOFF} 까지만 적는다 — {written[:10]} 에 옛 날짜로 적으면 순서 검사를 피한다"
    return None


def _shape_problems(ev: dict[str, Any]) -> list[str]:
    """파일에서 읽은 줄의 모양. 어긋난 줄을 규칙 검사로 넘기면 예외로 죽어 원인이 가려진다.

    Args:
        ev: 파일에서 읽은 줄.

    Returns:
        모양 문제 문장들(첫 문제에서 멈춘다). 정상이면 빈 목록.
    """
    if not isinstance(ev.get("stage"), int):
        return [f"stage 가 정수가 아니다: {ev.get('stage')!r}"]
    if _strict_day(str(ev.get("ts"))[:10]) is None:
        return [f"ts 가 날짜로 시작하지 않는다: {ev.get('ts')!r}"]
    if not isinstance(ev.get("evidence"), list):
        return ["evidence 가 목록이 아니다"]
    bad = [r for r in _refs(ev) if not (isinstance(r, dict) and isinstance(r.get("path"), str)
                                   and isinstance(r.get("sha256"), str))]
    return [f"증거 참조 모양이 어긋난다: {bad}"] if bad else []


def _event_problems(ev: dict[str, Any]) -> list[str]:
    """줄 하나만 보고 판단할 수 있는 규칙 위반들.

    기록할 때(초안)와 읽을 때 같은 함수를 쓴다.

    Args:
        ev: 원장 줄 또는 기록 초안.

    Returns:
        규칙 위반 문장들. 정상이면 빈 목록.
    """
    try:
        stage = Stage.parse(ev.get("stage"))
    except ValueError as e:
        return [str(e)]
    status = ev.get("status")
    if status not in STATUSES:
        return [f"status 는 {STATUSES} 중 하나여야 한다: {status!r}"]
    out: list[str] = []
    reason = ev.get("reason")
    has_reason = isinstance(reason, str) and bool(reason.strip())
    if not has_reason:
        out.append(f"{status} 에는 사유가 필요하다")
    if status == "skip" and stage in NOT_SKIPPABLE:
        out.append(f"{stage.label} 은 건너뛸 수 없다 — 없으면 판정 자체가 거짓이 된다")
    if status == "skip" and stage is Stage.ALPHA_VALIDATION and not ev.get("evidence"):
        out.append("4단계 skip 에는 왜 건너뛰는지를 적은 증거 파일이 필요하다 — 신호 검증을 사유 한 줄로 건너뛰지 않는다")
    if status == "pass":
        if not ev.get("evidence"):
            out.append("pass 에는 증거 파일이 필요하다")
        if stage in RESULT_STAGES and not _is_verified_name((ev.get("reviewer") or {}).get("path")):
            out.append(f"{stage.label} 의 pass 에는 검증 문서(*_verified.md·REVIEW_*.md) 참조가 필요하다")
    if status == "pass" and stage is Stage.EXECUTION:
        problem = _approval_problem(ev.get("approval"))
        if problem:
            out.append(problem)
        if not ev.get("forward_evidence"):
            out.append("10단계 pass 에는 전진 페이퍼 결과 증거가 필요하다")
    if stage is not Stage.EXECUTION and (ev.get("approval") or ev.get("forward_evidence")):
        out.append("승인·전진 증거 필드는 10단계 전용이다")
    problem = _backfill_problem(ev.get("backfill"), stage, str(ev.get("ts") or _now().isoformat()))
    if problem:
        out.append(problem)
    return out


def _flip_problem(ev: dict[str, Any], events: list[dict[str, Any]]) -> "str | None":
    """fail 을 푸는 줄의 조건 — fail 은 **새 증거의** pass 로만 풀린다.

    이게 없으면 실패한 단계를 skip("안 쓰기로 함")으로 다시 적거나, 같은 산출물을 pass 로 적어 게이트를 열 수 있다.
    fail 은 증거 없이도 적히므로, fail 이 뒤집은 직전 pass 의 증거·검증 문서도 헌 것으로 친다.

    Args:
        ev: 새로 적거나 읽은 줄.
        events: 그 줄 앞의 사건들(순서대로).

    Returns:
        문제 문장. 풀 fail 이 없거나 새 증거·새 검증 문서로 푸는 pass 면 ``None``.
    """
    same_stage = [e for e in events if e["stage"] == ev["stage"]]
    fails = []
    for e in reversed(same_stage):                  # 마지막 pass·skip 뒤의 fail 전부
        if e["status"] != "fail":
            break
        fails.append(e)
    if not fails:
        return None
    before = same_stage[: len(same_stage) - len(fails)]
    overturned = fails + ([before[-1]] if before and before[-1]["status"] == "pass" else [])
    if ev["status"] == "skip":
        return "fail 은 새 pass 로만 풀린다 — skip 으로 덮을 수 없다"
    if ev["status"] == "pass":
        old = {r["sha256"] for e in overturned for r in _refs(e)}
        if old and {r["sha256"] for r in ev["evidence"]} <= old:
            return "fail 과 같은 증거로 pass 를 적을 수 없다 — 새 증거가 필요하다"
        reviewer = ev.get("reviewer")
        if reviewer and reviewer["sha256"] in {e["reviewer"]["sha256"] for e in overturned if e.get("reviewer")}:
            return "fail 을 판정한 검증 문서로 pass 를 적을 수 없다 — 새 검증 문서가 필요하다"
    return None


def _blockers(states: "list[StageState]", target: Stage) -> "list[StageState]":
    """``target`` 앞에서 막고 있는 단계들. 11단계 모니터링만 9·10 의 pending 을 기다리지 않는다.

    Args:
        states: 단계별 유효 상태.
        target: 돌리려는 단계.

    Returns:
        ``target`` 보다 앞이면서 열리지 않은 단계들의 상태.
    """
    out = []
    for st in states:
        if st.stage >= target or st.open:
            continue
        if target is Stage.ATTRIBUTION and st.stage in MONITORING_MAY_PRECEDE and st.status == "pending":
            continue
        out.append(st)
    return out


def _is_verified_name(path: Any) -> bool:
    """검증 문서 이름(``*_verified.md``·``REVIEW_*.md``)인지.

    Args:
        path: 검증 문서 경로이길 기대하는 값.

    Returns:
        문자열이고 파일 이름이 규칙에 맞으면 ``True``.
    """
    return isinstance(path, str) and bool(_VERIFIED_DOC.match(PurePosixPath(path).name))


def _refs(ev: dict[str, Any]) -> list[dict[str, str]]:
    """이 줄이 해시로 묶은 파일 전부.

    Args:
        ev: 원장 줄.

    Returns:
        증거·검증 문서·전진 증거 참조(``{"path", "sha256"}``) 목록.
    """
    out = list(ev.get("evidence") or [])
    for key in ("reviewer", "forward_evidence"):
        if ev.get(key) is not None:     # 빈 값도 싣는다. 모양 검사가 잡아야 한다
            out.append(ev[key])
    return out


def _file_problems(ev: dict[str, Any], root: Path) -> list[str]:
    """줄이 참조한 파일이 있고 해시가 맞는지 본다.

    Args:
        ev: 원장 줄.
        root: 레포 루트.

    Returns:
        없는 파일·어긋난 해시 문장들. 정상이면 빈 목록.
    """
    out = []
    for ref in _refs(ev):
        path = root / ref["path"]
        if not path.is_file():
            out.append(f"증거 파일이 없다: {ref['path']}")
        elif sha256_file(path) != ref["sha256"]:
            out.append(f"증거 해시가 어긋난다: {ref['path']}")
    return out


# --- 상태 접기 ------------------------------------------------------------------------


def _states(events: list[dict[str, Any]], root: "Path | None") -> list[StageState]:
    """사건 열을 단계별 유효 상태로 접는다. ``root`` 가 ``None`` 이면 파일은 보지 않는다.

    Args:
        events: 검사를 마친 원장 사건들(순서대로).
        root: 증거 파일을 다시 볼 레포 루트. ``None`` 이면 해시를 보지 않는다.

    Returns:
        단계 1~11 순서의 유효 상태. 기록이 없는 단계는 ``pending``.
    """
    latest: dict[Stage, tuple[int, dict[str, Any]]] = {}
    for i, ev in enumerate(events):
        latest[Stage(ev["stage"])] = (i, ev)
    out = []
    for stage in Stage:
        if stage not in latest:
            out.append(StageState(stage, "pending"))
            continue
        i, ev = latest[stage]
        status, why = ev["status"], []
        # 4단계 skip 도 신호에 묶인 결정이다. 신호를 다시 적으면 건너뛸지부터 다시 정한다.
        if status == "pass" or (status == "skip" and stage is Stage.ALPHA_VALIDATION):
            redone = sorted({Stage(e["stage"]) for e in events[i + 1:] if e["stage"] < stage})
            why += [f"{s.label} 이 더 나중에 다시 기록됐다" for s in redone]
        if root is not None:
            why += _file_problems(ev, root)
        # fail 은 그 단계의 새 pass 로만 풀린다 — stale 로 흐리지 않는다. 증거 문제는 why 와 verify 에 남는다.
        if why and status != "fail":
            status = "stale"
        out.append(StageState(stage, status, ev, tuple(why)))
    return out


def read_events(study: str, *, root: "Path | str | None" = None) -> list[dict[str, Any]]:
    """원장 전체를 순서대로 읽고 체인·행 규칙·순서를 검사한다. 어긋나면 :class:`LedgerCorrupt`.

    Args:
        study: 연구 이름.
        root: 레포 루트. ``None`` 이면 이 패키지가 든 레포.

    Returns:
        원장 사건들(순서대로). 원장이 없으면 빈 목록.

    Raises:
        LedgerCorrupt: JSON·체인·행 규칙·fail 풀기·승인 순서·단계 순서 중 하나라도 어긋날 때.
        StageGateError: 연구 이름이 규칙에 어긋날 때.
    """
    path = ledger_path(study, root=root)
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    prev: "str | None" = None
    # splitlines 를 쓰지 않는다 — 인용문의 U+2028 이 JSON 에 그대로 적혀 한 줄이 둘로 쪼개지면 원장 전체가 막힌다.
    lines = path.read_text(encoding="utf-8").split("\n")
    for n, raw in enumerate(lines[:-1] if lines[-1] == "" else lines, 1):
        where = f"{path.name}:{n}"
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LedgerCorrupt(f"{study} 원장 손상 {where}: JSON 이 아니다 ({e})") from None
        if not isinstance(ev, dict):
            raise LedgerCorrupt(f"{study} 원장 손상 {where}: 사건 줄이 아니다")
        if ev.get("sha") != event_sha(ev):
            raise LedgerCorrupt(f"{study} 원장 손상 {where}: 줄 해시가 어긋난다(체인) — 손으로 고쳤다")
        if ev.get("prev") != prev:
            raise LedgerCorrupt(f"{study} 원장 손상 {where}: 체인이 끊겼다 — 줄이 빠졌거나 순서가 바뀌었다")
        if ev.get("study") != study:
            raise LedgerCorrupt(f"{study} 원장 손상 {where}: 다른 연구의 줄이다 ({ev.get('study')!r})")
        problems = _shape_problems(ev) or _event_problems(ev)
        if problems:
            raise LedgerCorrupt(f"{study} 원장 손상 {where}: " + "; ".join(problems))
        problem = _flip_problem(ev, events) or _approval_timing_problem(ev, events)
        if problem:
            raise LedgerCorrupt(f"{study} 원장 손상 {where}: {problem}")
        stage = Stage(ev["stage"])
        if ev["status"] in OPEN_STATUSES and ev.get("backfill") is None:
            shut = _blockers(_states(events, None), stage)
            if shut:
                names = ", ".join(st.stage.label for st in shut)
                raise LedgerCorrupt(f"{study} 원장 손상 {where}: 앞 단계({names})가 안 열렸는데 {ev['status']} 이 적혔다")
        events.append(ev)
        prev = ev["sha"]
    return events


def study_states(study: str, *, root: "Path | str | None" = None) -> list[StageState]:
    """단계 1~11 의 유효 상태. 증거 해시까지 다시 본다.

    Args:
        study: 연구 이름.
        root: 레포 루트. ``None`` 이면 이 패키지가 든 레포.

    Returns:
        단계 1~11 순서의 유효 상태.

    Raises:
        LedgerCorrupt: 원장이 손상됐을 때.
        StageGateError: 연구 이름이 규칙에 어긋날 때.
    """
    return _states(read_events(study, root=root), _root(root))


# --- 정문 ------------------------------------------------------------------------------


def require_stage(study: str, stage: "Stage | int | str", *, root: "Path | str | None" = None) -> list[StageState]:
    """``stage`` 를 돌려도 되는지 본다. 앞 단계 중 하나라도 pass·skip 이 아니면 :class:`StageGateError`.

    러너는 데이터를 읽기 전에 ``require_stage(*PIPELINE)`` 을 부른다. 자기 단계의 fail 은 막지 않는다 — 다시 돌려야
    새 pass 를 얻는다. 11단계만 예외다: 9·10 이 pending 이어도 열린다(전진 중인 페이퍼 북 모니터링).

    Args:
        study: 연구 이름.
        stage: 돌리려는 단계(번호·이름·``Stage``).
        root: 레포 루트. ``None`` 이면 이 패키지가 든 레포.

    Returns:
        단계 1~11 의 유효 상태.

    Raises:
        StageGateError: 모르는 단계, 잘못된 연구 이름, 또는 앞 단계가 열리지 않았을 때(``blockers`` 에 막은 단계).
        LedgerCorrupt: 원장이 손상됐을 때.
    """
    target = _parse_stage(stage)
    states = study_states(study, root=root)     # 연구 이름은 원장 경로를 만들 때 본다
    blockers = _blockers(states, target)
    if blockers:
        lines = "\n".join("  - " + st.describe() for st in blockers)
        raise StageGateError(
            f"{study}: {target.label} 을 돌 수 없다. 앞 단계가 열리지 않았다:\n{lines}\n"
            f"상태: python -m swing_it.pipeline status {study} (docs/PIPELINE.md)",
            blockers,
        )
    return states


def require_execution_approval(study: str, *, amount_krw: float, basket_hash: "str | None" = None,
                               root: "Path | str | None" = None) -> dict[str, Any]:
    """주문 경로의 정문. 10단계 자체의 유효한 pass(사용자 승인·전진 증거)가 있어야 승인 기록을 돌려준다.

    ``require_stage(study, 10)`` 은 1~9 단계만 본다. 그것만으로는 승인 없이 주문이 나갈 수 있다. 만료가 지났거나, ``amount_krw`` 가 상한을 넘거나,
    승인이 한 바구니로 좁혀졌는데 ``basket_hash`` 가 다르면 막는다. 금액은 필수다 — 빠뜨리면 상한이 장식이 된다.

    **이 함수는 부른 코드만 막는다.** scalp-it·daytrade-it 의 주문 코드와 fcs ``sw-live`` 는 부르지 않는다(``docs/PIPELINE.md``).

    Args:
        study: 연구 이름.
        amount_krw: 이번 주문 금액(원). 승인 상한과 비교한다.
        basket_hash: 이번 주문 바구니의 해시. 승인이 바구니로 좁혀졌으면 같아야 한다.
        root: 레포 루트. ``None`` 이면 이 패키지가 든 레포.

    Returns:
        10단계 최신 pass 줄의 승인 기록(사본).

    Raises:
        StageGateError: 1~9 단계가 안 열렸거나, 10단계 pass 가 없거나, 승인이 만료됐거나, 금액이 상한을 넘거나,
            바구니가 다를 때.
        LedgerCorrupt: 원장이 손상됐을 때.
    """
    states = require_stage(study, Stage.EXECUTION, root=root)
    state = next(st for st in states if st.stage is Stage.EXECUTION)
    if state.status != "pass":
        raise StageGateError(f"{study}: 주문 실행 승인이 없다 — {state.describe()}", [state])
    approval = dict(state.event["approval"])
    if _now().date() > date.fromisoformat(approval["expires"]):
        raise StageGateError(f"{study}: 승인이 만료됐다({approval['expires']}) — 다시 묻고 새로 적는다", [state])
    if not amount_krw <= approval["max_amount_krw"]:
        raise StageGateError(f"{study}: 주문 금액 {amount_krw} 가 승인 상한 {approval['max_amount_krw']} 를 넘는다", [state])
    if approval.get("basket_hash") is not None and basket_hash != approval["basket_hash"]:
        raise StageGateError(f"{study}: 승인한 바구니({approval['basket_hash']})가 아니다: {basket_hash!r}", [state])
    return approval


def _ref(path: Any, root: Path) -> dict[str, str]:
    """증거 파일 하나를 레포 상대 경로와 해시로 묶는다.

    Args:
        path: 레포 상대 경로.
        root: 레포 루트.

    Returns:
        ``{"path": 상대 경로, "sha256": 해시}``.

    Raises:
        RecordRejected: 절대 경로이거나 ``..`` 를 담았거나 파일이 없을 때.
    """
    rel = PurePosixPath(str(path))
    if rel.is_absolute() or ".." in rel.parts:
        raise RecordRejected(f"증거 경로는 레포 안의 상대경로여야 한다: {path}")
    target = root / rel
    if not target.is_file():
        raise RecordRejected(f"증거 파일이 없다: {path}")
    return {"path": rel.as_posix(), "sha256": sha256_file(target)}


def _git_sha(root: Path) -> str:
    """레포의 HEAD 커밋.

    Args:
        root: 레포 루트.

    Returns:
        커밋 해시. git 을 못 부르거나 출력이 비면 ``"unknown"``.
    """
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return r.stdout.strip() or "unknown"


@contextmanager
def _ledgers_locked(root: Path) -> Iterator[None]:
    """``research/logs`` 의 원장 쓰기를 한 번에 하나로 묶는다(``flock``, 프로세스가 죽으면 커널이 푼다).

    끝 줄을 읽고 덧붙이는 사이에 다른 프로세스가 끼면 같은 ``prev`` 로 두 줄이 생겨 원장이 :class:`LedgerCorrupt` 가
    된다. 원장은 손으로 고치지 않으니 복구할 길이 없다. 원장 파일이 아니라 폴더에 거는 까닭: 첫 줄 전에는 원장이 없고,
    잠그려고 빈 원장을 먼저 만들면 거부된 기록이 빈 원장을 남긴다. ``fcntl`` 이 없는 플랫폼(Windows)에서는 잠그지 않는다.

    Args:
        root: 레포 루트.
    """
    if fcntl is None:
        yield
        return
    logs = root / "research" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    fd = os.open(logs, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)                            # 닫으면 잠금도 풀린다


def _one_writer(fn: "Callable[_P, _R]") -> "Callable[_P, _R]":
    """읽기부터 덧붙이기까지를 :func:`_ledgers_locked` 안에서 돌린다. 본문을 들여쓰지 않으려고 장식자로 건다.

    Args:
        fn: ``root`` 키워드를 받는 원장 쓰기 함수.

    Returns:
        같은 서명의 잠긴 함수.
    """
    @functools.wraps(fn)
    def locked(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with _ledgers_locked(_root(kwargs.get("root"))):
            return fn(*args, **kwargs)
    return locked


@_one_writer
def record_stage(
    study: str,
    stage: "Stage | int | str",
    status: str,
    *,
    evidence: Iterable[str] = (),
    reviewer: "str | None" = None,
    reason: str = "",
    data_fingerprint: "str | None" = None,
    approval: "dict[str, Any] | None" = None,
    forward_evidence: "str | None" = None,
    root: "Path | str | None" = None,
) -> dict[str, Any]:
    """단계 사건 한 줄을 덧붙인다. 규칙에 어긋나면 적지 않고 :class:`RecordRejected`.

    pass·skip 은 앞 단계가 열려 있어야 적힌다. fail 은 언제든 적힌다(더 막는 쪽이고, 늦게 드러난 실패를 적을 길이
    있어야 한다).

    Args:
        study: 연구 이름.
        stage: 단계(번호·이름·``Stage``).
        status: ``pass``·``fail``·``skip`` 중 하나.
        evidence: 증거 파일들의 레포 상대 경로.
        reviewer: 검증 문서(``*_verified.md``·``REVIEW_*.md``)의 레포 상대 경로.
        reason: 사유. 모든 상태에 필요하다.
        data_fingerprint: 데이터 지문(그대로 싣는다).
        approval: 10단계 pass 의 사용자 승인 기록(``date``·``quote``·``expires``·``max_amount_krw``·선택 ``basket_hash``).
        forward_evidence: 10단계 pass 의 전진 페이퍼 결과 파일 경로.
        root: 레포 루트. ``None`` 이면 이 패키지가 든 레포.

    Returns:
        원장에 덧붙인 줄(``sha`` 포함).

    Raises:
        RecordRejected: 모르는 단계, 행 규칙 위반, 앞 단계 미개방, 증거 파일 문제, 리뷰 흔적 없는 검증 문서,
            fail 풀기·승인 순서 위반일 때.
        LedgerCorrupt: 기존 원장이 손상됐을 때(손상된 원장에는 덧붙이지 않는다).
        StageGateError: 연구 이름이 규칙에 어긋날 때.
    """
    target = _parse_stage(stage, exc=RecordRejected)
    base = _root(root)
    events = read_events(study, root=base)      # 손상된 원장에는 덧붙이지 않는다. 연구 이름도 여기서 본다

    # 파일을 읽기 전에 행 규칙부터 본다 — 사유·승인 누락이 "파일 없음" 뒤에 숨지 않게.
    draft: dict[str, Any] = {
        "stage": int(target), "status": status, "reason": reason, "approval": approval,
        "evidence": list(evidence),
        "reviewer": {"path": reviewer} if reviewer else None,
        "forward_evidence": {"path": forward_evidence} if forward_evidence else None,
        "ts": _now().isoformat(timespec="seconds"),
    }
    problems = _event_problems(draft)
    if problems:
        raise RecordRejected(f"{study} {target.label} {status} 거부: " + "; ".join(problems))

    if status in OPEN_STATUSES:
        shut = _blockers(_states(events, base), target)
        if shut:
            lines = ", ".join(st.describe() for st in shut)
            raise RecordRejected(f"{study} {target.label} {status} 거부: 앞 단계가 안 열렸다 — {lines}")

    refs = [_ref(p, base) for p in draft["evidence"]]
    review = _ref(reviewer, base) if reviewer else None
    if review is not None and not _REVIEW_MARK.search((base / review["path"]).read_text(encoding="utf-8")):
        raise RecordRejected(f"검증 문서에 리뷰 흔적이 없다: {review['path']}")
    forward = _ref(forward_evidence, base) if forward_evidence else None

    path = ledger_path(study, root=base)
    ev: dict[str, Any] = {
        "study": study,
        "stage": int(target),
        "stage_name": target.ko,
        "status": status,
        "evidence": refs,
        "reviewer": review,
        "approval": approval if approval else None,
        "forward_evidence": forward,
        "data_fingerprint": data_fingerprint,
        "reason": reason,
        "backfill": None,
        "git_sha": _git_sha(base),
        "ts": draft["ts"],
        "prev": events[-1]["sha"] if events else None,
    }
    problem = _flip_problem(ev, events) or _approval_timing_problem(ev, events)
    if problem:
        raise RecordRejected(f"{study} {target.label} {status} 거부: {problem}")
    ev["sha"] = event_sha(ev)
    path.parent.mkdir(parents=True, exist_ok=True)
    end_last_line(path)
    line = (json.dumps(ev, ensure_ascii=False, sort_keys=True) + "\n").encode()
    with path.open("ab", buffering=0) as f:
        size = f.seek(0, os.SEEK_END)
        try:
            if f.write(line) != len(line):
                raise OSError(errno.ENOSPC, "원장 줄이 다 써지지 않았다", str(path))
            os.fsync(f.fileno())
        except BaseException:
            f.truncate(size)    # 반쪽 줄이 남으면 원장 전체가 LedgerCorrupt 로 막히고, 손으로 고칠 수도 없다
            raise
    return ev


def verify(study: "str | None" = None, *, root: "Path | str | None" = None) -> list[str]:
    """체인·행 규칙·최신 줄의 증거 해시를 다시 본다. 문제 문장 목록을 돌려준다(비었으면 정상).

    되돌아가기로 생긴 stale 은 문제가 아니다 — 허용된 절차다. 옛 줄의 증거는 대체됐으니 보지 않는다.

    Args:
        study: 연구 이름. ``None`` 이면 원장이 있는 연구 전부.
        root: 레포 루트. ``None`` 이면 이 패키지가 든 레포.

    Returns:
        문제 문장들. 원장 손상은 예외 대신 문장으로 싣는다.

    Raises:
        StageGateError: 명시한 연구 이름이 규칙에 어긋날 때.
    """
    base = _root(root)
    out: list[str] = []
    for name in ([study] if study is not None else list_studies(root=base)):
        try:
            events = read_events(name, root=base)
        except LedgerCorrupt as e:
            out.append(str(e))
            continue
        for st in _states(events, base):
            if st.event is not None:
                out += [f"{name} {st.stage.label}: {p}" for p in _file_problems(st.event, base)]
    return out
