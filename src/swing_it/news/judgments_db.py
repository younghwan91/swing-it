"""기사 LLM 판정 원장(quant-airflow ``judges`` · ``article_judgments``, migration 016) 읽기·쓰기.

판정의 정본은 DB 다. ``data/eval/judge_runs/`` 의 JSONL·상태 파일은 **작업 상태**(재개·재시도 건너뛰기)일 뿐이다.

규칙(016):

- judge 이름 하나 = 모델·system 프롬프트·user 템플릿·파라미터 한 벌. 한 글자라도 다르면 새 이름 —
  :func:`register_judge` 는 같은 이름이 다른 정의로 이미 있으면 :class:`JudgeCollision` 을 던진다.
- (기사, 종목, judge) 당 한 행. **성공 행은 덮어쓰지 않는다** — 실패 행(output NULL)만 나중 성공이 바꾼다
  (:func:`write_judgments` 의 ``ON CONFLICT ... WHERE article_judgments.output IS NULL``).
- 각 레포는 자기가 등록한(owner_repo) judge 의 행만 쓴다. 옛 파일의 일회성 이전만 예외이고, 그 사실을
  judge ``description`` 에 적는다(2026-10-09 ``v2-haiku45`` — daytrade-it 소유 — 를 한 번 이전했고, 2026-10-12
  quant-airflow 018 이 그 judge 를 ``legacy`` 스키마로 보관했다. swing-it 은 Haiku 5.5 judge 만 안다).

쌍 키 ``uuid|code`` 의 uuid 는 ``pair_key_article(news_articles.id)`` (uuid5) 라 거꾸로 풀 수 없다 —
:func:`key_map` 이 ``news_company_feed`` 에 있는 기사 id 전부로 역사전을 만든다. 못 푸는 키는 추측하지 않고
세어서 보고한다.

DSN 은 :func:`swing_it.storage.load_env_db` / ``KR_QUANT_DB`` 로만 읽고 어디에도 찍지 않는다.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from swing_it.news.prompt import (
    _MAX_OUTPUT_TOKENS,
    _SYSTEM,
    _USER_TEMPLATE,
    ADDENDUM_R3,
    system_with_addendum,
)
from swing_it.news.sweep import pair_key_article

OWNER = "swing-it"


class JudgeCollision(RuntimeError):
    """같은 judge 이름이 다른 정의(모델·system·user 템플릿·파라미터)로 이미 등록돼 있다."""


@dataclass(frozen=True)
class JudgeSpec:
    """judge 하나의 정의 — 모델·system 프롬프트·user 템플릿·파라미터 한 벌(``judges`` 행).

    Attributes:
        judge: judge 이름(원장 키). 정의가 한 글자라도 다르면 새 이름.
        model: 모델 id.
        system_prompt: system 프롬프트 평문.
        user_template: user 템플릿.
        params: 요청 파라미터(``max_tokens``·``thinking`` …). 해시에서 빠진다.
        output_schema: 출력 스키마 이름(예 ``v2``).
        owner_repo: 이 judge 의 행을 쓰는 레포.
        description: 사람용 설명(이전 이력 등). 정의 충돌 판정에는 쓰지 않는다.
    """

    judge: str
    model: str
    system_prompt: str
    user_template: str
    params: dict = field(hash=False)
    output_schema: str
    owner_repo: str
    description: str

    @property
    def system_sha256(self) -> str:
        """system 프롬프트의 sha256 hex(``judges.system_sha256``)."""
        return hashlib.sha256(self.system_prompt.encode()).hexdigest()

    def identity(self) -> tuple:
        """이름 충돌 판정에 쓰는 정의 — description·owner 는 빼고.

        Returns:
            (model, system sha256, user 템플릿, 정규화한 params JSON).
        """
        return (self.model, self.system_sha256, self.user_template, _canon(self.params))


def _canon(params: Mapping[str, Any]) -> str:
    """params 를 비교 가능한 정규 JSON(키 정렬, 공백 없음)으로.

    Args:
        params: 요청 파라미터.

    Returns:
        정규화한 JSON 문자열.
    """
    return json.dumps(params, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


# ``v2-haiku45`` (daytrade-it 운영 v2, Haiku 4.5 — 2026-10-09 swing-it 이 universe_v2 캐시를 한 번 이전)는
# 2026-10-12 Haiku 5.5 단일화로 quant-airflow migration 018 이 legacy.judges_haiku45 ·
# legacy.article_judgments_haiku45 로 옮기고 judges / article_judgments 에서 지웠다. 여기 정의를 다시 두지 않는다 —
# KNOWN_JUDGES 에 없으면 spec_for_request·import_legacy 어느 경로로도 judges 에 다시 등록되지 않는다.
# 손으로 JudgeSpec 을 만들어도 :func:`register_judge` 가 ARCHIVED_JUDGES 이름은 거절한다.
ARCHIVED_JUDGES = frozenset({"v2-haiku45"})

#: 스윙 2호 판정(사전등록 수정 1): 운영 v2 + "\n\n" + r3 보충, Haiku 5.5, 생각 끔.
V2R3_HAIKU55 = JudgeSpec(
    judge="v2r3-haiku55",
    model="claude-haiku-5-5",
    system_prompt=system_with_addendum(_SYSTEM, ADDENDUM_R3.strip()),
    user_template=_USER_TEMPLATE,
    params={"max_tokens": _MAX_OUTPUT_TOKENS, "thinking": {"type": "disabled"}},
    output_schema="v2",
    owner_repo=OWNER,
    description=(
        "swing-it 스윙 2호(뉴스 지속성) 판정 — 운영 v2 system + '\\n\\n' + 보충 r3"
        "(research/logs/news_persistence_swing/prompt_r3.txt), Haiku 5.5, thinking disabled, temperature 없음"
        "(모델이 받지 않는다). system 은 cache_control 블록으로 보내지만 모델 입력은 같다. "
        "1단계(2025-09~2026-02) 배치 캐시는 2026-10-09 이전(judged_at = 배치 제출 시각, exact FALSE)."
    ),
)

#: 운영 v2 그대로 Haiku 5.5, 생각 끔 — 2026-10-08 재파일럿(500쌍, 2026-04) 판정. 사전등록 수정 1 의 근거 자료.
V2_HAIKU55 = JudgeSpec(
    judge="v2-haiku55",
    model="claude-haiku-5-5",
    system_prompt=_SYSTEM,
    user_template=_USER_TEMPLATE,
    params={"max_tokens": _MAX_OUTPUT_TOKENS, "thinking": {"type": "disabled"}},
    output_schema="v2",
    owner_repo=OWNER,
    description=(
        "운영 v2 프롬프트 그대로 Haiku 5.5, thinking disabled, temperature 없음. 2026-10-08 재파일럿"
        "(2026-04 겹치는 500쌍, Haiku 4.5 와의 일치도) 배치 캐시를 2026-10-09 이전(judged_at = 배치 제출 시각, "
        "exact FALSE). 첫 파일럿(생각 기본값)은 정의를 고정할 수 없어 이전하지 않았다."
    ),
)

KNOWN_JUDGES = {s.judge: s for s in (V2R3_HAIKU55, V2_HAIKU55)}


def spec_for_request(model: str, system: str, params: Mapping[str, Any]) -> JudgeSpec:
    """요청 정의(모델·평문 system·파라미터) → 등록된 judge. 없으면 새 이름을 정해 등록하라고 실패한다.

    Args:
        model: 모델 id.
        system: system 프롬프트 평문.
        params: 요청 파라미터.

    Returns:
        :data:`KNOWN_JUDGES` 중 정의가 같은 것.

    Raises:
        JudgeCollision: 맞는 judge 가 없을 때.
    """
    want = (model, hashlib.sha256(system.encode()).hexdigest(), _USER_TEMPLATE, _canon(params))
    for spec in KNOWN_JUDGES.values():
        if spec.identity() == want:
            return spec
    raise JudgeCollision(
        f"요청 정의(model={model}, system sha256={want[1][:12]}…, params={want[3]})에 맞는 judge 가 없다 — "
        "새 judge 이름을 정의(JudgeSpec)하고 등록한 뒤 판정하라"
    )


# --- DB ----------------------------------------------------------------------------------


def register_judge(con: Any, spec: JudgeSpec) -> bool:
    """없으면 등록(True), 같은 정의로 있으면 그대로(False), 다른 정의로 있으면 :class:`JudgeCollision`.

    보관된 judge(:data:`ARCHIVED_JUDGES`)는 DB 를 묻기 전에 거절한다 — legacy 로 옮긴 이름을 되살리지 않는다.

    Args:
        con: DB 연결(등록하면 commit 한다).
        spec: 등록할 judge 정의.

    Returns:
        새로 등록했으면 True, 같은 정의로 이미 있으면 False.

    Raises:
        JudgeCollision: 보관된 이름이거나, 같은 이름이 다른 정의로 있을 때.
    """
    if spec.judge in ARCHIVED_JUDGES:
        raise JudgeCollision(f"judge {spec.judge!r} 는 보관됐다(legacy 스키마) — 다시 등록하지 않는다")
    cur = con.cursor()
    cur.execute(
        "SELECT model, system_sha256, user_template, params FROM judges WHERE judge = %s", (spec.judge,)
    )
    row = cur.fetchone()
    if row is not None:
        model, sha, user_template, params = row
        params = params if isinstance(params, dict) else json.loads(params)
        if (model, sha, user_template, _canon(params)) != spec.identity():
            raise JudgeCollision(f"judge {spec.judge!r} 가 다른 정의로 이미 등록돼 있다 — 새 이름을 써라")
        return False
    cur.execute(
        "INSERT INTO judges (judge, model, system_sha256, system_prompt, user_template, params, output_schema, "
        "owner_repo, description) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)",
        (spec.judge, spec.model, spec.system_sha256, spec.system_prompt, spec.user_template, _canon(spec.params),
         spec.output_schema, spec.owner_repo, spec.description),
    )
    con.commit()
    return True


_COLS = ("article_id", "code", "judge", "input_hash", "output", "error", "judged_at", "judged_at_exact", "batch_id",
         "input_tokens", "cache_creation_tokens", "cache_read_tokens", "output_tokens")

_UPSERT = (
    "INSERT INTO article_judgments (" + ", ".join(_COLS) + ") VALUES %s "
    "ON CONFLICT (article_id, code, judge) DO UPDATE SET "
    + ", ".join(f"{c} = EXCLUDED.{c}" for c in _COLS[3:])
    # 성공 행은 그대로. 실패 행은 성공으로, 또는 더 나중 시도의 실패로만 바뀐다(같은 행 재이전은 no-op — 멱등).
    + " WHERE article_judgments.output IS NULL"
    " AND (EXCLUDED.output IS NOT NULL OR EXCLUDED.judged_at > article_judgments.judged_at)"
    " RETURNING (xmax = 0) AS inserted"
)


def dedupe_rows(rows: Iterable[dict]) -> list[dict]:
    """같은 (기사, 종목, judge) 가 한 번에 두 번 오면 한 줄로 — 성공이 실패를 이기고, 같은 종류면 나중 것.

    (한 INSERT ... ON CONFLICT DO UPDATE 문은 같은 행을 두 번 건드릴 수 없다.)

    Args:
        rows: :data:`_COLS` 키의 dict 들.

    Returns:
        (article_id, code, judge) 당 한 줄(처음 나온 순서).
    """
    out: dict[tuple, dict] = {}
    for r in rows:
        pk = (r["article_id"], r["code"], r["judge"])
        prev = out.get(pk)
        if prev is None or not (prev.get("output") is not None and r.get("output") is None):
            out[pk] = r
    return list(out.values())


def write_judgments(con: Any, rows: Iterable[dict], page_size: int = 2000) -> dict[str, int]:
    """원장에 upsert. -> {"inserted", "updated", "unchanged"} (unchanged = 이미 성공 행이라 건드리지 않음).

    ``rows``: :data:`_COLS` 키의 dict. ``output`` 은 dict(JSONB) 또는 None, ``error`` 는 str 또는 None —
    정확히 하나만 None. 실패하면 롤백하고 예외를 그대로 올린다(파일만 성공한 척하지 않는다).

    Args:
        con: Postgres 연결(psycopg2).
        rows: 쓸 행들(:func:`judgment_row`). 같은 키는 :func:`dedupe_rows` 로 먼저 합친다.
        page_size: ``execute_values`` 한 번에 보내는 행 수.

    Returns:
        ``{"inserted": n, "updated": n, "unchanged": n}``.

    Raises:
        ValueError: 어떤 행이 output/error 를 둘 다 갖거나 둘 다 없을 때(DB 에 닿기 전).
        Exception: DB 쓰기 중 오류 — 롤백한 뒤 그대로 올린다.
    """
    from psycopg2.extras import Json, execute_values  # noqa: PLC0415 — pg 경로에서만

    rows = dedupe_rows(rows)
    for r in rows:
        if (r.get("output") is None) == (r.get("error") is None):
            raise ValueError(f"output/error 중 정확히 하나만 있어야 한다: {r['article_id']}|{r['code']}")
    counts = {"inserted": 0, "updated": 0, "unchanged": 0}
    cur = con.cursor()
    try:
        for i in range(0, len(rows), page_size):
            part = rows[i : i + page_size]
            values = [
                tuple(Json(r[c]) if c == "output" and r.get(c) is not None else r.get(c) for c in _COLS)
                for r in part
            ]
            got = execute_values(cur, _UPSERT, values, page_size=page_size, fetch=True)
            ins = sum(1 for (flag,) in got if flag)
            counts["inserted"] += ins
            counts["updated"] += len(got) - ins
            counts["unchanged"] += len(part) - len(got)
        con.commit()
    except Exception:
        con.rollback()
        raise
    return counts


def key_map(con: Any) -> dict[str, str]:
    """쌍 키의 uuid → news_articles.id (``news_company_feed`` 에 있는 기사 전부, 약 142만).

    Args:
        con: DB 연결.

    Returns:
        ``{pair_key_article(id): id}``.
    """
    cur = con.cursor()
    cur.execute("SELECT DISTINCT article_id FROM news_company_feed")
    return {pair_key_article(aid): aid for (aid,) in cur.fetchall()}


def resolve_keys(keys: Iterable[str], kmap: dict[str, str]) -> tuple[dict[str, tuple[str, str]], list[str]]:
    """``uuid|code`` 키들 → ({key: (article_id, code)}, 못 푼 키 목록). 추측하지 않는다.

    Args:
        keys: 쌍 키들.
        kmap: :func:`key_map` 결과.

    Returns:
        (푼 키 → (article_id, code), 못 푼 키 목록 — uuid 가 사전에 없거나 code 가 비었다).
    """
    found: dict[str, tuple[str, str]] = {}
    missing: list[str] = []
    for key in keys:
        uuid, _, code = key.partition("|")
        aid = kmap.get(uuid)
        if aid is None or not code:
            missing.append(key)
        else:
            found[key] = (aid, code)
    return found, missing


def read_judgments(con: Any, judge: str, keys: Iterable[str] | None = None, *, include_errors: bool = False) -> dict[str, dict]:
    """judge 의 판정 → {쌍 키 ``uuid|code``: 행}. 행 = output·error·input_hash·judged_at·judged_at_exact·batch_id.

    기본은 성공 행만. ``keys`` 를 주면 그 키만(없는 키는 결과에 없다).

    Args:
        con: DB 연결.
        judge: judge 이름.
        keys: 이 쌍 키만 돌려준다. None 이면 전부.
        include_errors: 실패 행(output NULL)도 넣는다.

    Returns:
        쌍 키 → ``{"article_id", "code", "input_hash", "output", "error", "judged_at", "judged_at_exact",
        "batch_id"}`` (``output`` 은 dict 로 푼다).
    """
    cur = con.cursor()
    cur.execute(
        "SELECT article_id, code, input_hash, output, error, judged_at, judged_at_exact, batch_id "
        "FROM article_judgments WHERE judge = %s" + ("" if include_errors else " AND output IS NOT NULL"),
        (judge,),
    )
    want = set(keys) if keys is not None else None
    out: dict[str, dict] = {}
    for aid, code, h, output, error, at, exact, batch in cur.fetchall():
        key = f"{pair_key_article(aid)}|{code}"
        if want is not None and key not in want:
            continue
        out[key] = {"article_id": aid, "code": code, "input_hash": h,
                    "output": output if output is None or isinstance(output, dict) else json.loads(output),
                    "error": error, "judged_at": at, "judged_at_exact": exact, "batch_id": batch}
    return out


def judgment_row(article_id: str, code: str, judge: str, input_hash: str, *, output: dict | None = None,
                 error: str | None = None, judged_at: dt.datetime, judged_at_exact: bool,
                 batch_id: str | None = None, usage: dict | None = None) -> dict:
    """:func:`write_judgments` 한 줄. ``usage`` 는 API usage 그대로(input/cache_creation/cache_read/output).

    Args:
        article_id: ``news_articles.id``.
        code: 종목 코드.
        judge: judge 이름.
        input_hash: 판정 입력 해시.
        output: 성공 판정(JSONB). 실패면 None.
        error: 실패 사유. 성공이면 None.
        judged_at: 판정 시각.
        judged_at_exact: ``judged_at`` 이 정확한 결과 시각이면 True(배치 제출 시각 대용이면 False).
        batch_id: Batch API id.
        usage: API ``usage`` dict.

    Returns:
        :data:`_COLS` 키의 dict(토큰 수는 없으면 None).
    """
    u = usage or {}

    def tok(k: str) -> int | None:
        """``usage[k]`` 를 int 로, 없으면 None."""
        return int(u[k]) if u.get(k) is not None else None

    return {
        "article_id": article_id, "code": code, "judge": judge, "input_hash": input_hash,
        "output": output, "error": error, "judged_at": judged_at, "judged_at_exact": judged_at_exact,
        "batch_id": batch_id, "input_tokens": tok("input_tokens"),
        "cache_creation_tokens": tok("cache_creation_input_tokens"),
        "cache_read_tokens": tok("cache_read_input_tokens"), "output_tokens": tok("output_tokens"),
    }


def connect_db() -> Any:
    """``KR_QUANT_DB`` (없으면 ``.env``) 로 Postgres 연결. sqlite 폴백 없음 — 원장은 운영 DB 에만 있다.

    Returns:
        :func:`swing_it.storage.connect` 의 Postgres 연결.

    Raises:
        RuntimeError: DSN 이 없거나 Postgres DSN 이 아닐 때.
    """
    from swing_it.storage import connect, load_env_db  # noqa: PLC0415

    dsn = load_env_db()
    if not dsn or not dsn.startswith(("postgresql://", "postgres://")):
        raise RuntimeError("KR_QUANT_DB(Postgres DSN)가 없다 — 판정 원장은 quant-airflow DB 에만 있다")
    return connect(dsn, readonly=False)  # 판정 원장(judges·article_judgments)에 쓴다


class UnmappedKeys(RuntimeError):
    """쌍 키를 news_articles.id 로 풀 수 없다 — 원장에 쓰지 않는다(추측 금지)."""


class JudgmentLedger:
    """판정기가 배치 결과를 원장에 쓰는 창구. judge 는 처음 쓸 때 등록하고, 이 레포 소유 judge 만 쓴다.

    ``entries``: ``{"key", "input_hash", "output" | "error", "batch_id", "judged_at", "judged_at_exact", "usage"}``.
    키를 하나라도 못 풀거나 DB 쓰기가 실패하면 예외 — 호출자는 그 배치를 처리 완료로 표시하지 않는다.

    Attributes:
        con: DB 연결.
        spec: 쓰는 judge 정의(이 레포 소유).
    """

    def __init__(self, con: Any, spec: JudgeSpec, kmap: dict[str, str] | None = None) -> None:
        """원장 창구를 만든다(DB 는 아직 묻지 않는다).

        Args:
            con: DB 연결.
            spec: 쓸 judge 정의.
            kmap: 미리 만든 :func:`key_map`. None 이면 처음 :meth:`record` 때 만든다.

        Raises:
            PermissionError: ``spec`` 이 이 레포(:data:`OWNER`) 소유가 아닐 때.
        """
        if spec.owner_repo != OWNER:
            raise PermissionError(f"judge {spec.judge!r} 는 {spec.owner_repo} 소유 — swing-it 은 쓰지 않는다")
        self.con, self.spec = con, spec
        self._kmap = kmap
        self._registered = False

    def preflight(self, keys: list[str]) -> dict[str, tuple[str, str]]:
        """이 쌍들을 원장에 적을 수 있는지 본다 — 키를 풀고 judge 를 등록한다. 제출 전에 부른다.

        Args:
            keys: 쌍 키.

        Returns:
            쌍 키 → (``news_articles.id``, 종목 코드).

        Raises:
            UnmappedKeys: 하나라도 못 풀 때(등록도 하지 않는다).
            JudgeCollision: judge 등록이 충돌할 때.
        """
        if self._kmap is None:
            self._kmap = key_map(self.con)
        resolved, missing = resolve_keys(keys, self._kmap)
        if missing:
            raise UnmappedKeys(f"{len(missing)} 개 쌍 키를 news_articles.id 로 못 푼다, 예: {missing[:3]}")
        if not self._registered:
            register_judge(self.con, self.spec)
            self._registered = True
        self.con.commit()  # 배치를 기다리는 몇 시간 동안 트랜잭션을 열어 두지 않는다
        return resolved

    def record(self, entries: list[dict]) -> dict[str, int]:
        """배치 결과를 원장에 쓴다(judge 는 처음 쓸 때 등록).

        Args:
            entries: 클래스 설명의 ``entries`` 형식 dict 들.

        Returns:
            :func:`write_judgments` 의 집계. 빈 입력이면 전부 0.

        Raises:
            UnmappedKeys: 쌍 키를 하나라도 못 풀 때(아무것도 쓰지 않는다).
            JudgeCollision: judge 등록이 충돌할 때.
            ValueError: output/error 가 정확히 하나가 아닌 항목이 있을 때.
        """
        if not entries:
            return {"inserted": 0, "updated": 0, "unchanged": 0}
        resolved = self.preflight([e["key"] for e in entries])
        rows = [
            judgment_row(*resolved[e["key"]], self.spec.judge, e["input_hash"], output=e.get("output"),
                         error=e.get("error"), judged_at=e["judged_at"], judged_at_exact=e["judged_at_exact"],
                         batch_id=e.get("batch_id"), usage=e.get("usage"))
            for e in entries
        ]
        counts = write_judgments(self.con, rows)
        if counts["unchanged"]:
            # 성공 행은 덮어쓰지 않는다(의도). 입력이 바뀌어 다시 판정한 쌍이면 원장에는 옛 입력의 판정이 남으니 알린다.
            cur = self.con.cursor()
            cur.execute("SELECT article_id, code, input_hash FROM article_judgments "
                        "WHERE judge = %s AND output IS NOT NULL AND article_id = ANY(%s)",
                        (self.spec.judge, sorted({r["article_id"] for r in rows})))
            kept = {(aid, code): h for aid, code, h in cur.fetchall()}
            stale = sorted({e["key"] for e in entries
                            if kept.get(resolved[e["key"]], e["input_hash"]) != e["input_hash"]})
            if stale:
                warnings.warn(f"원장에 다른 입력의 {self.spec.judge} 판정이 남은 쌍 {len(stale)}개(새 판정은 원장에 안 들어갔다), "
                              f"예: {stale[:3]}", RuntimeWarning, stacklevel=2)
        return counts
