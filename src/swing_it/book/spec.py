"""북의 규칙 한 벌. 필드 기본값은 PEAD 단계 B 사전등록 값이다(``research/logs/pead_optimizer/PREREG.md`` §2·PO-1.6)."""

from __future__ import annotations

from dataclasses import dataclass, field

from swing_it.features.universe import RANK_BAND, RANK_BAND_ADV_FLOOR


@dataclass(frozen=True)
class BookSpec:
    """리밸런스 간격·보유 지평·트랜치·유니버스·최적화 제약. 새 연구는 값을 바꿔 넘긴다.

    끝의 두 스위치는 기본값이 없다. 새 연구는 켜고, B 재현만 끈다. 끔이 조용한 기본이면 새 연구가 B 의 결함을 물려받는다. 빠뜨리면 ``TypeError`` 다.

    Attributes:
        step: 리밸런스 간격(거래일).
        horizon: 트랜치 보유 지평(거래일). 활성 트랜치 수 = ``horizon // step``.
        top_n: 트랜치 종목 수.
        min_names: 적격이 이보다 적으면 그 트랜치는 없다.
        adv_floor: 유니버스 거래대금 하한(백만원).
        cap_rank: 시총 순위 밴드 ``(위, 아래)``.
        max_weight: O 종목 상한.
        max_turnover: O 회전율 상한 Σ|Δw|(매수 + 매도 합).
        max_participation: O 참여율 상한.
        min_names_after_nan: 순열 NaN 을 뺀 뒤 ``min_names`` 를 다시 본다(끔 = B 재현). 키워드 전용, 기본값 없음.
        strict_lam_cause: λ 실패 원인 분리(``match_lambda`` strict, 끔 = B 재현). 키워드 전용, 기본값 없음.
    """

    step: int = 20                  # 리밸런스 간격(거래일)
    horizon: int = 60               # 트랜치 보유 지평 — 활성 트랜치 수 = horizon // step
    top_n: int = 10                 # 트랜치 종목 수
    min_names: int = 20             # 적격이 이보다 적으면 그 트랜치는 없다
    adv_floor: float = RANK_BAND_ADV_FLOOR
    cap_rank: tuple[int, int] = RANK_BAND
    max_weight: float = 0.10        # O 종목 상한
    max_turnover: float = 2.0 / 3.0  # O 회전율 상한 Σ|Δw|(매수 + 매도 합이다. 편도가 아니다)
    max_participation: float = 0.05  # O 참여율 상한
    min_names_after_nan: bool = field(kw_only=True)  # 순열 NaN 을 뺀 뒤 min_names 를 다시 본다(끔 = B 재현)
    strict_lam_cause: bool = field(kw_only=True)  # λ 실패 원인 분리(match_lambda strict, 끔 = B 재현)

    @property
    def n_tranches(self) -> int:
        """활성 트랜치 수.

        Returns:
            ``horizon // step``.
        """
        return self.horizon // self.step


DEFAULT_SPEC = BookSpec(min_names_after_nan=False, strict_lam_cause=False)    # PEAD 단계 B 그대로. 재현 전용이다


@dataclass(frozen=True)
class Cell:
    """최적화 설정 한 칸: α 지평 × 업종 밴드 × AUM. 기본값 = PEAD 단계 B 1차 (60, 0.10, 3억).

    Attributes:
        h_alpha: α 지평(거래일).
        band: 업종 밴드(벤치 대비 업종 비중 허용폭).
        aum: 운용 자산(원).
    """

    h_alpha: int = 60
    band: float = 0.10
    aum: float = 3e8

    @property
    def name(self) -> str:
        """칸 이름.

        Returns:
            ``H<h_alpha>_band<band>_aum<aum>`` 꼴 문자열.
        """
        return f"H{self.h_alpha}_band{self.band:.2f}_aum{self.aum:.0e}"


PRIMARY = Cell()


@dataclass(frozen=True)
class Flags:
    """실제 규칙 스위치(PO-1.4 ①~⑥). 기본 = 실제 규칙 전부 켬. O 북은 기본만 받는다.

    패리티 모드는 이 스위치의 조합이 아니라 따로 구현한 :func:`swing_it.book.parity.parity_book` 이다.

    Attributes:
        lag: ① 체결 지연(거래일). 1 = t+1 종가 체결.
        drift: ② 스텝 사이 매수 보유 표류(값 회계). ``simulate`` 는 끈 값을 거부한다.
        forced_sale: ③ 위험모델 이탈 강제 매도.
        delist_cash: ④ 폐지 대금 현금 → 다음 리밸런스 재투자.
        no_trade: ⑤ 체결일 거래량 0·가격 없음 → 거래 불가.
        costs: ⑥ 비용(1배로 기록, 2배는 배수).
    """

    lag: int = 1  # ① t+1 종가 체결
    drift: bool = True  # ② 스텝 사이 매수 보유 표류(값 회계). ``simulate`` 는 끈 값을 거부한다
    forced_sale: bool = True  # ③ 위험모델 이탈 강제 매도
    delist_cash: bool = True  # ④ 폐지 대금 현금 → 다음 리밸런스 재투자
    no_trade: bool = True  # ⑤ 체결일 거래량 0·가격 없음 → 거래 불가
    costs: bool = True  # ⑥ 비용(1배로 기록, 2배는 배수)
