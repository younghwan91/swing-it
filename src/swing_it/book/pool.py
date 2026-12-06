"""북의 포크 풀. 작업 입력은 ``initializer`` 로 넘긴다 — 포크라 복사·피클이 없고, 부모에 전역 상태가 남지 않는다."""

from __future__ import annotations

import multiprocessing as mp
import warnings
from typing import TYPE_CHECKING, Any, Callable

from swing_it.settings import load_settings

if TYPE_CHECKING:
    from multiprocessing.pool import Pool


def fork_pool(workers: int, initializer: Callable[..., None], initargs: tuple[Any, ...]) -> Pool:
    """``initializer(*initargs)`` 를 마친 포크 작업자 풀. ``OMP_NUM_THREADS`` 가 없으면 작업자마다 스레드를 띄워 경합하므로 경고한다(CLAUDE.md 실행 환경 함정).

    Args:
        workers: 작업자 수.
        initializer: 작업자마다 한 번 부르는 초기화 함수(작업 입력을 전역에 놓는다).
        initargs: ``initializer`` 에 넘길 인자.

    Returns:
        ``fork`` 컨텍스트의 작업자 풀. ``with`` 로 닫는다.
    """
    if load_settings().omp_num_threads is None:  # presence only: an empty value does not warn
        warnings.warn("OMP_NUM_THREADS 가 없다 — 포크 작업자마다 스레드를 띄워 경합한다. 1 로 띄운다", RuntimeWarning, stacklevel=2)
    return mp.get_context("fork").Pool(workers, initializer=initializer, initargs=initargs)
