"""krx-quant-core 의 미배포 레이어를 부를 때만 import 한다.

swing-it 기본 핀(0.10.0)에는 위험모델·최적화·충격비용이 있지만, 옛 환경(0.7.0 등)에는 없다. 모듈 머리에서 끌어오면 그런 환경에서 import 부터 죽는다.
"""

from __future__ import annotations

import importlib
from types import ModuleType


class CoreLayerMissing(ImportError):
    """krx-quant-core 에 그 레이어가 없다.

    :func:`core_layer` 가 설치된 krx-quant-core 핀에 요청한 레이어 모듈이 없을 때 던진다.
    메시지에 그 레이어를 쓰려면 러너를 어떻게 돌려야 하는지 적힌다.
    """


def core_layer(module: str) -> ModuleType:
    """미배포 core 레이어를 import 한다. 없으면 무엇을 해야 하는지 말한다.

    Args:
        module: import 할 점 표기 모듈 경로(예 ``"krx_quant_core.risk"``).

    Returns:
        import 된 모듈 객체.

    Raises:
        CoreLayerMissing: ``krx_quant_core`` 의 모듈 자체가 없을 때(기본 핀에 없는 레이어).
        ModuleNotFoundError: 그 레이어 안의 다른 의존성이 없을 때 — 가리지 않고 그대로 다시 던진다.
    """
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        if not (e.name or "").startswith("krx_quant_core"):
            raise                                   # 그 레이어 안의 다른 의존성 문제는 가리지 않는다
        raise CoreLayerMissing(
            f"{module} 가 없다. 설치된 krx-quant-core 가 swing-it 기본 핀 krx-quant-core==0.10.0 보다 옛 버전이다"
            f"(0.7.0 에는 위험모델·최적화·충격비용이 없다). `uv sync` 로 핀을 맞추거나, core main 의 레이어가 필요하면 러너를 "
            f'`uv run --with "krx-quant-core[portfolio,db,fast] @ git+file://<core 체크아웃>@<커밋>"` 으로 돌린다.'
        ) from e
