"""误差评估器 — 可扩展设计

当前: 单点 GPS 比对 (绝对误差 + 相对误差)
扩展点: 多点拟合系统误差模型 (scale factor, fixed offset)
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ErrorReport:
    """单点误差报告"""
    computed_distance: float       # 计算距离 (m)
    reference_distance: float      # 参考距离 (m)
    absolute_error: float          # 绝对误差 (m), 正=高估
    relative_error_pct: float      # 相对误差 (%)

    @property
    def is_valid(self) -> bool:
        return self.reference_distance > 0

    def summarized(self) -> dict:
        return {
            "abs_m": self.absolute_error,
            "rel_pct": self.relative_error_pct,
        }


class ErrorEvaluator:
    """误差评估器 — 当前提供单点比对，预留系统误差建模接口"""

    @staticmethod
    def evaluate(computed: float, reference: float) -> ErrorReport:
        abs_err = round(computed - reference, 2)  # 正=高估
        rel_pct = round(abs_err / reference * 100, 2) if reference > 0 else 0.0
        return ErrorReport(
            computed_distance=round(computed, 2),
            reference_distance=round(reference, 2),
            absolute_error=abs_err,
            relative_error_pct=rel_pct,
        )

    # 预留扩展 — 多点系统误差建模
    # @staticmethod
    # def fit_systematic_model(reports: list[ErrorReport]) -> dict:
    #     """多参考点拟合 scale_factor + fixed_offset (最小二乘)"""
    #     xs = [r.computed_distance for r in reports]
    #     ys = [r.reference_distance for r in reports]
    #     ...
