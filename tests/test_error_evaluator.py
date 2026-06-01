"""error_evaluator 单元测试 — 误差评估"""
import pytest
from src.ranging.error_evaluator import ErrorEvaluator, ErrorReport


class TestErrorEvaluator:
    def test_exact_match_zero_error(self):
        report = ErrorEvaluator.evaluate(100.0, 100.0)
        assert report.absolute_error == 0.0
        assert report.relative_error_pct == 0.0

    def test_overestimate_positive_error(self):
        report = ErrorEvaluator.evaluate(110.0, 100.0)
        assert report.absolute_error == 10.0
        assert report.relative_error_pct == 10.0

    def test_underestimate_negative_error(self):
        report = ErrorEvaluator.evaluate(90.0, 100.0)
        assert report.absolute_error == -10.0
        assert report.relative_error_pct == -10.0

    def test_zero_reference_zero_pct(self):
        report = ErrorEvaluator.evaluate(100.0, 0.0)
        assert report.relative_error_pct == 0.0

    def test_report_is_valid(self):
        report = ErrorEvaluator.evaluate(100, 100)
        assert report.is_valid is True


class TestErrorReport:
    def test_summarized(self):
        report = ErrorReport(computed_distance=110, reference_distance=100,
                             absolute_error=10, relative_error_pct=10)
        s = report.summarized()
        assert s["abs_m"] == 10
        assert s["rel_pct"] == 10