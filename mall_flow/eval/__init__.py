"""多摄像头轨迹融合评测与设备基准模块"""

from .metrics import MTMCEvaluationResult, evaluate_mtmc_tracks

__all__ = ["MTMCEvaluationResult", "evaluate_mtmc_tracks"]
