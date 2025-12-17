"""ReID重识别模块"""

from .service import ReIDService, GlobalTracker
from .osnet_extractor import OSNetFeatureExtractor
from .torchreid_extractor import TorchReidExtractor

__all__ = ["ReIDService", "GlobalTracker", "OSNetFeatureExtractor", "TorchReidExtractor"]
