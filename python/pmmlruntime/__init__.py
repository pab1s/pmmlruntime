"""pmmlruntime — Python package (ORT-style InferenceSession over pmmlruntime::Session)."""

from ._native import (
    GraphOptimizationLevelCls,
    InferenceSession as _NativeSession,
    IoBinding,
    RunOptions,
    SessionOptions as _NativeSessionOptions,
    get_available_providers,
)

# Re-export native InferenceSession directly — like onnxruntime.InferenceSession
InferenceSession = _NativeSession
SessionOptions = _NativeSessionOptions
GraphOptimizationLevel = GraphOptimizationLevelCls

__all__ = [
    "InferenceSession",
    "SessionOptions",
    "GraphOptimizationLevel",
    "RunOptions",
    "IoBinding",
    "get_available_providers",
]
