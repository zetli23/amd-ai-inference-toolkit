"""Tests for AMD Inference Engine."""

import pytest
import sys
sys.path.insert(0, "..")

from amd_toolkit import AMDInference
from amd_toolkit.inference import InferenceConfig, InferenceResult


class TestInferenceConfig:
    def test_default_config(self):
        config = InferenceConfig(model_name="test-model")
        assert config.device == "cuda:0"
        assert config.precision == "fp16"
        assert config.use_kv_cache is True

    def test_custom_config(self):
        config = InferenceConfig(
            model_name="test-model",
            device="cpu",
            precision="fp32",
            quantization="int8",
        )
        assert config.device == "cpu"
        assert config.precision == "fp32"
        assert config.quantization == "int8"


class TestInferenceResult:
    def test_result_creation(self):
        result = InferenceResult(
            output="Hello world",
            latency_ms=100.0,
            tokens_per_second=50.0,
            memory_used_mb=1024.0,
            model_name="test",
            device="cuda:0",
        )
        assert result.output == "Hello world"
        assert result.latency_ms == 100.0


class TestAMDInference:
    def test_repr(self):
        engine = AMDInference("test-model", device="cpu", precision="fp32")
        assert "test-model" in repr(engine)
        assert "cpu" in repr(engine)

    def test_supported_backends(self):
        assert "pytorch" in AMDInference.SUPPORTED_BACKENDS
        assert "onnx" in AMDInference.SUPPORTED_BACKENDS


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
