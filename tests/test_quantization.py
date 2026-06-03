"""Tests for Quantization module."""

import pytest
import sys
sys.path.insert(0, "..")

from amd_toolkit import Quantizer


class TestQuantizer:
    def test_supported_methods(self):
        assert "int8" in Quantizer.SUPPORTED_METHODS
        assert "int4" in Quantizer.SUPPORTED_METHODS

    def test_invalid_method(self):
        with pytest.raises(ValueError):
            Quantizer(method="invalid")

    def test_speedup_estimates(self):
        q = Quantizer(method="int8")
        speedup = q.estimate_speedup()
        assert speedup["latency"] > 1.0  # Should be faster
        assert speedup["memory"] < 1.0   # Should use less memory

    def test_int4_speedup(self):
        q = Quantizer(method="int4")
        speedup = q.estimate_speedup()
        assert speedup["latency"] > speedup["memory"]  # int4 saves more memory than latency


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
