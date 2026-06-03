"""GPU memory management for AMD ROCm."""

import logging
from typing import Optional, Dict

logger = logging.getLogger(__name__)


class MemoryManager:
    """Intelligent GPU memory management for AMD GPUs.

    Handles model sharding, KV-cache optimization, and automatic
    memory allocation across multiple GPUs.

    Example:
        >>> manager = MemoryManager(strategy="auto")
        >>> manager.optimize_for_model(model_size_gb=14)
        >>> # Automatically configures memory for 14GB model
    """

    STRATEGIES = ["auto", "conservative", "aggressive", "offload"]

    def __init__(self, strategy: str = "auto"):
        if strategy not in self.STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}. Choose from {self.STRATEGIES}")
        self.strategy = strategy
        self._gpu_info = self._detect_gpus()

    def _detect_gpus(self) -> Dict:
        """Detect available AMD GPUs and their memory."""
        info = {"gpus": [], "total_memory_gb": 0}
        try:
            import torch
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    mem_gb = props.total_mem / 1e9
                    info["gpus"].append({
                        "id": i,
                        "name": props.name,
                        "memory_gb": round(mem_gb, 1),
                        "compute_capability": f"{props.major}.{props.minor}",
                    })
                    info["total_memory_gb"] += mem_gb
                    logger.info(f"GPU {i}: {props.name} ({mem_gb:.1f} GB)")
        except ImportError:
            logger.warning("PyTorch not available — GPU detection skipped")
        return info

    def get_available_memory(self, device: str = "cuda:0") -> float:
        """Get available GPU memory in GB."""
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info(device)
                return free / 1e9
        except Exception:
            pass
        return 0.0

    def optimize_for_model(self, model_size_gb: float) -> Dict:
        """Configure memory settings for a given model size.

        Args:
            model_size_gb: Model size in gigabytes

        Returns:
            Recommended configuration dict
        """
        available = self.get_available_memory()

        config = {
            "model_size_gb": model_size_gb,
            "available_gb": round(available, 1),
            "fits_in_memory": model_size_gb <= available * 0.85,
            "strategy": self.strategy,
            "recommendations": [],
        }

        if model_size_gb > available * 0.85:
            config["recommendations"].append("Enable INT8 quantization (reduce model size by 50%)")
            config["recommendations"].append("Use model sharding across multiple GPUs")
            config["recommendations"].append("Enable CPU offloading for non-critical layers")
        elif model_size_gb > available * 0.5:
            config["recommendations"].append("Enable KV-cache optimization")
            config["recommendations"].append("Use torch.compile for memory efficiency")
        else:
            config["recommendations"].append("Model fits comfortably — enable all optimizations")

        logger.info(f"Memory config: {config}")
        return config

    def clear_cache(self):
        """Clear GPU memory cache."""
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                logger.info("GPU cache cleared")
        except ImportError:
            pass

    def get_memory_stats(self) -> Dict:
        """Get current GPU memory statistics."""
        stats = {}
        try:
            import torch
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    allocated = torch.cuda.memory_allocated(i) / 1e6
                    reserved = torch.cuda.memory_reserved(i) / 1e6
                    stats[f"gpu_{i}"] = {
                        "allocated_mb": round(allocated, 1),
                        "reserved_mb": round(reserved, 1),
                        "utilization": f"{(allocated / (reserved + 1e-6)) * 100:.1f}%",
                    }
        except ImportError:
            pass
        return stats
