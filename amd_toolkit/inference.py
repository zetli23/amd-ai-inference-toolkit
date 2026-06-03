"""Core inference engine optimized for AMD GPUs via ROCm."""

import time
import logging
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class InferenceConfig:
    """Configuration for inference engine."""
    model_name: str
    device: str = "cuda:0"
    precision: str = "fp16"
    quantization: Optional[str] = None
    max_batch_size: int = 32
    use_kv_cache: bool = True
    compile_model: bool = True  # torch.compile for ROCm
    flash_attention: bool = True


@dataclass
class InferenceResult:
    """Result from inference."""
    output: Any
    latency_ms: float
    tokens_per_second: Optional[float] = None
    memory_used_mb: Optional[float] = None
    model_name: str = ""
    device: str = ""


class AMDInference:
    """High-performance inference engine for AMD GPUs.

    Supports LLM text generation, image classification, and embeddings
    with ROCm-optimized backends.

    Example:
        >>> engine = AMDInference("meta-llama/Llama-3.1-8B", precision="fp16")
        >>> result = engine.generate("Hello world", max_tokens=100)
        >>> print(result.output)
    """

    SUPPORTED_BACKENDS = ["pytorch", "onnx", "vllm"]

    def __init__(
        self,
        model_name: str,
        device: str = "cuda:0",
        precision: str = "fp16",
        quantization: Optional[str] = None,
        backend: str = "pytorch",
    ):
        self.config = InferenceConfig(
            model_name=model_name,
            device=device,
            precision=precision,
            quantization=quantization,
        )
        self.backend = backend
        self._model = None
        self._tokenizer = None
        self._setup_logging()
        self._verify_device()

    def _setup_logging(self):
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [AMD-Toolkit] %(levelname)s: %(message)s",
        )

    def _verify_device(self):
        """Verify AMD GPU is available via ROCm."""
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1e9
                logger.info(f"GPU detected: {gpu_name} ({gpu_mem:.1f} GB)")
                if "AMD" in gpu_name or "Radeon" in gpu_name:
                    logger.info("✅ AMD GPU detected — ROCm acceleration enabled")
                else:
                    logger.warning(f"⚠️ Non-AMD GPU: {gpu_name} — performance may vary")
            else:
                logger.warning("⚠️ No GPU detected — falling back to CPU")
        except ImportError:
            logger.warning("PyTorch not installed — run: pip install torch")

    def load_model(self):
        """Load model with AMD GPU optimizations."""
        logger.info(f"Loading model: {self.config.model_name}")
        start = time.time()

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            dtype = torch.float16 if self.config.precision == "fp16" else torch.float32

            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=dtype,
                device_map=self.config.device,
                low_cpu_mem_usage=True,
            )

            if self.config.compile_model:
                logger.info("Compiling model with torch.compile (ROCm optimized)...")
                self._model = torch.compile(self._model, mode="reduce-overhead")

            elapsed = time.time() - start
            logger.info(f"Model loaded in {elapsed:.1f}s")
            return self

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        stop_sequences: Optional[List[str]] = None,
    ) -> InferenceResult:
        """Generate text from prompt.

        Args:
            prompt: Input text
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0-2.0)
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling
            stop_sequences: Optional stop strings

        Returns:
            InferenceResult with generated text and metrics
        """
        if self._model is None:
            self.load_model()

        import torch

        start = time.time()

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.config.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=temperature > 0,
                use_cache=self.config.use_kv_cache,
            )

        generated = self._tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        if stop_sequences:
            for seq in stop_sequences:
                if seq in generated:
                    generated = generated[: generated.index(seq)]

        latency = (time.time() - start) * 1000
        new_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
        tps = new_tokens / (latency / 1000) if latency > 0 else 0

        mem_used = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else None

        return InferenceResult(
            output=generated.strip(),
            latency_ms=latency,
            tokens_per_second=round(tps, 1),
            memory_used_mb=round(mem_used, 1) if mem_used else None,
            model_name=self.config.model_name,
            device=self.config.device,
        )

    def embed(self, text: str) -> "InferenceResult":
        """Generate embeddings for text."""
        # Placeholder for embedding functionality
        raise NotImplementedError("Embedding support coming in v0.2")

    def __repr__(self):
        return (
            f"AMDInference(model={self.config.model_name}, "
            f"device={self.config.device}, precision={self.config.precision})"
        )
