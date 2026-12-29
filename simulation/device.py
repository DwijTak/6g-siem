import logging
import torch

logger = logging.getLogger(__name__)


def get_device(preferred: str = "cuda") -> str:
    if preferred == "cuda":
        if not torch.cuda.is_available():
            logger.warning("CUDA is not available. Falling back to CPU.")
            return "cpu"
        try:
            _ = torch.zeros(1, device="cuda")
            return "cuda:0"
        except RuntimeError as exc:
            logger.error("CUDA initialization failed (%s). Falling back to CPU.", exc)
            return "cpu"
    return "cpu"
