import logging

import torch

logger = logging.getLogger(__name__)


def get_device(preferred: str = "cuda") -> torch.device:
    """Resolves the requested device, falling back gracefully:
    cuda -> mps (Apple Silicon) -> cpu.
    """
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if preferred in ("cuda", "mps") and torch.backends.mps.is_available():
        logger.info("CUDA unavailable, falling back to Apple MPS backend")
        return torch.device("mps")
    if preferred != "cpu":
        logger.info("Requested device '%s' unavailable, falling back to CPU", preferred)
    return torch.device("cpu")
