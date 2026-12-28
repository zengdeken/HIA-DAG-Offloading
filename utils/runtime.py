"""Runtime helpers shared by experiment entry points."""


def configure_torch(torch, cfg: dict, requested_device: str = "auto") -> str:
    rt = cfg.get("runtime", {})
    n = int(rt.get("torch_num_threads", 1))
    ni = int(rt.get("torch_num_interop_threads", 1))
    try:
        torch.set_num_threads(max(1, n))
        torch.set_num_interop_threads(max(1, ni))
    except RuntimeError:
        # Interop threads may only be configured before parallel work starts.
        pass
    if requested_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        print("[warning] CUDA requested but unavailable; falling back to CPU")
        return "cpu"
    return requested_device
