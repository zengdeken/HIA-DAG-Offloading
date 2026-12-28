"""Small durable JSONL logger used by training scripts."""
import json
import os
import time
from typing import Optional


class JsonlLogger:
    """Write one JSON object per line and flush it to disk immediately.

    Opening the file for every record is slightly slower than keeping a file
    handle open, but it is robust to terminal disconnections and process
    crashes.  ``os.fsync`` additionally asks the operating system to persist
    each completed line before returning.
    """

    def __init__(self, log_dir: str, run_name: str,
                 filename: Optional[str] = None):
        os.makedirs(log_dir, exist_ok=True)
        if filename is None:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{run_name}_{stamp}.jsonl"
        self.path = os.path.join(log_dir, filename)

    def log(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
