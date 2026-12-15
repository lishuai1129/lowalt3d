"""Local Grounding DINO inference. Importing geometry never loads a checkpoint."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def load_detector():
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoProcessor, GroundingDinoForObjectDetection

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    explicit = os.environ.get("GROUNDING_DINO_DIR")
    if explicit:
        path = Path(explicit).expanduser()
    else:
        snapshots = (
            Path.home() / ".cache/huggingface/hub/models--IDEA-Research--grounding-dino-base/snapshots"
        )
        path = next((p.parent for p in sorted(snapshots.glob("*/model.safetensors"))), None)
    if path is None or not (path / "model.safetensors").is_file():
        raise FileNotFoundError("Set GROUNDING_DINO_DIR to a local Grounding DINO model snapshot.")
    proc = AutoProcessor.from_pretrained(str(path), local_files_only=True)
    model = GroundingDinoForObjectDetection.from_pretrained(str(path), local_files_only=True).to(dev).eval()
    return torch, dev, proc, model


def detect(pil, text):
    torch, dev, proc, model = load_detector()
    inp = proc(images=pil, text=text, return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = model(**inp)
    w, h = pil.size
    kw = dict(target_sizes=[(h, w)], text_threshold=0.19, threshold=0.195)
    r = proc.post_process_grounded_object_detection(out, inp["input_ids"], **kw)[0]
    return np.c_[r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()]
