"""Resident OpenVLA vision-language model. No fake predictions or network downloads."""
from functools import lru_cache
import json
import time
from PIL import Image

from VLA.reader_inputs import ROOT, verify_views, digest
from VLA.reader_slots import V6


@lru_cache(maxsize=6)
def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class ReaderModel:
    def __init__(self, manifest, adapter=ROOT/V6, views=ROOT/"shelf_views"):
        verify_views(manifest, views)
        import torch
        from peft import PeftModel
        from transformers import AutoModelForVision2Seq, AutoProcessor
        self.torch = torch
        self.views = views
        self.adapter = adapter
        self.action_format = "slots" if adapter.name == V6 or (adapter/"reader_slots.json").is_file() else "id"
        self.dtype = torch.bfloat16
        self.device = "cuda:0"
        source = (ROOT/"source/openvla-7b").resolve()
        self.processor = AutoProcessor.from_pretrained(source, trust_remote_code=True, local_files_only=True)
        base = AutoModelForVision2Seq.from_pretrained(
            source, torch_dtype=self.dtype, low_cpu_mem_usage=True, trust_remote_code=True,
            local_files_only=True, attn_implementation="sdpa")
        self.model = PeftModel.from_pretrained(base, adapter.resolve(), local_files_only=True)
        self.model = self.model.to(self.device,dtype=self.dtype).eval()
        self.sha256 = digest(adapter/"adapter_model.safetensors")

    def predict(self, prompt, view, live_image=None):
        image = live_image or self.views/view
        t0 = time.monotonic()
        inputs = self.processor(prompt,load_rgb(image)).to(self.device,dtype=self.dtype)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, do_sample=False, max_new_tokens=85, use_cache=True)
        text = self.processor.tokenizer.decode(out[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip()
        try:
            raw = json.loads(text)
            if not isinstance(raw,dict):
                raw = {}
        except ValueError:
            raw = {}
        return dict(prediction=raw, raw=text, adapter=self.adapter.name,
                    seconds=round(time.monotonic()-t0,3), image=str(image), live=bool(live_image))
