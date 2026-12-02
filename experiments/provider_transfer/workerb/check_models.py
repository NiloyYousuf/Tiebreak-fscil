"""List size, revision and gating of candidate larger generators on the Hugging Face Hub (no download)."""
import sys
from huggingface_hub import HfApi

api = HfApi()
for rid in sys.argv[1:]:
    try:
        i = api.model_info(rid, files_metadata=True)
        size = sum((s.size or 0) for s in i.siblings if s.rfilename.endswith((".safetensors", ".bin"))) / 1e9
        lic = i.card_data.get("license") if i.card_data else None
        print(f"{rid:66s} sha={i.sha} gated={i.gated} weights={size:.1f}GB downloads={i.downloads} license={lic}")
    except Exception as e:
        print(f"{rid:66s} ERROR {type(e).__name__}: {str(e)[:80]}")
