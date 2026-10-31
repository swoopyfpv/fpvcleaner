import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import probe, process, RepairSettings
src, out, codec = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
kw = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
info = probe(src)
import os
res = process(info, out, RepairSettings(**kw), codec, workers=int(os.environ.get("WORKERS", "0")) or None)
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k != "settings"})
