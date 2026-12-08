import os, sys, time, json
STUB = "/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/stpath_pilot/scripts/_stubs"
sys.path.insert(0, STUB)
sys.path.insert(0, "/path/to/models/STPath-main")
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import numpy as np
import torch
import timm
from stpath.hest_utils.encoder import get_constants
from stpath.hest_utils.utils import get_eval_transforms

ROOT = "/path/to/models/STPath-main"
GIGA = os.path.join(ROOT, "pretrained_weights/gigapath/pytorch_model.bin")
STFM = os.path.join(ROOT, "pretrained_weights/stpath/stfm.pth")
TILE = 112
PATCH = 16
EMBED = 1536
torch.manual_seed(0)

print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0), flush=True)
print("loading gigapath...", flush=True)
t0 = time.time()
enc = timm.create_model("vit_giant_patch14_dinov2", img_size=TILE, in_chans=3,
                        patch_size=PATCH, embed_dim=EMBED, depth=40, num_heads=24,
                        init_values=1e-5, mlp_ratio=5.33334, num_classes=0)
ckpt = torch.load(GIGA, map_location="cpu")
sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
sd = {k.replace("module.", ""): v for k, v in sd.items()}
if enc.pos_embed.shape != sd["pos_embed"].shape:
    import torch.nn.functional as F
    pe = sd["pos_embed"][:, 1:, :]
    side = int(pe.shape[1] ** 0.5)
    pe = pe.reshape(1, side, side, EMBED).permute(0, 3, 1, 2)
    pe = F.interpolate(pe, size=(TILE // PATCH, TILE // PATCH), mode="bicubic", align_corners=False)
    pe = pe.permute(0, 2, 3, 1).reshape(1, -1, EMBED)
    sd["pos_embed"] = torch.cat([sd["pos_embed"][:, :1, :], pe], dim=1)
enc.load_state_dict(sd, strict=True)
enc.eval().to(0)
print(f"gigapath loaded {time.time()-t0:.1f}s params={sum(p.numel() for p in enc.parameters())/1e6:.0f}M", flush=True)

tf = get_eval_transforms(*get_constants("imagenet"), target_img_size=TILE, center_crop=True)
x = torch.randn(64, 3, TILE, TILE, device=0)
with torch.no_grad():
    for _ in range(2): enc(x)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(5): enc(x)
    torch.cuda.synchronize()
    dt = (time.time()-t)/5
print(f"gigapath batch64 {dt*1000:.0f} ms -> {64/dt:.1f} tiles/s; peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
torch.cuda.reset_peak_memory_stats()

print("loading STFM...", flush=True)
from stpath.app.pipeline.inference import STPathInference
t0 = time.time()
agent = STPathInference(os.path.join(ROOT, "utils_data/symbol2ensembl.json"), STFM, device=0)
print(f"stfm loaded {time.time()-t0:.1f}s", flush=True)

for n in (512, 2000, 4000):
    coords = np.random.rand(n, 2).astype(np.float32) * 1000
    feats = np.random.randn(n, 1536).astype(np.float32)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t = time.time()
    try:
        ad = agent.inference(coords=coords, img_features=feats, organ_type="Breast", tech_type="Visium")
        torch.cuda.synchronize()
        print(f"STFM n={n} {time.time()-t:.2f}s peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB shape {ad.X.shape}", flush=True)
    except Exception as e:
        print(f"STFM n={n} FAILED: {type(e).__name__}: {e}", flush=True)
