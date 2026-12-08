import warnings
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys
sys.path.insert(0, "/tmp/stpath_stub")
import sys
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from PIL import Image
from PIL import ImageFile
import torchvision.transforms as transforms
import timm
from torch.cuda.amp import autocast

# 解除超大病理图片限制
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

warnings.filterwarnings("ignore")

sys.path.append("/path/to/models/prov-gigapath")
sys.path.append("/path/to/models/STPath-main")
from stpath.app.pipeline.inference import STPathInference
from stpath.hest_utils.encoder import get_constants
from stpath.hest_utils.utils import get_eval_transforms

# ===================== 全局配置 =====================
INPUT_DIRS = ["/path/to/histoviriomics/analysis/Atera_validation/data"]
OUTPUT_BASE_DIR = "/path/to/histoviriomics/analysis/Atera_validation/stpath"
STPath_ROOT = "/path/to/models/STPath-main"
GIGAPATH_TILE_WEIGHT = "/path/to/models/prov-gigapath/weights/pytorch_model.bin"
STPATH_MODEL_WEIGHT = os.path.join(STPath_ROOT, "pretrained_weights/stpath/stfm.pth")
GENE_VOC_PATH = os.path.join(STPath_ROOT, "utils_data/symbol2ensembl.json")
GENE_ST_CSV_PATH = os.path.join(STPath_ROOT, "gene_st.csv")

SPOT_SIZE = 224
TILE_SIZE = 112
PATCH_SIZE = 16
EMBED_DIM_TILE = 1536
TECH_TYPE = "Visium"

ORGAN_OVERRIDE = {"WTA_Preview_FFPE_Breast_Cancer": "Breast"}
def get_organ(sample_name):
    name = sample_name.replace("_he_image", "")
    return ORGAN_OVERRIDE.get(name)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DEVICE = 0 if DEVICE.type == "cuda" else "cpu"

# ===================== 工具函数 =====================
def get_gigapath_transforms():
    mean, std = get_constants("imagenet")
    return get_eval_transforms(mean, std, target_img_size=TILE_SIZE, center_crop=True)

def load_gigapath_tile_encoder(weight_path):
    tile_encoder = timm.create_model(
        model_name="vit_giant_patch14_dinov2",
        img_size=TILE_SIZE,
        in_chans=3,
        patch_size=PATCH_SIZE,
        embed_dim=EMBED_DIM_TILE,
        depth=40,
        num_heads=24,
        init_values=1e-05,
        mlp_ratio=5.33334,
        num_classes=0
    ).to(DEVICE)

    ckpt = torch.load(weight_path, map_location="cpu")
    tile_state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    tile_state_dict = {k.replace("module.", ""): v for k, v in tile_state_dict.items()}

    model_pos_embed = tile_encoder.pos_embed
    ckpt_pos_embed = tile_state_dict["pos_embed"]
    if model_pos_embed.shape != ckpt_pos_embed.shape:
        from torch.nn import functional as F
        ckpt_pos_embed = ckpt_pos_embed[:, 1:, :]
        side = int(ckpt_pos_embed.shape[1] ** 0.5)
        ckpt_pos_embed = ckpt_pos_embed.reshape(1, side, side, EMBED_DIM_TILE)
        ckpt_pos_embed = ckpt_pos_embed.permute(0, 3, 1, 2)
        ckpt_pos_embed = F.interpolate(
            ckpt_pos_embed,
            size=(TILE_SIZE // PATCH_SIZE, TILE_SIZE // PATCH_SIZE),
            mode='bicubic',
            align_corners=False
        )
        ckpt_pos_embed = ckpt_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, EMBED_DIM_TILE)
        ckpt_pos_embed = torch.cat([tile_state_dict["pos_embed"][:, :1, :], ckpt_pos_embed], dim=1)
        tile_state_dict["pos_embed"] = ckpt_pos_embed

    tile_encoder.load_state_dict(tile_state_dict, strict=True)
    tile_encoder.eval()
    return tile_encoder


def split_and_extract_features(slide_path, tile_encoder, batch_size=128):
    """
    流式批处理：边遍历 tile 边提取特征，避免存储所有 tile 张量。
    """
    slide_img = Image.open(slide_path).convert("RGB")
    w, h = slide_img.size
    transform = get_gigapath_transforms()

    coords = []
    img_features = []
    batch_tensors = []
    batch_coords = []

    tile_encoder.eval()
    with torch.no_grad():
        for y in range(0, h - SPOT_SIZE, SPOT_SIZE):
            for x in range(0, w - SPOT_SIZE, SPOT_SIZE):
                spot = slide_img.crop((x, y, x + SPOT_SIZE, y + SPOT_SIZE))
                spot_np = np.array(spot)
                mean_bright = np.mean(spot_np)
                if mean_bright > 220:  # 只有亮度高时才计算标准差
                    std_val = np.std(spot_np)
                    if std_val < 25:
                        continue
                # 转换为 tensor 并加入当前 batch
                batch_tensors.append(transform(spot))
                batch_coords.append([x, y])

                # 达到 batch_size 时推理
                if len(batch_tensors) == batch_size:
                    batch = torch.stack(batch_tensors).to(DEVICE)
                    with autocast():
                        feats = tile_encoder(batch)
                    img_features.extend(feats.cpu().numpy())
                    coords.extend(batch_coords)
                    # 清空 batch
                    batch_tensors = []
                    batch_coords = []

        # 处理最后不足 batch_size 的部分
        if batch_tensors:
            batch = torch.stack(batch_tensors).to(DEVICE)
            with autocast():
                feats = tile_encoder(batch)
            img_features.extend(feats.cpu().numpy())
            coords.extend(batch_coords)

    if not coords:
        raise ValueError("未检测到任何有效 spot")

    return np.array(coords), np.array(img_features, dtype=np.float32)

# ===================== 阶段一：特征提取 =====================
def stage1_extract_all_features():
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    slide_files = []
    for d in INPUT_DIRS:
        if os.path.exists(d):
            slide_files.extend(Path(d).glob("*.tif"))
            slide_files.extend(Path(d).glob("*.tiff"))
    if not slide_files:
        print("❌ 未找到切片文件")
        return False

    print(f"🚀 阶段一：特征提取 - 共 {len(slide_files)} 个切片")
    tile_encoder = load_gigapath_tile_encoder(GIGAPATH_TILE_WEIGHT)
    success = 0
    for i, sp in enumerate(slide_files, 1):
        sample_name = sp.stem.replace("_he_image", "")
        organ_type = get_organ(sample_name)
        if not organ_type:
            print(f"⚠️ 跳过 {sample_name}：无器官信息")
            continue
        print(f"\n[{i}/{len(slide_files)}] {sample_name} ({organ_type})")
        try:
            coords, features = split_and_extract_features(str(sp), tile_encoder, batch_size=128)
            out_dir = os.path.join(OUTPUT_BASE_DIR, sample_name)
            os.makedirs(out_dir, exist_ok=True)
            np.save(os.path.join(out_dir, "coords.npy"), coords)
            np.save(os.path.join(out_dir, "img_features.npy"), features)
            print(f"   ✅ 保存特征到 {out_dir}")
            success += 1
        except Exception as e:
            print(f"   ❌ 失败: {e}")
    print(f"\n阶段一完成，成功 {success}/{len(slide_files)} 个样本")
    return success > 0

# ===================== 阶段二：STPath推理 =====================
def stage2_inference_all():
    base = Path(OUTPUT_BASE_DIR)
    sample_dirs = [d for d in base.iterdir() if d.is_dir() and (d / "coords.npy").exists() and (d / "img_features.npy").exists()]
    if not sample_dirs:
        print("❌ 未找到任何特征文件，请先运行阶段一")
        return

    print(f"\n🚀 阶段二：STPath推理 - 共 {len(sample_dirs)} 个样本")
    # 预加载目标基因（只读一次）
    df = pd.read_csv(GENE_ST_CSV_PATH, encoding="utf-8")
    gene_col = df.columns[1]
    raw_genes = df[gene_col].dropna().unique().tolist()
    with open(GENE_VOC_PATH, "r", encoding="utf-8") as f:
        stpath_gene_dict = json.load(f)
    stpath_valid_genes = set(stpath_gene_dict.keys())
    valid_genes = [gene for gene in raw_genes if gene in stpath_valid_genes]

    agent = STPathInference(
        gene_voc_path=GENE_VOC_PATH,
        model_weight_path=STPATH_MODEL_WEIGHT,
        device=TORCH_DEVICE
    )

    success = 0
    for i, d in enumerate(sample_dirs, 1):
        sample_name = d.name
        organ_type = get_organ(sample_name)
        if not organ_type:
            print(f"⚠️ 跳过 {sample_name}：无器官信息")
            continue
        print(f"\n[{i}/{len(sample_dirs)}] {sample_name} ({organ_type})")
        try:
            coords = np.load(d / "coords.npy")
            img_features = np.load(d / "img_features.npy")
            center_coords = coords + SPOT_SIZE / 2

            pred_adata = agent.inference(
                coords=coords,
                img_features=img_features,
                organ_type=organ_type,
                tech_type=TECH_TYPE,
                save_gene_names=valid_genes
            )
            pred_adata.obsm['coordinates'] = center_coords
            pred_adata.obsm['raw_corner_coordinates'] = coords
            pred_adata.write_h5ad(d / "pred_gene_expression.h5ad", compression="gzip")

            spot_index = [f"spot_{i}" for i in range(pred_adata.n_obs)]
            coords_df = pd.DataFrame(center_coords, columns=['x', 'y'], index=spot_index)
            coords_df.to_csv(d / "pred_coords.csv", index=True, sep=",", encoding="utf-8")

            expr_df = pd.DataFrame(pred_adata.X, index=spot_index, columns=pred_adata.var_names)
            expr_df.to_csv(d / "pred_gene_expression.csv", index=True, sep=",", encoding="utf-8")

            print(f"   ✅ 完成")
            success += 1
        except Exception as e:
            print(f"   ❌ 失败: {e}")

    print(f"\n阶段二完成，成功 {success}/{len(sample_dirs)} 个样本")

# ===================== 主函数 =====================
if __name__ == "__main__":
    import os as _os
    if _os.environ.get("SKIP_STAGE1") == "1":
        stage2_inference_all()
        raise SystemExit(0)
    # 阶段一：特征提取（只加载 tile_encoder）
    if stage1_extract_all_features():
        # 阶段二：STPath推理（只加载 STPath 模型）
        stage2_inference_all()
    else:
        print("阶段一失败，终止流程")