#!/usr/bin/env python
"""Generate REPORT.md for the Loki TCGA-BRCA crop pilot from run_manifest.json."""
import json
import os

import pandas as pd

ROOT = '/path/to/histoviriomics/analysis/R2.5_validation/tcga_pilot/loki_pilot'


def fmt_int(x):
    return f'{int(x):,}'


def main():
    with open(os.path.join(ROOT, 'run_manifest.json'), encoding='utf-8') as fh:
        m = json.load(fh)
    comps = m['components']
    ck = m['checkpoint']
    method = m['method']

    lines = []
    A = lines.append
    A('# Loki TCGA-BRCA 组织裁剪块打分 pilot 报告')
    A('')
    A(f"生成时间：{m['generated_at']}  ")
    A(f"执行主机：`{m['host']}`  ")
    A(f"脚本：`{m['script']}`  ")
    A(f"命令：`{m['command']}`")
    A('')
    A('## 1. 范围与结论')
    A('')
    A('- **单癌种**：本 pilot 只包含 TCGA-BRCA，共 5 张 WSI、5 个组织连通分量（component），'
      '不包含任何泛癌/pan-cancer 样本（符合队列验证必须单癌种的要求）。')
    A(f'- 输入仅为 `tissue_crops/crops/` 下的 **裁剪后组织 TIFF**（0.5 µm/px）；'
      f'未打开任何完整 WSI，未写入 `/data4` 或数据库。')
    A(f"- 共对 **{fmt_int(m['total_spots_scored'])}** 个合格 spot 输出了 tumor / immunity / mesenchyme 分数"
      f"（总网格 {fmt_int(sum(s['n_grid_spots'] for s in comps))} 个候选，合格率 "
      f"{100*m['total_spots_scored']/sum(s['n_grid_spots'] for s in comps):.2f}%）。")
    n_tum = sum(s['n_tumor_gt_0_5'] for s in comps)
    A(f"- 全 pilot 的 `tumor > 0.5` spot 共 {fmt_int(n_tum)} 个，占全部合格 spot "
      f"**{100*n_tum/m['total_spots_scored']:.2f}%**（注意：这是逐 component 相对分数，不是绝对肿瘤概率）。")
    A(f"- 5 个 component 全部完成；总墙钟时间 **{m['total_runtime_seconds']/60:.1f} min**"
      f"（纯逐 component 计时合计 {m['sum_component_runtime_seconds']/60:.1f} min）。")
    A('- 无 blocker。')
    A('')
    A('## 2. 方法（与 Loki 作者 pipeline 对齐）')
    A('')
    A(f"- 模型：`{ck['architecture']}`，LoKi 包版本 `{ck['loki_package_version']}`。")
    A(f"- checkpoint：`{ck['path']}`，{ck['size_bytes']/1e9:.3f} GB；"
      f"md5=`{ck['md5']}`；sha256=`{ck['sha256']}`。")
    if 'checkpoint_name' in ck:
        A(f"- checkpoint 元数据：name=`{ck.get('checkpoint_name')}`, epoch=`{ck.get('checkpoint_epoch')}`，"
          f"state_dict keys={ck.get('state_dict_keys')}。")
    A(f"- Patch：**{method['patch_size_px']}×{method['patch_size_px']} px @ "
      f"{method['resolution_um_per_px']} µm/px（= 56 µm）**，stride **{method['stride_px']} px**（50% 重叠），"
      '与 `process_slide.py` / `allslide_annotation.py` 一致。')
    A('- 空白/低对比过滤：patch 灰度均值 ≥ 50/255，且 p99−p1 ≥ 0.05（skimage rgb2gray 权重），'
      '与作者脚本相同。')
    A('- 图像预处理：112→224 双三次插值（antialias）+ ImageNet 归一化；'
      '在 GPU 上等价实现 open_clip 的 `preprocess`。3000 个真实 patch 上与 PIL+fp32 的 embedding 余弦相似度'
      '均值 0.99992（最低 0.9965），见 7.1 节。')
    A('- 区域打分：图像 embedding 与 marker-gene 文本 embedding 的余弦相似度；'
      '每个 component 内做 min-max 归一化，并 cap 在 [q10, q99]（作者 `calculate_region_weight` 原逻辑）。')
    n_imm = len(pd.read_csv('/path/to/models/Loki-main/immunity_marker.csv').iloc[:, 0].dropna().unique())
    n_mes = len(pd.read_csv('/path/to/models/Loki-main/mesenchye_marker.csv').iloc[:, 0].dropna().unique())
    A(f"- marker 文本：tumor 固定 20 个基因；immunity {n_imm} 个 marker；"
      f"mesenchyme {n_mes} 个 marker。")
    A('- **注意**：min-max 是每个 component 独立的，因此分数是切片内相对分数，不能直接跨切片比较；'
      '`tumor > 0.5` 也只在 component 内用于定义肿瘤 spot。')
    A('')
    A('## 3. 每个 component 的结果')
    A('')
    A('| slide | comp | crop px | 网格 spot | 合格 spot | 合格率 | tumor>0.5 | tumor>0.5 比例 | tumor 中位数 | 运行时间 (s) | 峰值 RAM (GB) | GPU 峰值 (GB) |')
    A('|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for s in comps:
        A(f"| {s['slide_submitter_id']} | {s['component_id']} | "
          f"{s['crop_saved_width']}×{s['crop_saved_height']} | {fmt_int(s['n_grid_spots'])} | "
          f"{fmt_int(s['n_spots_scored'])} | {100*s['scored_fraction']:.2f}% | "
          f"{fmt_int(s['n_tumor_gt_0_5'])} | {100*s['frac_tumor_gt_0_5']:.2f}% | "
          f"{s['tumor_score_median']:.3f} | {s['runtime_seconds']:.1f} | "
          f"{s['peak_rss_gb']:.1f} | {s['gpu_peak_allocated_gb']:.1f} |")
    A('')
    A('补充统计（均值 / 中位数）：')
    A('')
    A('| slide | comp | tumor mean | tumor median | immunity mean | immunity median | mesenchyme mean | mesenchyme median |')
    A('|---|---:|---:|---:|---:|---:|---:|---:|')
    for s in comps:
        A(f"| {s['slide_submitter_id']} | {s['component_id']} | {s['tumor_score_mean']:.3f} | "
          f"{s['tumor_score_median']:.3f} | {s['immunity_score_mean']:.3f} | {s['immunity_score_median']:.3f} | "
          f"{s['mesenchyme_score_mean']:.3f} | {s['mesenchyme_score_median']:.3f} |")
    A('')
    A('## 4. 运行环境与资源')
    A('')
    A(f"- GPU：**{m['gpu']}**（{m['gpu_total_memory_gb']:.1f} GB），CUDA {m['cuda']}，torch {m['torch']}；"
      '实际在 GPU 1 上运行（GPU 0 被其他任务占用）。')
    A(f"- CPU：{m['cpu_count']} 核；TIFF 解码与 patch 过滤在 CPU，ViT 编码在 GPU。")
    A(f"- 进程峰值 RSS：**{m['peak_process_rss_gb']:.1f} GB**（VmHWM，出现在最大的一个组织块；"
      f"该块单块采样峰值为 {max(s['peak_rss_gb'] for s in comps):.1f} GB）。")
    A(f"- 总墙钟时间：**{m['total_runtime_seconds']/60:.1f} min**。")
    A('')
    A('## 5. 输出文件')
    A('')
    A('目录：`' + ROOT + '/per_component/<slide>.compNN/`')
    A('')
    A('| 文件 | 内容 |')
    A('|---|---|')
    A('| `multi_region_spot_weight.csv` | **数据库格式**：`spot,tumor,immunity,mesenchyme`（已修正作者脚本的 `mesenchye` 拼写），分数 0–1 |')
    A('| `spot_coords.csv` | `spot,slide_submitter_id,case_submitter_id,project,component_id,x_crop_px,y_crop_px,x_wsi_l0_px,y_wsi_l0_px,x_um,y_um,crop_mpp,level0_mpp` |')
    A('| `spots_with_coords.csv` | 分数 + 坐标合并表 |')
    A('| `db_compat/multi_region_spot_weight.csv` | 生产 `histo/` 兼容：`spot,tumor,immunity,mesenchye`；spot 为局部 `patch_%06d` |')
    A('| `db_compat/multi_region_spot_coords.csv` | 生产兼容：`spot,X,Y`（X/Y 为 crop 像素） |')
    A('| `summary.json` | 该 component 的完整指标 |')
    A('')
    A('全局文件：')
    A('')
    A('| 文件 | 内容 |')
    A('|---|---|')
    A('| `component_summary.csv` | 5 个 component 的汇总表 |')
    A('| `run_manifest.json` | 模型、checkpoint 哈希、参数、资源、全部 component 明细 |')
    A('| `validation_checks.json` | 行数/分数范围/坐标边界/spot 唯一性检查 |')
    A('| `logs/` | 运行日志 |')
    A('')
    A('## 6. 坐标映射')
    A('')
    A('crop TIFF 由源 level-0 以 2×2 block averaging 得到（`downsample_from_level0 = 2`）。'
      '对 crop 像素 `(x_crop, y_crop)`：')
    A('')
    A('```')
    A('x_wsi_l0 = x0 + x_crop × downsample_from_level0')
    A('y_wsi_l0 = y0 + y_crop × downsample_from_level0')
    A('x_um     = x_wsi_l0 × level0_mpp_x')
    A('y_um     = y_wsi_l0 × level0_mpp_y')
    A('```')
    A('')
    A('其中 `x0,y0` 为该 component 的 crop 在源 level-0 中的偏移（见 `crop_meta_all.json`）；'
      'spot 坐标为 patch 中心。由于 level-0 像素中心与 2×2 平均的 0.5 px 差异，映射不确定度 ≤ 0.5 level-0 px（约 0.12 µm）。')
    A('')
    A('## 7. 检查与限制')
    A('')
    A('- 已检查：每个 component 的 weight/coord 行数一致且等于 summary；spot 唯一；分数均在 [0,1]；'
      'crop 坐标在 crop 边界内；WSI level-0 坐标在 crop box 内；spot 编号连续。')
    A('- 覆盖度 sanity check：合格 spot 以 28×28 µm 网格计的面积 / crop 组织面积 = '
      '1.01–1.21（E9 1.11、A1ES 1.01、AR 1.02、EW 1.21、A18Q 1.10），'
      '说明过滤后的 spot 基本覆盖组织；EW 偏高与淡染脂肪/间质通过对比度过滤一致。')
    A('- 作者 pipeline 的空白过滤是 patch 级的，本 pilot 未额外用组织 mask 限制 spot；'
      '低对比空白区域已被过滤，但淡染脂肪/间质可能保留。')
    A('- 每个 component 独立 min-max，跨切片比较前需要重新校准（例如用固定参考分布或 z-score）。')
    A('- 112 px @ 0.5 µm/px 对应 56 µm，patch 会先上采样到模型输入 224 px；这是作者脚本的既定用法，'
      '不是本 pilot 引入的改动。')
    A('- **文本 marker 截断**：CoCa 文本编码器上下文为 76 token。tumor 的 20 个基因可全部编码'
      '（63 token）；immunity 的 107 个 marker 只有约前 25 个能进入编码（约 76 token 截断）；'
      'mesenchyme 的 187 个 marker 只有约前 26 个能进入编码。这是 `process_slide.py` 原始行为，'
      '本 pilot 为与生产 `histo/` 分数保持一致而未修改。若需要完整 marker 集，应改为逐个 marker 编码后'
      '取平均或分块编码（属于方法变更，需重新生成全部分数）。')
    A('- 仅使用 marker-gene 文本相似度，不涉及 Tangram 单细胞解卷积或基因表达预测。')
    vpath = os.path.join(ROOT, 'validation_fidelity.json')
    if os.path.exists(vpath):
        with open(vpath, encoding='utf-8') as fh:
            v = json.load(fh)
        A('')
        A('### 7.1 预处理与 marker 截断敏感性（抽查）')
        A('')
        A(f"在 `{v['component']}` 上随机抽取 {v['n_patches']} 个合格 patch 做对照：")
        A('')
        pp = v['preprocess']
        A(f"- 预处理一致性：GPU resize+AMP 与作者 PIL+fp32 的 image embedding 余弦相似度 "
          f"均值 {pp['embedding_cosine_mean']:.6f}（最低 {pp['embedding_cosine_min']:.6f}，"
          f"p1 {pp['embedding_cosine_p01']:.6f}）；PIL 路径 {pp['pil_fp32_sec']:.1f}s vs "
          f"GPU 路径 {pp['gpu_amp_sec']:.1f}s。")
        A('')
        A('| 区域 | 预处理 Spearman | 平均绝对差 | concat-text >0.5 | 逐 marker 均值 >0.5 | concat vs 逐 marker Spearman |')
        A('|---|---:|---:|---:|---:|---:|')
        for name in ['tumor', 'immunity', 'mesenchyme']:
            cp = v[f'cross_preprocess__{name}']
            auth = v[f'author_pil_fp32__{name}']
            A(f"| {name} | {cp['spearman']:.4f} | {cp['mean_abs_diff']:.4f} | "
              f"{100*cp['frac_gt_0_5_author']:.2f}% | "
              f"{100*auth['per_marker_mean']['frac_gt_0_5']:.2f}% | "
              f"{auth['spearman_concat_vs_per_marker']:.4f} |")
        A('')
        A('说明：`concat-text` 是作者 pipeline 的做法（整串 marker 一次编码，长串会被 CLIP 截断）；'
          '`逐 marker 均值` 是逐个 marker 编码后取平均相似度。tumor 的 20 个基因全部可编码，'
          '因此 tumor 分数不受截断影响；immunity / mesenchyme 的整串编码只覆盖前约 25 / 26 个 marker。'
          'tumor 的 `concat vs 逐 marker` Spearman 也列在上表，供判断两种文本构造方式的一致性。')
    A('')
    A('## 8. Blocker')
    A('')
    A('- **无 blocker**。5 个 component 全部成功；未修改 TCGA、`crop_meta` 或数据库。')
    A('')
    A('## 9. 复现命令')
    A('')
    A('```bash')
    A('source /path/to/software/anaconda3/etc/profile.d/conda.sh')
    A('conda activate loki_env')
    A('cd ' + ROOT)
    A('CUDA_VISIBLE_DEVICES=1 python scripts/run_loki_pilot.py --batch-size 256')
    A('python scripts/postprocess_validate.py')
    A('python scripts/make_report.py')
    A('```')
    A('')

    out = os.path.join(ROOT, 'REPORT.md')
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))
    print('wrote', out)


if __name__ == '__main__':
    main()
