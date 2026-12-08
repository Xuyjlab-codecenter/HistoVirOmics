import os, re, json, csv, glob, math, statistics
import tifffile
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = '/path/to/histoviriomics'
SLICES = os.path.join(ROOT, 'slices')
TCGA = os.path.join(ROOT, '辅助材料/TCGA-WSI')
HEST = '/path/to/data/MOXING/空转真实数据/HEST-1k'
OUT = os.path.join(ROOT, '改稿工作区/R2.8_mpp')

resource_ids = sorted(os.listdir(SLICES))
uuid_ids = [x for x in resource_ids if len(x) == 36 and x.count('-') == 4]
hest_ids = [x for x in resource_ids if x not in uuid_ids]
assert len(resource_ids) == 1007 and len(uuid_ids) == 817 and len(hest_ids) == 190, (len(resource_ids), len(uuid_ids), len(hest_ids))

def svs_mpp(path):
    """Return (mpp_x, mpp_y, source). SVS ImageDescription usually carries MPP."""
    try:
        with tifffile.TiffFile(path) as t:
            desc = t.pages[0].tags.get('ImageDescription')
            s = desc.value if desc is not None else ''
            m = re.search(r'MPP\s*=\s*([0-9]*\.?[0-9]+)', s)
            if m:
                v = float(m.group(1))
                return v, v, 'ImageDescription MPP'
            # fallback: TIFF resolution
            xr = t.pages[0].tags.get('XResolution')
            yr = t.pages[0].tags.get('YResolution')
            ru = t.pages[0].tags.get('ResolutionUnit')
            if xr and yr and ru is not None and int(ru.value) == 3:
                xv = 10000.0 / (xr.value[0] / xr.value[1])
                yv = 10000.0 / (yr.value[0] / yr.value[1])
                return xv, yv, 'TIFF XResolution'
    except Exception as e:
        return None, None, f'error:{type(e).__name__}'
    return None, None, 'missing'

# TCGA / HCMI-CGCI
tcga_rows = []
for sid in uuid_ids:
    svs = glob.glob(os.path.join(TCGA, sid, '*.svs'))
    if not svs:
        tcga_rows.append((sid, None, None, 'no_svs'))
        continue
    mx, my, src = svs_mpp(svs[0])
    tcga_rows.append((sid, mx, my, src))

# HEST-1k
hest_map = {}
for dp, dn, fn in os.walk(HEST):
    b = os.path.basename(dp)
    if b in hest_ids:
        hest_map.setdefault(b, []).append(dp)
hest_rows = []
for sid in hest_ids:
    ds = hest_map.get(sid, [])
    if not ds:
        hest_rows.append((sid, None, None, 'no_sample_dir'))
        continue
    d = ds[0]
    js = sorted(glob.glob(os.path.join(d, '*.json')))
    est = emb = None
    if js:
        try:
            j = json.load(open(js[0]))
            est = j.get('pixel_size_um_estimated')
            emb = j.get('pixel_size_um_embedded')
        except Exception:
            pass
    val = None; src = 'missing'
    for cand, label in [(est, 'JSON pixel_size_um_estimated'), (emb, 'JSON pixel_size_um_embedded')]:
        if cand is not None and not (isinstance(cand, float) and math.isnan(cand)) and cand > 0:
            val = float(cand); src = label; break
    if val is None:
        tifs = sorted(glob.glob(os.path.join(d, '*.tif')))
        if tifs:
            try:
                with tifffile.TiffFile(tifs[0]) as t:
                    xr = t.pages[0].tags.get('XResolution')
                    ru = t.pages[0].tags.get('ResolutionUnit')
                    if xr and ru is not None and int(ru.value) == 3:
                        val = 10000.0 / (xr.value[0] / xr.value[1]); src = 'TIFF XResolution'
            except Exception:
                pass
    hest_rows.append((sid, val, val, src))

# final table: resource order (UUIDs then HEST), two columns
rows = []
for sid, mx, my, src in tcga_rows:
    if mx is None:
        rows.append((sid, None, src))
    else:
        v = (mx + (my if my is not None else mx)) / 2.0 * 3.0
        rows.append((sid, v, src + ' x3'))
for sid, mx, my, src in hest_rows:
    rows.append((sid, mx, src))

missing = [r for r in rows if r[1] is None]
assert not missing, missing[:20]
assert len(rows) == 1007

csv_path = os.path.join(OUT, 'tables', 'Supplementary_Table_S18_mpp.csv')
with open(csv_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['sample_id', 'mpp_um_per_px'])
    for sid, v, src in rows:
        w.writerow([sid, f'{v:.6f}'])

# summary
def summ(vals):
    return dict(n=len(vals), median=statistics.median(vals), min=min(vals), max=max(vals))
tcga_vals = [r[1] for r in tcga_rows if r[1] is not None]
hest_vals = [r[1] for r in hest_rows if r[1] is not None]
summary = {
    'n_total': len(rows),
    'n_tcga': len(tcga_vals),
    'n_hest': len(hest_vals),
    'tcga_raw_mpp': summ([(r[1] + (r[2] if r[2] else r[1])) / 2 for r in tcga_rows if r[1] is not None]),
    'tcga_converted_x3': summ([(r[1] + (r[2] if r[2] else r[1])) / 2 * 3 for r in tcga_rows if r[1] is not None]),
    'hest': summ(hest_vals),
    'tcga_sources': {},
    'hest_sources': {},
}
for r in tcga_rows:
    summary['tcga_sources'][r[3]] = summary['tcga_sources'].get(r[3], 0) + 1
for r in hest_rows:
    summary['hest_sources'][r[3]] = summary['hest_sources'].get(r[3], 0) + 1
json_path = os.path.join(OUT, 'data', 'mpp_summary.json')
json.dump(summary, open(json_path, 'w'), indent=2)
print(json.dumps(summary, indent=2))

# DOCX: title + two-column table
doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Cm(2.0)
sec.top_margin = sec.bottom_margin = Cm(2.0)
p = doc.add_paragraph()
r = p.add_run('Supplementary Table S18 | Slide-level mpp values used in HistoVirOmics.')
r.bold = True
r.font.size = Pt(9)
p = doc.add_paragraph()
r = p.add_run('mpp, micrometres per pixel; values correspond to the image resolution used by HistoVirOmics. Sample IDs are HCMI/CGCI UUIDs or HEST-1k labels.')
r.font.size = Pt(7.5)
tbl = doc.add_table(rows=1, cols=2)
tbl.style = 'Table Grid'
hdr = tbl.rows[0].cells
for i, txt in enumerate(['Sample ID', 'mpp (µm pixel⁻¹)']):
    hdr[i].text = ''
    run = hdr[i].paragraphs[0].add_run(txt)
    run.bold = True
    run.font.size = Pt(7.5)
for sid, v, src in rows:
    cells = tbl.add_row().cells
    cells[0].text = sid
    cells[1].text = f'{v:.6f}'
    for c in cells:
        for par in c.paragraphs:
            for run in par.runs:
                run.font.size = Pt(6.5)
# repeat header row
trPr = tbl.rows[0]._tr.get_or_add_trPr()
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
th = OxmlElement('w:tblHeader'); th.set(qn('w:val'), 'true'); trPr.append(th)
docx_path = os.path.join(OUT, 'tables', 'Supplementary_Table_S18_mpp.docx')
doc.save(docx_path)
print('WROTE', csv_path)
print('WROTE', docx_path)
