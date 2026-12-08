# Path placeholders

At release time, machine-specific absolute paths in the Python, R and shell
files were replaced textually with neutral placeholders. This keeps the code
readable without publishing the internal analysis filesystem.

| Placeholder | Replaces |
|---|---|
| `/path/to/histoviriomics/analysis` | The working directory containing the `R1.*`, `R2.*`, `Atera_validation` and `Validation_Figures` analysis directories |
| `/path/to/histoviriomics` | The parent data root, including `slices/` and staging directories |
| `/path/to/models` | STPath, Loki and related model checkouts/weights |
| `/path/to/data` | Measured-data root used by the Xenium scripts |
| `/path/to/tcga` | TCGA/GDC working tree |
| `/path/to/resources` | MSigDB and KEGG GMT resources |
| `/path/to/software` | Python/R installations used by the analysis environment |

## Scratch paths still present

A few scripts intentionally use scratch locations. They are harmless but are
not reproducible without the corresponding intermediate files:

- `R1.1_Xenium_validation/scripts/01_map_spots.py` — loads a SIFT affine matrix
  from `/tmp/hvo_align/sift_M.npy`; regenerate it from the registration step or
  place the matrix at a stable path.
- `R1.3_sensitivity/k_sweep/code/benchmark.py` and `validate_k9.py` — read
  `/tmp/sample_inventory.csv`; generate the inventory from the resource
  manifest.
- `Atera_validation/scripts/` and `R2.5_validation/hest_pilot/` — prepend
  `/tmp/stpath_stub` to `sys.path`; this was an import shim. Remove the line or
  point it at the STPath checkout.
- `R2.5_validation/tcga_pilot/loki_pilot/scripts/validate_fidelity.py` — the
  pilot component is read from `HV_PILOT_COMPONENT` and defaults to a
  placeholder `TCGA-XX-XXXX-01Z-00-DX1.comp01`; set it to the component you
  want to validate.
- `R2.5_validation/spot_set_comparison/verify_scripts/` — write verification
  outputs under `/tmp/verify_spot_set`.
- `Validation_Figures/scripts/build_S11.py` — reads `/tmp/agent_clinprobe/` and
  `/tmp/agent_probe/`; regenerate those intermediate tables from the R2.5
  statistics, or edit the paths.

## Checking for remaining machine paths

```bash
grep -RInE '/data[0-9]+/|/tmp/' analysis | head
```

Update any remaining constants before running on a new host.
