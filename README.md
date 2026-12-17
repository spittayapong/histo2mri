# histo2mri

**histo2mri** is a registration pipeline for aligning 2D histological sections with 3D MRI
volumes. It estimates the corresponding, potentially curved surface of each section in MRI
space and resamples both images onto this common surface, enabling bidirectional coordinate
mapping.

The pipeline has been tested on large sections (whole and half hemispheres) from an internal
dataset and small tissue blocks from the publicly available NextBrain dataset (Casamitjana et
al., *Nature*, 2025), covering different cutting orientations and brain regions. Registration
has been evaluated using T1-weighted MRI and histological sections stained with H&E, DAB-TBB,
and LFB.

histo2mri is also available as a Neurodesk container and as a Neurodesk webapp (see
[Installation](#installation)).

## Example registration results

![Examples of histology-to-MRI registration using histo2mri on NextBrain data](docs/images/example_registration.png)

*Examples of histology-to-MRI registration using histo2mri on publicly available NextBrain
data. Each row shows the histological section, MRI resampled onto the estimated surface,
registration checkerboard, and the estimated surface within the 3D MRI volume.*

## Installation

### Use histo2mri without installing

histo2mri is also available through [Neurodesk](https://neurodesk.org):

- **Neurodesk container:** the `histo2mri` container includes both `histo2mri` and
  `cleanslide`, so you can run them without installing Python packages yourself.
- **Neurodesk webapp:** register a section in your browser at
  [microscopyapps.sciget.org/histo2mri](https://microscopyapps.sciget.org/histo2mri/).
  Nothing needs to be installed.

The Neurodesk versions are updated by the Neurodesk team, so their release may be newer or
older than the version in this repository. Check the version shown there if you need a
specific feature.

The rest of this section explains how to install histo2mri yourself.

### Requirements

Use Python 3.11 or newer. An NVIDIA GPU is optional. Registration also runs on a CPU, more slowly.

### Install histo2mri

Clone the repository and install the base package for prepared images and masks.
We recommend using a dedicated Python environment to avoid dependency conflicts.

```bash
git clone https://github.com/spittayapong/histo2mri.git
cd histo2mri
pip install .
```

For raw slides and raw MRI scans, install both preprocessing tools from the same directory.

```bash
pip install ".[cleanslide,mri]"
```

For slides alone, use `pip install ".[cleanslide]"`. For MRI alone, use `pip install ".[mri]"`.

To verify that the installation was successful, run:

```bash
histo2mri --help
```

## Quick start

### Register a single section

**Prepared inputs** require a cleaned slide, a tissue mask, a brain-extracted T1-weighted
MRI and a brain mask.

> **Before running either example**, replace the filenames and check the [section metadata](#section-metadata).
> Use your slide's actual pixel size, orientation, rotation and flip. Copying the example
> values can give the wrong scale or place the tissue on the wrong side of the brain.

```bash
histo2mri register \
    --histo section.tif \
    --histo-mask section_mask.tif \
    --mri T1w.nii.gz \
    --mri-mask brain_mask.nii.gz \
    --orientation coronal \
    --histo-pixel-size 5 \
    --rotation 90 \
    --flip y \
    -o out/section
```

**Raw inputs** require both preprocessing tools. Supply the original slide and T1-weighted
head scan. The two flags generate both masks automatically.

```bash
histo2mri register \
    --histo raw_slide.tif \
    --cleanslide \
    --mri raw_T1w.nii.gz \
    --preprocess-mri \
    --orientation coronal \
    --histo-pixel-size 5 \
    --rotation 90 \
    --flip y \
    -o out/raw_section
```

The `-o` value sets the output prefix. For example, `-o out/section` writes
`out/section_transform_grid.npz` and the matching images and log.

### Register a BIDS dataset

To process all histological sections in a BIDS dataset, run:

```bash
histo2mri bids /path/to/bids /path/to/output participant
```

To process a specific subject and sample, run:

```bash
histo2mri bids /path/to/bids /path/to/output participant \
    --participant-label NBEX919 \
    --sample-label P2306
```

See [BIDS dataset structure](#bids-dataset-structure) for the required directory structure and
metadata.

For raw inputs, add `--cleanslide`, `--preprocess-mri` or both to either command.
For all options, add `--help` after `register`, `bids` or `preprocess-mri`.

## Input data

histo2mri supports registration from individual image files or a BIDS dataset.

### Required images

| Image | Prepared inputs | Raw inputs |
|---|---|---|
| Histology | Inverted grayscale TIFF with zero background and a binary tissue mask (TIFF) | Raw TIFF with `--cleanslide` to generate the tissue mask |
| T1-weighted MRI | Brain-extracted 3D NIfTI and a matching binary brain mask (NIfTI) | Raw T1-weighted NIfTI with `--preprocess-mri` to generate the brain mask |

You can combine a prepared slide with a raw MRI or vice versa. A colour TIFF is optional
for quality control (QC) overlays.

### Histology preprocessing

With `--cleanslide`, [cleanslide](https://github.com/spittayapong/cleanslide) removes background
and mounting artefacts from the raw TIFF, crops it to the tissue and creates the tissue mask.

### MRI preprocessing

MRI preprocessing corrects uneven brightness, creates a brain mask, crops around the brain,
and adjusts the scan to use equal spacing in all three directions when needed.

Use this command to prepare a scan before registration.

```bash
histo2mri preprocess-mri --mri sub-01_T1w.nii.gz -o mri/sub-01
```

This writes the prepared T1w (`mri/sub-01_T1w.nii.gz`), the brain mask
(`mri/sub-01_desc-brain_mask.nii.gz`), a JSON file with the preparation details, and the QC
image `mri/sub-01_qc_00_mri_preproc.png`. Check the mask in the QC image before registering: a
mask that cuts off brain or keeps non-brain tissue gives a poor registration.

You can also add `--preprocess-mri` to `register` or `bids`. With `register`, supply the raw
scan as `--mri` and omit `--mri-mask`. With `bids`, each participant's scan is prepared once
in `<output_dir>/mri_preproc/`. The input dataset stays unchanged.

<details>
<summary>MRI preprocessing steps and offline setup</summary>

1. N4 bias-field correction (SimpleITK, Otsu foreground mask).
2. [SynthSeg 2.0](https://github.com/BBillot/SynthSeg) segmentation in its default mode (flip
   averaging and topology postprocessing).
3. Brain mask: all labels except background, CSF, choroid plexus, and the lateral, inferior
   lateral and third ventricles (labels 0, 4, 5, 14, 24, 31, 43, 44, 63), followed by a 3D
   binary closing.
4. Masking of the corrected T1w (background = 0), and a crop to the mask plus a 5 mm margin
   (`--crop-margin-mm`).
5. If the voxels are anisotropic (largest / smallest spacing > 1.05), resampling to isotropic
   voxels of the smallest spacing (T1w linear, mask nearest neighbour). Isotropic volumes keep
   their native voxels.

The SynthSeg model (~53 MB) downloads automatically on first use.
To use a local model, pass `--synthseg-model PATH` or set `HISTO2MRI_SYNTHSEG_MODEL`
to the model path. Set `HISTO2MRI_OFFLINE=1` to prevent downloads.

</details>

### Section metadata

Compare the slide with the MRI in the radiological view of FSLeyes or MRIcron.
Check the viewer's left and right labels. Measure the rotation and flip as displayed,
then **rotate first and flip second** when checking how the slide should line up.

| Single-section option | BIDS field | What to enter |
|---|---|---|
| `--histo-pixel-size` | `PixelSize` | Pixel size in µm. On the command line, give one value for square pixels or two values in X, Y order. |
| `--orientation` | `SectionOrientation` | Cutting plane (`axial`, `coronal` or `sagittal`) |
| `--rotation` | `SectionRotation` | In-plane angle in degrees, positive counter-clockwise |
| `--flip` | `SectionFlip` | `x` for left-right mirroring, `y` for top-bottom or `""` for none. `xy` turns the slide 180° without mirroring it. |

> **A wrong flip can silently register tissue to the wrong side of the brain.**
> The result may look plausible. Verify the side against your section records.

<details>
<summary>Viewer axes and coordinates on the original slide</summary>

Screen right and down correspond to left and inferior for coronal views, anterior and
inferior for sagittal views, and left and posterior for axial views.

For a cropped TIFF, include `crop_origin_xy` and `source_shape_hw` under `Measurements`
in the cleaned image's JSON file to map points back to the original slide. Without these
fields, coordinates refer to the supplied TIFF.

</details>

### BIDS dataset structure

The pipeline reads one section at a time from a BIDS dataset, with the histology and the brain
mask taken from two derivative pipelines. With `<sub>` = `sub-<subject>` and `<base>` =
`<sub>_sample-<sample>_stain-<stain>`:

```
<bids_root>/
  <sub>/anat/<sub>_T1w.nii.gz                             MRI
  <sub>/micr/<base>_BF.json                               section metadata (see above)
  derivatives/brainmask/<sub>/anat/<sub>_desc-brain_mask.nii.gz
  derivatives/cleanslide/<sub>/micr/<base>_desc-clean_BF.tif    histology, greyscale
                                   <base>_desc-clean_BF.json   its pixel size
                                   <base>_desc-tissue_mask.tif tissue mask
                                   <base>_desc-cleanrgb_BF.tif optional, QC overlays only
```

- With `--preprocess-mri`, you can omit `derivatives/brainmask`.
- With `--cleanslide`, you can omit `derivatives/cleanslide`. Supply the raw TIFF and JSON.
- For prepared slides, include `PixelSize` and `PixelSizeUnits` in `<base>_desc-clean_BF.json`.
  Keep the three `Section` fields in `<base>_BF.json` even when using prepared slides.

Replace the example values in `<base>_BF.json` with your own measurements.

```json
{
  "PixelSize": [4.0, 4.0],
  "PixelSizeUnits": "um",
  "SectionOrientation": "coronal",
  "SectionRotation": 0,
  "SectionFlip": "x"
}
```

## Outputs and coordinate mapping

For each registered section, histo2mri generates a transformation file, registration
visualisations and a processing log.

For single-section registration, files are saved using the specified output prefix. For BIDS
registration, outputs are organised by subject and section under `<output_dir>/<sub>/<base>/`.

| Output suffix | Description |
|---|---|
| `_transform_grid.npz` | Transformation data for bidirectional coordinate mapping. |
| `_histo_in_mri_space.png` | Histology displayed on the fitted surface in MRI space. |
| `_mri_on_histo.png` | MRI resampled at the original histology pixel resolution. |
| `_process.log` | Registration processing log. |

### Stage-by-stage quality control

Both commands save the numbered figures by default. Each filename starts with the section
prefix. The two single-panel PNGs above are saved separately.

- **Masks** — If you used preprocessing, check `_qc_00_*` for missing tissue or background included in the masks.
- **Alignment** — In `_qc_06_refined_sheet.png`, check whether anatomical boundaries line up across checkerboard tiles.
- **Location** — In `_qc_07_sheet_in_mri_volume.png`, verify the side, position and tilt of the section in the brain.
- **Fine detail** — Compare the MRI with the full-resolution slide in `_qc_08_mri_on_histology.png`
  and the colour overlay in `_qc_09_mri_on_histology_rgb.png` when available.

With `--cleanslide`, `register` also writes `_cleanslide_outputs.png`. The BIDS command
keeps the original cleaning panels in `<output_dir>/cleanslide/qc/` and includes stage 00
in the section folder. Stages 08 and 09 and the standalone MRI-on-histology panel require
usable support for mapping back to full resolution. To set the checkerboard
tile width for stages 08 and 09 to N pixels, use `--mri-on-histo-tile-size N`.

<details>
<summary>All quality-control figures</summary>

| Output suffix | What to inspect |
|---|---|
| `_qc_00_cleanslide_stages.png` | Cleaning stages from the raw slide to the tissue mask and cleaned histology (with `--cleanslide`). |
| `_qc_00_mri_preproc.png` | Prepared T1w in three planes with the brain mask outline (with `--preprocess-mri`). |
| `_qc_01_preprocessed_inputs.png` | Prepared histology, tissue mask, masked MRI slice at the selected z centre and brain mask. |
| `_qc_02_patch_matches.png` | Matched histology and MRI patches, scores and mask overlap. |
| `_qc_03_roi_plane_3d.png` | Matched points and fitted region-of-interest (ROI) plane in 3D and side views. |
| `_qc_04_roi_support.png` | Convex hulls of the matches on the histology and ROI plane. |
| `_qc_05_initial_surface.png` | Histology, valid region, MRI and checkerboard on the initial plane plus residual TPS, before refinement. |
| `_qc_06_refined_sheet.png` | The same four panels after curved-sheet refinement. |
| `_qc_07_sheet_in_mri_volume.png` | Full sheet in 3D and three orthogonal MRI slices. Each slice shows only the sheet voxels intersecting it. |
| `_qc_08_mri_on_histology.png` | MRI on full-resolution histology and checkerboards. |
| `_qc_09_mri_on_histology_rgb.png` | MRI overlay on colour histology (when RGB is available). |

</details>

### Coordinate mapping

Use `_transform_grid.npz` to map slide pixels to MRI voxels or physical coordinates and
points on the fitted MRI surface back to slide pixels. You can also resample the MRI
onto the full-resolution slide or the histology onto the fitted surface.

<details>
<summary>Transformation file specification</summary>

`<base>_transform_grid.npz` The transform file contains the data needed to rebuild the pixel-by-pixel mapping between histology and MRI.
If the cleaned slide’s JSON sidecar records the crop location and original image size, you can also map points
back to the original slide before cleaning.

**The sheet**, on the common canvas of shape `(Hc, Wc)`:

| field | contents |
|---|---|
| `xyz_norm_final` | `(Hc, Wc, 3)` MRI position `(x, y, z)` divided by `(X-1, Y-1, Z-1)` |
| `xy_hist_map` | `(Hc, Wc, 2)` histology position in canvas-histology pixels |
| `valid_surf` | `(Hc, Wc)` 1 where the sheet is inside the volume, the image and its mask |
| `histo_on_surface`, `mri_on_surface` | `(Hc, Wc)` the histology resampled on the sheet, and the MRI sampled on it |
| `ox_h`, `oy_h`, `G_e1`, `G_e2` | the canvas offset and the in-plane axes of the global plane |

**To the histology files.** `A_common_to_hr` maps a canvas pixel to a pixel of the
full-resolution histology *as loaded*, that is after the rotation and flip. `A_hr_to_tif`
undoes those, giving a pixel of the cleanslide TIFF named by `histo_source`; adding
`crop_origin_xy` reaches the raw `_BF.tif`, whose shape is `source_shape_hw`.

**To the MRI file and to millimetres.** `mri_origin`, `mri_spacing`, `mri_direction` and
`mri_size` describe the permuted volume, so a sheet position becomes world millimetres —
which is what a 3D viewer needs. `mri_permute`, `mri_view_flip`, `mri_orientation` and
`mri_canonical` say how that volume was built from `mri_source`, so the in-plane reversal, the
permutation and the LPS reorientation can be undone to reach the stored grid.

`subject_id`, `sample`, `stain`, `section_id` and `profile` identify the run.

</details>

See the [notebooks](notebook/) for further examples.

## Limitations

- **Small sections:** Registration may be less reliable for sections that contain limited
  anatomical features at MRI resolution, resulting in insufficient feature matches for robust
  surface estimation.
- **Initial orientation:** Correct cutting orientation, in-plane rotation and flipping must be
  provided. Incorrect initial orientation, particularly mirroring, may lead to incorrect
  registration.
- **Section tilt:** The fine-matching search range is limited to ±24 mm around the initial slice
  estimate. Strongly tilted or very large sections may extend beyond this range.
- **Input quality:** Registration accuracy depends on histology preprocessing, tissue
  segmentation and the quality of the input MRI.

Users are encouraged to visually inspect the generated quality-control figures before using the
registration outputs for downstream analyses.

## Citation

Cite the software with the metadata in [CITATION.cff](CITATION.cff), which GitHub also
offers through its "Cite this repository" button:

> Pittayapong, S., Bachratá, B., Erber, I., Endmayr, V., Menard, C., Bogner, W.,
> Höftberger, R., Hametner, S., & Grabner, G. *Single-Section Histology-MRI Brain
> Registration: An Automated 2D-to-3D Approach Without Auxiliary Data* (version 0.2.0)
> [Computer software]. https://github.com/spittayapong/histo2mri

## License

MIT; see [LICENSE](LICENSE).
