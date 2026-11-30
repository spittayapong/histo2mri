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

## Example registration results

Representative registration results using the publicly available NextBrain dataset.

![Examples of histology-to-MRI registration using histo2mri on NextBrain data](docs/images/example_registration.png)

*Examples of histology-to-MRI registration using histo2mri on publicly available NextBrain
data. Each row shows the histological section, MRI resampled onto the estimated surface,
registration checkerboard, and the estimated surface within the 3D MRI volume.*

## Installation

### Requirements

- Python: 3.11 or newer
- PyTorch: 2.2 or newer. A plain `pip install` gives the CPU build; for GPU support, install the
  CUDA build of torch that matches your driver before installing histo2mri.
- CUDA: optional. The pipeline also runs on the CPU, more slowly.

### Install histo2mri

Clone the repository and install the package using pip. We recommend using a dedicated Python
environment to avoid dependency conflicts.

```bash
git clone https://github.com/spittayapong/histo2mri.git
cd histo2mri
pip install .
```

To verify that the installation was successful, run:

```bash
histo2mri --help
```

## Quick start

### Register a single section

To register a histological section to a 3D MRI volume, run:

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

Adjust the pixel size (in µm), orientation, rotation and flip according to your histological
section. The registration outputs, including transformation data and quality-control figures,
are saved with the prefix `out/section`.

See [Input data](#input-data) for image preparation and coordinate conventions.

### Register a BIDS dataset

To process all histological sections in a BIDS dataset, run:

```bash
histo2mri bids /path/to/bids /path/to/output participant
```

To process a specific subject and sample, run:

```bash
histo2mri bids /path/to/bids /path/to/output participant \
    --participant-label NBP5816 \
    --sample-label A2109
```

See [BIDS dataset structure](#bids-dataset-structure) for the required directory structure and
metadata.

For all available command-line options, run:

```bash
histo2mri register --help
histo2mri bids --help
```

## Input data

histo2mri supports registration from individual image files or a BIDS dataset.

### Required images

| Input | Format | Description |
|---|---|---|
| MRI | NIfTI | 3D MRI volume |
| Brain mask | NIfTI | Binary brain mask in MRI space |
| Histology | TIFF | Cleaned, inverted grayscale section with background intensity of zero |
| Tissue mask | TIFF | Binary mask of the histological tissue |
| RGB histology (optional) | TIFF | Colour section for registration visualisation |

### Histology preprocessing

The histological section should be cleaned to remove background and mounting artefacts. This
can be performed using [cleanslide](https://github.com/spittayapong/cleanslide) or an
alternative preprocessing method that produces the required images. Raw histology can also be
processed directly using the optional `--cleanslide` flag, which requires the optional
dependency:

```bash
pip install "histo2mri[cleanslide]"
```

### Section metadata

The following information is needed to initialise the registration:

| Parameter | Description |
|---|---|
| Pixel size | Histology pixel size in µm |
| Orientation | Axial, coronal or sagittal |
| Rotation | In-plane rotation in degrees, positive counter-clockwise |
| Flip | Horizontal (`x`) or vertical (`y`) mirroring |

Rotation is applied before flipping. Correct section orientation and mirroring are important
for successful registration.

### BIDS dataset structure

The pipeline reads one section at a time from a BIDS dataset, with the histology and the brain
mask taken from two derivative pipelines. With `<sub>` = `sub-<subject>` and `<base>` =
`<sub>_sample-<sample>_stain-<stain>`:

```
<bids_root>/
  <sub>/anat/<sub>_T1w.nii.gz                             MRI
  <sub>/micr/<base>_BF.json                               section metadata (see below)
  derivatives/brainmask/<sub>/anat/<sub>_desc-brain_mask.nii.gz
  derivatives/cleanslide/<sub>/micr/<base>_desc-clean_BF.tif    histology, greyscale
                                   <base>_desc-clean_BF.json   its pixel size
                                   <base>_desc-tissue_mask.tif tissue mask
                                   <base>_desc-cleanrgb_BF.tif optional, QC overlays only
```

The histology pixel size comes from `PixelSize` and `PixelSizeUnits` in the cleanslide sidecar,
not from the command line. The MRI and the brain mask carry their own geometry in their
headers. The histology derivative is produced by
[cleanslide](https://github.com/spittayapong/cleanslide), which removes the slide background
and the mounting artifacts, crops to the tissue and segments it.

cleanslide itself is not required: this package only reads those files and does not import it.
Histology that is already clean and has a tissue mask can be used directly, by writing the
greyscale section, its mask and a sidecar carrying `PixelSize` and `PixelSizeUnits` into the
paths above; the RGB image stays optional. `crop_origin_xy` and `source_shape_hw` under
`Measurements` in the sidecar are optional too: when they are absent the result can still be
mapped back to the TIFF given, just not to a larger slide it was cropped from.

#### Section metadata in the BIDS sidecar

Three fields in the raw `micr` sidecar place the section in the MRI frame. They cannot be
recovered from the images and must be filled in:

| field | values | meaning |
|---|---|---|
| `SectionOrientation` | `axial`, `coronal`, `sagittal` | the cutting plane |
| `SectionRotation` | degrees, positive counter-clockwise | in-plane angle between slide and MRI |
| `SectionFlip` | any of `x`, `y`, `z`, or `""` | mirror needed to match the MRI |

```json
{
  "PixelSize": [4.0, 4.0],
  "PixelSizeUnits": "um",
  "SectionOrientation": "coronal",
  "SectionRotation": 0,
  "SectionFlip": "x"
}
```

They are applied in that order — **rotate, then flip**. `SectionRotation` follows the
`cv2.getRotationMatrix2D` convention, so a positive angle turns the image counter-clockwise.
In `SectionFlip`, `x` mirrors left-to-right (`np.fliplr`) and `y` top-to-bottom (`np.flipud`);
`z` is a no-op for a single section. Note that `"xy"` is a 180° rotation and so does **not**
mirror, while `"x"` or `"y"` alone does.

Two things are worth knowing when filling these in:

- The values are measured against the MRI **as a viewer shows it**: the loader reorients the
  volume to LPS, permutes it for the cutting plane, and then turns the two in-plane axes so
  that +x is screen-right and +y is screen-down in the radiological display FSLeyes and
  MRIcron use by default. For a coronal section that is `+x` Left, `+y` Inferior; sagittal is
  `+x` Anterior, `+y` Inferior; axial is `+x` Left, `+y` Posterior. Because the volume is
  canonicalised first, the same letters mean the same mounting whatever orientation the file
  happens to be stored in — but check once that your viewer is not mirroring left and right.
- Getting the flip wrong is not self-correcting. The patch matcher is not rotation invariant,
  and the global plane fit forces its in-plane part back to a proper rotation, so a mirrored
  section cannot be recovered later: it will register plausibly onto the wrong side.

## Outputs and coordinate mapping

For each registered section, histo2mri generates a transformation file, registration
visualisations and a processing log.

For single-section registration, files are saved using the specified output prefix. For BIDS
registration, outputs are organised by subject and section under `<output_dir>/<sub>/<base>/`.

| Output suffix | Description |
|---|---|
| `_transform_grid.npz` | Transformation data for bidirectional coordinate mapping. |
| `_histo_in_mri_space.png` | Histology resampled onto the estimated surface. |
| `_histo_in_mri_space_all.png` | Registration overview and checkerboard comparison. |
| `_histo_in_mri_volume.png` | Estimated surface visualised within the 3D MRI volume. |
| `_mri_on_histo.png` | MRI resampled at the original histology pixel resolution. |
| `_mri_on_histo_all.png` | MRI-to-histology registration overview. |
| `_mri_on_histo_rgb.png` | MRI and colour histology overlay, when RGB histology is provided. |
| `_process.log` | Registration processing log. |

Additional ROI quality-control figures can be generated using `--save-roi-qc`.

### Coordinate mapping

The `_transform_grid.npz` file stores the estimated surface and the transformations required
for:

- Mapping histology pixel coordinates to MRI voxel and physical coordinates.
- Mapping MRI coordinates on the estimated surface back to histology pixel coordinates.
- Resampling MRI data onto the full-resolution histology grid.
- Resampling histology onto the estimated surface in MRI space.

Full-resolution mapping grids are reconstructed from the saved transformation data when needed.

<details>
<summary>Transformation file specification</summary>

`<base>_transform_grid.npz` (`version` 5) holds everything needed to map in both directions,
but no full-resolution rasters: those are regenerated from these fields when wanted.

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
  estimate. Strongly tilted or very large sections may require adjustment of this parameter
  (`FINE_MATCH_Z_HALF_MM` in `histo2mri/pipeline.py`).
- **Input quality:** Registration accuracy depends on histology preprocessing, tissue
  segmentation and the quality of the input MRI.

Users are encouraged to visually inspect the generated quality-control figures before using the
registration outputs for downstream analyses.

## Citation

Cite the software with the metadata in [CITATION.cff](CITATION.cff), which GitHub also
offers through its "Cite this repository" button:

> Pittayapong, S., Bachratá, B., Erber, I., Endmayr, V., Menard, C., Bogner, W.,
> Höftberger, R., Hametner, S., & Grabner, G. *Single-Section Histology-MRI Brain
> Registration: An Automated 2D-to-3D Approach Without Auxiliary Data* (version 0.1.0a1)
> [Computer software]. https://github.com/spittayapong/histo2mri

Until a stable release, the tags here are pre-releases: quote the one you used, or the
commit hash from `git rev-parse --short HEAD`, alongside the version. The paper reference
will be added here.

## License

MIT; see [LICENSE](LICENSE).
