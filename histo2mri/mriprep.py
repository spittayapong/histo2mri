"""Optional first step: prepare a raw T1w MRI (bias correction, brain mask, crop) for registering.

histo2mri registers a section to a brain-extracted T1w volume and its brain mask. This module
makes both from a raw T1w head scan, with fixed settings:

    1. N4 bias-field correction (SimpleITK: shrink 4, 4 x 50 iterations, convergence 1e-6,
       Otsu foreground mask)
    2. SynthSeg 2.0 labels of the corrected volume (histo2mri.synthseg, default mode)
    3. brain mask: every label except EXCLUDE_LABELS, taken to the T1w grid by nearest
       neighbour, then a 3D binary closing with the 6-connected structuring element
    4. masking: T1w = N4 T1w * mask (background 0)
    5. crop to the mask's bounding box plus crop_margin_mm on each side
    6. only if the voxels are anisotropic (largest / smallest spacing > ANISO_RATIO_THRESHOLD):
       resample to isotropic voxels of the smallest spacing (T1w linear, mask nearest
       neighbour); isotropic data keep their native grid

With the command-line option --preprocess-mri, or the preprocess-mri subcommand:

    preprocess_file   one raw T1w given as a file (register --preprocess-mri, preprocess-mri)
    preprocess_bids   the raw T1w of the subjects of a BIDS dataset (bids --preprocess-mri)

Both always write a QC figure (the prepared T1w in three planes with the mask outline),
because a bad mask (brain cut off, dura or eyes left in) does not fail; it only shows up
later as a bad registration. onnxruntime and nibabel are optional dependencies:
pip install "histo2mri[mri]".
"""
import json
import math
import os
import tempfile
import time

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from . import synthseg

# SynthSeg labels left out of the brain mask: background, the lateral ventricles (4, 43),
# the inferior lateral ventricles (5, 44), the third ventricle (14), CSF (24) and the
# choroid plexus (31, 63). The fourth ventricle (15) is kept.
EXCLUDE_LABELS = (0, 4, 5, 14, 24, 31, 43, 44, 63)
CROP_MARGIN_MM = 5.0
ANISO_RATIO_THRESHOLD = 1.05
N4_SHRINK = 4
N4_ITERATIONS = (50, 50, 50, 50)
N4_CONVERGENCE = 1e-6

# Names of the files preprocess_file writes, after the prefix. In a BIDS derivative the
# prefix is sub-X and the files sit in sub-X/anat/, where io.resolve_section finds them.
MRI_SUFFIXES = {
    "mri": "_T1w.nii.gz",
    "mri_mask": "_desc-brain_mask.nii.gz",
    "sidecar": "_T1w.json",
}
QC_SUFFIX = "_qc_00_mri_preproc.png"


def n4_correct(img):
    """N4 bias-field correction with an Otsu foreground mask; returns a float32 image.

    The intensities are shifted to be non-negative first if the volume has negative values.
    """
    arr = sitk.GetArrayViewFromImage(img)
    min_val = float(arr.min())
    shifted = sitk.ShiftScale(img, shift=-min_val, scale=1.0) if min_val < 0 else img
    fg_mask = sitk.OtsuThreshold(shifted, 0, 1, 200)

    img_shrunk = sitk.Shrink(shifted, [N4_SHRINK] * 3)
    mask_shrunk = sitk.Shrink(fg_mask, [N4_SHRINK] * 3)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations(list(N4_ITERATIONS))
    corrector.SetConvergenceThreshold(N4_CONVERGENCE)
    corrector.Execute(img_shrunk, mask_shrunk)

    log_bias = corrector.GetLogBiasFieldAsImage(shifted)
    return sitk.Cast(shifted / sitk.Exp(log_bias), sitk.sitkFloat32)


def brain_mask(labels_zyx):
    """Brain mask (uint8 0/1) from SynthSeg labels already on the T1w grid (numpy z, y, x)."""
    mask = ~np.isin(labels_zyx, EXCLUDE_LABELS)
    return ndimage.binary_closing(mask, structure=ndimage.generate_binary_structure(3, 1)).astype(np.uint8)


def crop_around_mask(t1_img, mask_img, margin_mm=CROP_MARGIN_MM):
    """Crop both images to the mask's bounding box plus margin_mm (rounded up to voxels).

    Returns:
        (t1_crop, mask_crop, index_xyz, size_xyz) of the region in the input grid.
    Raises:
        RuntimeError: If the mask is empty.
    """
    coords = np.nonzero(sitk.GetArrayViewFromImage(mask_img) > 0)   # (z, y, x)
    if len(coords[0]) == 0:
        raise RuntimeError("the brain mask is empty after SynthSeg and closing")
    size_xyz = mask_img.GetSize()
    spacing_xyz = mask_img.GetSpacing()
    mins = [int(coords[2].min()), int(coords[1].min()), int(coords[0].min())]
    maxs = [int(coords[2].max()), int(coords[1].max()), int(coords[0].max())]
    index, size = [], []
    for ax in range(3):
        pad = int(math.ceil(margin_mm / spacing_xyz[ax]))
        lo = max(0, mins[ax] - pad)
        hi = min(size_xyz[ax] - 1, maxs[ax] + pad)
        index.append(lo)
        size.append(hi - lo + 1)
    return (sitk.RegionOfInterest(t1_img, size=size, index=index),
            sitk.RegionOfInterest(mask_img, size=size, index=index), index, size)


def resample_isotropic(img, target_mm, interp):
    """Resample to target_mm voxels on the same origin and direction, keeping the extent."""
    new_size = [max(1, int(round(sz * sp / target_mm))) for sz, sp in zip(img.GetSize(), img.GetSpacing())]
    return sitk.Resample(img, new_size, sitk.Transform(), interp, img.GetOrigin(),
                         (target_mm,) * 3, img.GetDirection(), 0, img.GetPixelID())


def _strip_nii(name):
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def default_prefix(raw):
    """Output prefix for a raw T1w: its file name without extension and a trailing _T1w."""
    stem = _strip_nii(os.path.basename(raw))
    return stem[: -len("_T1w")] if stem.endswith("_T1w") and len(stem) > 4 else stem


def _qc_figure(t1_img, mask_img, title, out_png):
    """The prepared T1w in coronal, axial and sagittal planes with the mask outline."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # LPS arrays (z, y, x): columns run to the patient's left, i.e. the radiological display.
    t1 = sitk.DICOMOrient(t1_img, "LPS")
    m = sitk.GetArrayFromImage(sitk.DICOMOrient(mask_img, "LPS")) > 0
    a = sitk.GetArrayFromImage(t1).astype(np.float32)
    dx, dy, dz = t1.GetSpacing()
    zz, yy, xx = np.nonzero(m)
    cz, cy, cx = int(np.median(zz)), int(np.median(yy)), int(np.median(xx))
    lo, hi = np.percentile(a[m], [1, 99])
    norm = lambda s: np.clip((s - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros_like(s)

    planes = [
        ("Coronal", a[::-1, cy, :], m[::-1, cy, :], dz / dx),
        ("Axial", a[cz, :, :], m[cz, :, :], dy / dx),
        ("Sagittal", a[::-1, :, cx], m[::-1, :, cx], dz / dy),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    for ax, (name, img, msk, aspect) in zip(axes, planes):
        ax.imshow(norm(img), cmap="gray", aspect=aspect, interpolation="nearest")
        if msk.any() and not msk.all():
            ax.contour(msk.astype(np.uint8), levels=[0.5], colors=["#00d060"], linewidths=0.8)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_png


def preprocess_file(raw, out_dir, prefix=None, *, model_path=None, crop_margin_mm=CROP_MARGIN_MM,
                    threads=None, qc_dir=None, progress=None):
    """Prepare one raw T1w volume and write the files histo2mri registers to.

    Writes <out_dir>/<prefix> followed by each of MRI_SUFFIXES, and the QC figure
    <qc_dir or out_dir>/<prefix>_qc_00_mri_preproc.png. Intermediate files (the N4 volume and
    the SynthSeg labels) go to a temporary folder and are removed.

    Args:
        raw: Raw T1w volume (NIfTI).
        out_dir: Folder to write into; created if missing.
        prefix: File-name prefix; default_prefix(raw) when None.
        model_path: SynthSeg model file; see synthseg.resolve_model for the default.
        crop_margin_mm: Margin kept around the brain mask's bounding box, in mm.
        threads: ONNX Runtime threads; synthseg.default_threads() when None.
        qc_dir: Folder of the QC figure; out_dir when None.
        progress: Optional callable given one status line per step.
    Returns:
        Dict with the paths "mri", "mri_mask", "sidecar" and "qc", and "info" (the
        measurements written to the sidecar).
    Raises:
        ImportError: If onnxruntime or nibabel is missing.
        FileNotFoundError: If raw does not exist.
        RuntimeError: If the model cannot be found or the mask comes out empty.
    """
    from . import __version__
    say = progress or (lambda line: None)
    synthseg._deps()
    if not os.path.exists(raw):
        raise FileNotFoundError(f"Raw T1w not found: {raw}")
    if crop_margin_mm < 0:
        raise ValueError(f"crop margin must be >= 0 mm, got {crop_margin_mm}")
    model = synthseg.resolve_model(model_path, progress=say)
    prefix = prefix or default_prefix(raw)
    start = time.perf_counter()

    raw_img = sitk.ReadImage(raw, sitk.sitkFloat32)
    if raw_img.GetDimension() != 3:
        raise ValueError(f"expected a 3D T1w volume, got {raw_img.GetDimension()}D: {raw}")
    say(f"{prefix}: N4 bias-field correction")
    t0 = time.perf_counter()
    n4_img = n4_correct(raw_img)
    n4_sec = time.perf_counter() - t0

    with tempfile.TemporaryDirectory(prefix="histo2mri_mriprep_") as work:
        # SynthSeg reads and writes NIfTI files, as the validated pipeline did.
        n4_path = os.path.join(work, "n4_T1w.nii.gz")
        seg_path = os.path.join(work, "n4_T1w_synthseg.nii.gz")
        sitk.WriteImage(n4_img, n4_path)
        say(f"{prefix}: SynthSeg 2.0")
        ss_sec = synthseg.run_synthseg(n4_path, seg_path, model, threads=threads)
        seg_1mm = sitk.ReadImage(seg_path)

    seg_nat = sitk.Resample(seg_1mm, n4_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0,
                            seg_1mm.GetPixelID())
    mask_arr = brain_mask(sitk.GetArrayFromImage(seg_nat))
    mask_img = sitk.GetImageFromArray(mask_arr)
    mask_img.CopyInformation(n4_img)
    t1_masked = sitk.Cast(n4_img * sitk.Cast(mask_img, sitk.sitkFloat32), sitk.sitkFloat32)

    say(f"{prefix}: crop and resample")
    t1_crop, mask_crop, roi_index, roi_size = crop_around_mask(t1_masked, mask_img, crop_margin_mm)
    sp = t1_crop.GetSpacing()
    resampled = max(sp) / min(sp) > ANISO_RATIO_THRESHOLD
    if resampled:
        final_t1 = resample_isotropic(t1_crop, min(sp), sitk.sitkLinear)
        final_mask = resample_isotropic(mask_crop, min(sp), sitk.sitkNearestNeighbor)
    else:
        final_t1, final_mask = t1_crop, mask_crop

    os.makedirs(out_dir, exist_ok=True)
    paths = {key: os.path.join(out_dir, prefix + suffix) for key, suffix in MRI_SUFFIXES.items()}
    sitk.WriteImage(final_t1, paths["mri"])
    sitk.WriteImage(final_mask, paths["mri_mask"])

    native_mm3 = float(np.prod(n4_img.GetSpacing()))
    info = {
        "raw_size": list(raw_img.GetSize()),
        "raw_spacing_mm": [float(v) for v in raw_img.GetSpacing()],
        "crop_index_xyz": [int(v) for v in roi_index],
        "crop_size_xyz": [int(v) for v in roi_size],
        "resampled_isotropic": bool(resampled),
        "final_size": list(final_t1.GetSize()),
        "final_spacing_mm": [float(v) for v in final_t1.GetSpacing()],
        "brain_mask_cm3": round(int(mask_arr.sum()) * native_mm3 / 1000.0, 3),
        "n4_sec": round(n4_sec, 1),
        "synthseg_sec": round(ss_sec, 1),
        "total_sec": round(time.perf_counter() - start, 1),
    }
    with open(paths["sidecar"], "w", encoding="utf-8") as handle:
        json.dump({
            "SkullStripped": True,
            "Sources": [os.path.abspath(raw)],
            "GeneratedBy": [{"Name": "histo2mri", "Version": __version__,
                             "Description": "histo2mri preprocess-mri"}],
            "Parameters": {
                "N4": {"ShrinkFactor": N4_SHRINK, "MaximumNumberOfIterations": list(N4_ITERATIONS),
                       "ConvergenceThreshold": N4_CONVERGENCE, "Mask": "Otsu"},
                "SynthSeg": {"Model": synthseg.MODEL_FILENAME, "ModelSHA256": synthseg.MODEL_SHA256,
                             "Mode": "default (flip averaging, topology postprocessing)",
                             "Runtime": "onnxruntime CPU"},
                "ExcludedLabels": list(EXCLUDE_LABELS),
                "Closing": "3D binary closing, 6-connected structuring element",
                "CropMarginMM": float(crop_margin_mm),
                "AnisotropyRatioThreshold": ANISO_RATIO_THRESHOLD,
            },
            "Measurements": info,
        }, handle, indent=2)

    qc_dir = qc_dir or out_dir
    os.makedirs(qc_dir, exist_ok=True)
    size = "x".join(str(v) for v in final_t1.GetSize())
    spacing = "x".join(f"{v:.3g}" for v in final_t1.GetSpacing())
    title = (f"{prefix}: prepared T1w with brain mask outline | {size} voxels at {spacing} mm"
             f"{' (resampled isotropic)' if resampled else ''} | mask {info['brain_mask_cm3']:.1f} cm³")
    paths["qc"] = _qc_figure(final_t1, final_mask, title, os.path.join(qc_dir, prefix + QC_SUFFIX))
    paths["info"] = info
    return paths


def write_dataset_description(out_root, version):
    """The dataset_description.json of the prepared-MRI derivative."""
    os.makedirs(out_root, exist_ok=True)
    path = os.path.join(out_root, "dataset_description.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({
            "Name": "histo2mri: prepared T1w MRI and brain masks",
            "BIDSVersion": "1.10.0",
            "DatasetType": "derivative",
            "GeneratedBy": [{"Name": "histo2mri", "Version": version,
                             "Description": "N4, SynthSeg 2.0 brain mask, crop"}],
        }, handle, indent=2)
    return path


def _entity(label, prefix):
    text = str(label).strip()
    return text if text.startswith(prefix) else prefix + text


def preprocess_bids(bids_dir, out_root, subjects, *, model_path=None, crop_margin_mm=CROP_MARGIN_MM,
                    threads=None, progress=print):
    """Prepare the raw T1w of each subject once, into a derivative at out_root.

    Reads <bids_dir>/sub-X/anat/sub-X_T1w.nii.gz and writes
    <out_root>/sub-X/anat/sub-X_T1w.nii.gz, _desc-brain_mask.nii.gz and _T1w.json (the layout
    io.resolve_section reads with mri_root=out_root), the QC figures in <out_root>/qc/ and
    <out_root>/dataset_description.json. The input dataset is only read. A subject's earlier
    outputs are removed first, so a failure leaves nothing stale behind.

    Args:
        bids_dir: Raw BIDS dataset.
        out_root: Folder of the derivative.
        subjects: Subject labels, with or without the "sub-" prefix; each is done once.
        model_path, crop_margin_mm, threads: As in preprocess_file.
        progress: Called with one status line per subject.
    Returns:
        List of dicts with "subject" (label without prefix) and "status" ("ok" or "error"),
        plus "qc" on success and "error" on failure.
    Raises:
        ImportError: If onnxruntime or nibabel is missing.
        RuntimeError: If the SynthSeg model cannot be found or downloaded.
    """
    from . import __version__
    synthseg._deps()
    # Found (and downloaded, if need be) once, so a missing model fails the run, not each subject.
    model = synthseg.resolve_model(model_path, progress=progress)
    subs = list(dict.fromkeys(_entity(s, "sub-") for s in subjects))
    write_dataset_description(out_root, __version__)
    qc_dir = os.path.join(out_root, "qc")
    results = []
    for i, sub in enumerate(subs, start=1):
        entry = {"subject": sub[len("sub-"):]}
        anat = os.path.join(out_root, sub, "anat")
        stale = [os.path.join(anat, sub + s) for s in MRI_SUFFIXES.values()] + [
            os.path.join(qc_dir, sub + QC_SUFFIX)]
        for path in stale:
            if os.path.exists(path):
                os.remove(path)
        try:
            out = preprocess_file(os.path.join(bids_dir, sub, "anat", f"{sub}_T1w.nii.gz"), anat, sub,
                                  model_path=model, crop_margin_mm=crop_margin_mm,
                                  threads=threads, qc_dir=qc_dir)
            entry.update(status="ok", qc=out["qc"])
            info = out["info"]
            progress(f"[mri {i}/{len(subs)}] {sub} ... DONE ({'x'.join(map(str, info['final_size']))} "
                     f"at {min(info['final_spacing_mm']):.3g} mm, mask {info['brain_mask_cm3']:.1f} cm³, "
                     f"{info['total_sec']:.1f}s)")
        except Exception as e:
            for path in stale:
                if os.path.exists(path):
                    os.remove(path)
            entry.update(status="error", error=f"MRI preprocessing: {type(e).__name__}: {e}")
            progress(f"[mri {i}/{len(subs)}] {sub} ... FAILED ({type(e).__name__}: {e})")
        results.append(entry)
    return results
