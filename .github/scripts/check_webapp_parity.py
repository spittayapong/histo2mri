#!/usr/bin/env python3
"""Check that a histo2mri build still reproduces the parity fixtures the webapp is tested against.

The Neurodesk webapp ports this pipeline to the browser and is held to stage-by-stage parity
with the published histo2mri 0.2.0 container. Its reference ("the D1 fixtures") is the
container's CPU run on two public NextBrain sections, published in the example dataset on
Hugging Face at a pinned commit. This script re-runs the importable histo2mri (normally a
newer release, put first on PYTHONPATH) on the same inputs and compares the Stage 1-5
quantities against those fixtures with the gates the browser port was accepted with:

    Stage 1  preprocessing            affines, padded LR histology, MRI slab normalisation
    Stage 2  matching                 scale scores, chosen scale/patch config, z window, matches
    Stage 3  plane, canvas, TPS       ROI, canvas, G, robust TPS fits, initial sheet, fold check
    Stage 4  curved-sheet refinement  final sheet distance, valid mask, folding, MRI on the sheet
    Stage 5  export                   v5 .npz keys/dtypes/shapes, frame fields, canvas maps

If every gate passes, the new release reproduces the outputs the webapp was validated
against, and the webapp's container pin can be moved to it without new fixtures. If a gate
fails, the report names the stage, quantity, rule and measured value.

Only the standard library plus histo2mri's own dependencies (numpy, SimpleITK, torch) are
used. The pipeline is not modified: the run is the unchanged `histo2mri bids` command, with
thin wrappers around a few pipeline functions that copy their return values.

Subcommands
    fetch    download the pinned fixtures and inputs and verify every SHA-256
    run      run one section with the stage recorders (normally called by `check`)
    compare  compare recorded outputs with the fixtures and write the reports
    check    fetch + run every section in its own process + compare (what CI runs)

Exit status: 0 all gates pass; 1 at least one gate failed (drift); 2 the check could not be
carried out (download, verification or run failure).

Example (offline, fixtures already in ./parity-data):
    python check_webapp_parity.py check --data-dir parity-data --work-dir parity-work \\
        --offline --sections NBEX919_P2306 --report-json report.json --report-md report.md
"""
import argparse
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

# ------------------------------------------------------------------------------- pinned inputs
DATASET_REPO = "spittayapong/histo2mri-example-data"
DATASET_REVISION = "1cb757f3450b0f67667dee192b151d499611c78a"
FIXTURE_ROOT = "parity/v0.2.0"
MANIFEST_PATH = f"{FIXTURE_ROOT}/manifest.json"
MANIFEST_SHA256 = "b7d218eb490d655193fdffd40014d812bd4b78dcdd5cf45bbb92bc7f55499687"
BASELINE_VERSION = "0.2.0"
BASELINE_CONTAINER = ("vnmd/histo2mri_0.2.0@sha256:"
                      "fd1e60506ad8beae62be58f5087a6c2419b9a1d952b18280769be4f3db8e7d6a")
BASE_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/{DATASET_REVISION}"

# Raw NextBrain inputs read by `histo2mri bids` next to the cleaned histology (which is part
# of the fixture manifest): the T1w, its brain mask and the section sidecar (orientation,
# rotation, flip). Same dataset, same commit. path: (bytes, sha256)
RAW_FILES = {
    "sub-NBEX919/anat/sub-NBEX919_T1w.nii.gz":
        (33328766, "0c817f0d6341f7941799757b08789964ae626fcd898aedfdd500244571207393"),
    "derivatives/brainmask/sub-NBEX919/anat/sub-NBEX919_desc-brain_mask.nii.gz":
        (456473, "4fc940743e687f3f0fbb54347c7abf2ab3a989c5f7ffe63e6f13dde27064f00f"),
    "sub-NBEX919/micr/sub-NBEX919_sample-P2306_stain-HE_BF.json":
        (262, "23891165fb6a792339847ad4705d11816fffba6829a5f3280dbc31bdccd709f8"),
    "sub-NBP5716/anat/sub-NBP5716_T1w.nii.gz":
        (29180867, "f118b62166dda50adb094b7c37808116c54f4d535348318d76ff014052c706a6"),
    "derivatives/brainmask/sub-NBP5716/anat/sub-NBP5716_desc-brain_mask.nii.gz":
        (471358, "05253e1e56228210279a3a1e7b293796e4d0695fd1f5e248fc1d72bbbba72a32"),
    "sub-NBP5716/micr/sub-NBP5716_sample-P3109_stain-LFB_BF.json":
        (263, "3cb6c2df5d8aa9c0251f02204c00d3713e943a9d0d17d804f08824f7b04f46ba"),
}

SECTIONS = {
    "NBEX919_P2306": {"sub": "NBEX919", "sample": "P2306", "stain": "HE"},
    "NBP5716_P3109": {"sub": "NBP5716", "sample": "P3109", "stain": "LFB"},
}

# Settings the fixtures were made with (the rest are histo2mri defaults).
RUN_OPTIONS = ["--device", "cpu", "--ransac-sample-size", "3", "--mri-on-histo-tile-size", "2048"]

# Gates (tolerances of the accepted browser-parity port; see the module docstring).
TOL = {
    "affine_abs": 1e-9,
    "proc_Ih_max": 0.05, "proc_Ih_mean": 0.005,
    "norm_rel": 1e-6, "slab_abs": 1e-6,
    "hog_equal_frac": 0.999, "hog_ulp": 1,
    "score_abs": 5e-5,
    "float64_rel": 1e-9,
    "xyz_init_abs": 1e-5, "histo_init_abs": 0.01,
    "sheet_median": 1.6, "sheet_p95": 7.4, "sheet_p99": 10.2, "sheet_max": 13.5,
    "valid_xor_frac": 0.005, "fold_pp": 0.05,
    "mri_median": 0.015, "mri_p95": 0.14,
    "xy_map_abs": 1e-3, "histo_surface_abs": 0.01,
}
STAGE_NAMES = {1: "Preprocessing", 2: "Matching", 3: "Plane, canvas, TPS",
               4: "Curved-sheet refinement", 5: "Export (.npz v5)"}
GRID_FRAME_FIELDS = ("A_common_to_hr", "A_hr_to_tif", "crop_origin_xy", "source_shape_hw", "ox_h", "oy_h",
                     "G_e1", "G_e2", "mri_spacing", "mri_size", "mri_origin", "mri_direction",
                     "mri_permute", "mri_view_flip", "mri_orientation", "mri_canonical")
GRID_LABEL_FIELDS = ("subject_id", "sample", "stain", "section_id", "profile")
GRID_PATH_FIELDS = ("mri_source", "histo_source")   # machine paths: not compared


# ------------------------------------------------------------------------------------- helpers
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def die(msg):
    """Stop with exit status 2: the check could not be carried out (not a drift)."""
    log(msg)
    raise SystemExit(2)


def ref_dir(data_dir, section):
    return os.path.join(data_dir, FIXTURE_ROOT, "fixtures", section, "cpu12")


def required_files(manifest, sections):
    """{relative path in the dataset: (bytes, sha256)} needed to check `sections`."""
    need = {}
    for s in sections:
        sub = SECTIONS[s]["sub"]
        for rel, rec in manifest["files"].items():
            if rel.startswith(f"fixtures/{s}/") or rel.startswith(f"cleanslide/sub-{sub}/"):
                need[f"{FIXTURE_ROOT}/{rel}"] = (rec["bytes"], rec["sha256"])
        for rel, rec in RAW_FILES.items():
            if f"sub-{sub}/" in rel:
                need[rel] = rec
    return need


def download(rel, dest, size, sha, retries=4):
    url = f"{BASE_URL}/{rel}"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url)
            h = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
                for block in iter(lambda: r.read(1 << 20), b""):
                    h.update(block)
                    fh.write(block)
            got = os.path.getsize(tmp)
            if got != size or h.hexdigest() != sha:
                raise IOError(f"{rel}: got {got} bytes sha256 {h.hexdigest()}, expected {size} / {sha}")
            os.replace(tmp, dest)
            return
        except (urllib.error.URLError, IOError, TimeoutError) as e:
            log(f"  download attempt {attempt}/{retries} failed for {rel}: {e}")
            if attempt == retries:
                raise
            time.sleep(5 * attempt)


def verify_or_fetch(data_dir, sections, offline):
    """Make sure the manifest and every needed file are present with the pinned SHA-256."""
    mpath = os.path.join(data_dir, MANIFEST_PATH)
    if not (os.path.exists(mpath) and sha256_file(mpath) == MANIFEST_SHA256):
        if offline:
            die(f"error: {MANIFEST_PATH} missing or not the pinned manifest (offline)")
        log(f"fetch {MANIFEST_PATH}")
        _download_unsized(MANIFEST_PATH, mpath, MANIFEST_SHA256)
    with open(mpath) as fh:
        manifest = json.load(fh)
    if manifest.get("histo2mriVersion") != BASELINE_VERSION:
        die(f"error: manifest is for histo2mri {manifest.get('histo2mriVersion')}")
    for s in sections:
        if s not in manifest.get("sections", []):
            die(f"error: section {s} is not in the fixture manifest")
    need = required_files(manifest, sections)
    for rel, (size, sha) in sorted(need.items()):
        dest = os.path.join(data_dir, rel)
        if os.path.exists(dest) and os.path.getsize(dest) == size and sha256_file(dest) == sha:
            continue
        if offline:
            die(f"error: {rel} missing or SHA-256 mismatch (offline)")
        log(f"fetch {rel} ({size / 1e6:.1f} MB)")
        download(rel, dest, size, sha)
    log(f"verified {len(need) + 1} files against the pinned SHA-256 (dataset commit {DATASET_REVISION[:12]})")
    return manifest


def _download_unsized(rel, dest, sha):
    url = f"{BASE_URL}/{rel}"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha:
        die(f"error: {rel} does not match the pinned SHA-256")
    with open(dest, "wb") as fh:
        fh.write(data)


def build_bids_view(data_dir, section, view):
    """A minimal BIDS dataset of symlinks: raw sidecar/T1w/mask plus the cleaned histology."""
    sub = f"sub-{SECTIONS[section]['sub']}"
    data_dir = os.path.abspath(data_dir)
    if os.path.isdir(view):
        shutil.rmtree(view)
    links = {
        f"{sub}/anat": os.path.join(data_dir, sub, "anat"),
        f"{sub}/micr": os.path.join(data_dir, sub, "micr"),
        f"derivatives/brainmask/{sub}": os.path.join(data_dir, "derivatives", "brainmask", sub),
        f"derivatives/cleanslide/{sub}": os.path.join(data_dir, FIXTURE_ROOT, "cleanslide", sub),
    }
    for name, target in links.items():
        dst = os.path.join(view, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(target, dst)
    with open(os.path.join(view, "dataset_description.json"), "w") as fh:
        json.dump({"Name": "histo2mri parity inputs", "BIDSVersion": "1.10.0"}, fh)


# ------------------------------------------------------------------------- run with recorders
LOG_PATTERNS = {
    "adaptive_inlier_thresh": r"adaptive inlier_thresh=([\d.]+)",
    "clamp_vox": r"clamp_vox=([\d.]+)",
    "inplane_kept": r"in-plane filter: kept (\d+)/(\d+)",
    "fold_fix_initial": r"Fold fix - initial sheet folds on ([\d.]+)%.*?x([\d.]+): ([\d.]+)%",
}


def parse_log(path):
    text = open(path).read()
    out = {}
    for k, p in LOG_PATTERNS.items():
        m = re.search(p, text)
        out[k] = list(m.groups()) if m else None
    return out


def imported_from(module_file):
    """"PYTHONPATH" if the module was imported from a PYTHONPATH entry (the tested checkout)."""
    path = os.path.realpath(module_file)
    for entry in filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep)):
        if path.startswith(os.path.realpath(entry) + os.sep):
            return "PYTHONPATH"
    return "installed package"


def vm_hwm_gib():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1048576
    except OSError:
        pass
    return None


def cmd_run(a):
    """Run one section with the recorders installed; write candidate.npz/.json in the work dir."""
    import numpy as np
    import SimpleITK as sitk
    import torch

    torch.set_num_threads(a.threads)
    import histo2mri
    import histo2mri.cli as cli
    import histo2mri.matching as mt
    import histo2mri.pipeline as pl

    sec = SECTIONS[a.section]
    work = os.path.join(a.work_dir, a.section)
    view, out = os.path.join(work, "bids"), os.path.join(work, "run")
    if os.path.isdir(out):
        shutil.rmtree(out)
    build_bids_view(a.data_dir, a.section, view)
    with open(os.path.join(ref_dir(a.data_dir, a.section), "stage2_matching.json")) as fh:
        ref2 = json.load(fh)
    hog_z = list((ref2.get("hog_spot") or {}).get("z") or [])

    A, J = {}, {"rss_gib_after": {}}   # arrays -> candidate.npz, scalars -> candidate.json

    def to_np(x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        if isinstance(x, sitk.Image):
            return sitk.GetArrayFromImage(x)
        return np.asarray(x)

    def matches(prefix, ms):
        n = len(ms)
        A[f"{prefix}.hist_index"] = np.array([m["hist_index"] for m in ms], np.int64).reshape(n)
        A[f"{prefix}.hist_center_yx"] = np.array([m["hist_center_yx"] for m in ms], np.int64).reshape(n, 2)
        A[f"{prefix}.mri_center_zyx"] = np.array([m["mri_center_zyx"] for m in ms], np.int64).reshape(n, 3)
        A[f"{prefix}.score"] = np.array([m["score"] for m in ms], np.float64).reshape(n)

    def module_state(m):
        st = {}
        for k, v in vars(m).items():
            if not k.startswith("_") and torch.is_tensor(v):
                st[k] = to_np(v)
        for k, v in getattr(m, "_buffers", {}).items():
            if v is not None:
                st[k] = to_np(v)
        for k, v in m.named_parameters(recurse=False):
            st[k] = to_np(v)
        for name, child in m.named_children():
            for k, v in module_state(child).items():
                st[f"{name}.{k}"] = v
        return st

    def wrap(module, name, after):
        orig = getattr(module, name)
        sig = inspect.signature(orig)

        def w(*args, **kwargs):
            res = orig(*args, **kwargs)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            after(bound.arguments, res)
            J["rss_gib_after"][name] = vm_hwm_gib()
            return res
        setattr(module, name, w)

    # Stage 1
    def r_resample(kw, res):
        A["A_hr_to_lr"] = np.asarray(res[2], np.float64)

    def r_prepare_hist(kw, res):
        A["proc_Ih"], A["proc_Mh"] = to_np(res[0]).astype(np.float32), to_np(res[1])
        A["A_lr_to_proc"] = np.asarray(res[2], np.float64)
        J["proc_meta"] = {"size_xyz": list(res[0].GetSize()), "origin": list(res[0].GetOrigin()),
                          "spacing_xyz": list(res[0].GetSpacing())}
        J["pad_multiple"] = kw["pad_multiple"]

    def r_slab(kw, res):
        im = sitk.GetArrayFromImage(kw["Im"]).astype(np.float32)
        mm = sitk.GetArrayFromImage(res[2]).astype(bool)
        vals = im[mm]
        lo, hi = np.percentile(vals[np.isfinite(vals)], kw["pclip"])
        s_im, s_mm = sitk.GetArrayFromImage(res[1]), sitk.GetArrayFromImage(res[2])
        J["slab"] = {"norm_lo": float(lo), "norm_hi": float(hi),
                     "slab_Im_sha256": hashlib.sha256(np.ascontiguousarray(s_im).tobytes()).hexdigest(),
                     "slab_Mm_sha256": hashlib.sha256(np.ascontiguousarray(s_mm).tobytes()).hexdigest(),
                     "slab_Im_sum_f64": float(s_im.astype(np.float64).sum()),
                     "slab_Im_nonzero": int((s_im != 0).sum()), "slab_Im_shape_zyx": list(s_im.shape)}

    # Stage 2
    orig_bank = mt.build_mri_bank_hog_mind

    def rec_bank(*args, **kwargs):
        bank = orig_bank(*args, **kwargs)
        if "hog_cfg" not in J:   # first bank = the scale-search bank; keep only the spot slices
            J["hog_cfg"] = {"patch": bank["patch"], "stride": bank["mri_stride"], "Nm": bank["Nm"]}
            centers = np.asarray(bank["m_center"])
            for z in hog_z:
                sel = np.nonzero(centers[:, 0] == z)[0]
                A[f"hog_z{z}.bank_rows"] = sel.astype(np.int64)
                A[f"hog_z{z}.center_zyx"] = centers[sel]
                A[f"hog_z{z}.hog_f16"] = bank["m_hog_cpu"][torch.from_numpy(sel)].numpy().copy()
        return bank
    mt.build_mri_bank_hog_mind = rec_bank

    def r_scale(kw, res):
        best, records = res
        recs = sorted(records, key=lambda r: r["scale"])
        A["scale_grid"] = np.array([r["scale"] for r in recs], np.float64)
        A["scale_score"] = np.array([r["score"] for r in recs], np.float64)
        A["scale_n_matches"] = np.array([r["n_matches"] for r in recs], np.int64)
        A["scale_z_center"] = np.array([-1 if r["z_center"] is None else r["z_center"] for r in recs], np.int64)
        J["best_scale"] = float(best["scale"])
        J["scale_search_z_band"] = {k: best[k] for k in ("z_center", "z_min", "z_max")}

    orig_compare = mt.compare_patch_results_ransac

    def rec_compare(res_list, **kw):
        rows = orig_compare(res_list, **kw)
        J["patch_ranking"] = []
        for i, r in enumerate(rows):
            J["patch_ranking"].append({k: r[k] for k in ("patch", "hist_stride", "mri_stride")}
                                      | {"robust_score": float(r["robust_score"])})
            idx = r["_ransac"].get("inlier_idx")
            if idx is not None:
                A[f"patchcfg_rank{i}_ransac_inlier_idx"] = np.asarray(idx, np.int64)
            matches(f"patchcfg_rank{i}_matches", r["_matches"])
        return rows
    mt.compare_patch_results_ransac = rec_compare

    def r_patch(kw, res):
        J["chosen"] = {"patch": res[0], "hist_stride": res[1], "mri_stride": res[2]}
        J["z_center"], J["z_band_from_inliers"] = res[3], [res[4], res[5]]

    def r_match(kw, res):
        J["fine_z_window"] = {"z_min": kw["z_min"], "z_max": kw["z_max"]}
        matches("fine_all", res["matches"])

    def r_filter(kw, res):
        matches("fine_clean", res[0])
        A["coarse_hist_index"] = np.array([m["hist_index"] for m in res[1]], np.int64)

    # Stage 3
    def r_roi(kw, res):
        J["roi"] = dict(zip(("x0", "x1", "y0", "y1"), [int(v) for v in res[1:5]]))

    def r_canvas(kw, res):
        J["canvas"] = dict(zip(("Hc", "Wc", "oy_h", "ox_h", "oy_m", "ox_m"), [int(v) for v in res[:6]]))

    def r_G(kw, res):
        for k, v in res.items():
            if not isinstance(v, dict):
                try:
                    A[f"G.{k}"] = np.asarray(v, np.float64)
                except (TypeError, ValueError):
                    pass
        J["tilt_deg"] = float(pl.plane_tilt_deg(res))

    tps_names = ["tps_mad_diag", "tps_ransac", "tps_mad_refit"]
    J["tps"] = []

    def r_tps(kw, res):
        i = len(J["tps"])
        name = tps_names[i] if i < len(tps_names) else f"tps_call{i}"
        tps, uv_in, xyz_in, mask, resid, score = res
        J["tps"].append({"name": name, "score": None if score is None else float(score)})
        A[f"{name}.inlier_mask"] = to_np(mask).astype(bool)
        A[f"{name}.uv_in"], A[f"{name}.xyz_in"] = to_np(uv_in), to_np(xyz_in)
        A[f"{name}.residuals"] = to_np(resid)
        for k, v in module_state(tps).items():
            A[f"{name}.state.{k}"] = v

    def r_surface(kw, res):
        if kw.get("return_extra"):
            A["hist_surface.hist_on_init_tps"] = to_np(res[0]).astype(np.float32)
            A["hist_surface.valid_hist"] = to_np(res[1])

    J["n_init_sheets"] = 0

    def r_sheet(kw, res):
        A["xyz_norm_init" if J["n_init_sheets"] == 0 else f"xyz_norm_init_foldfix{J['n_init_sheets']}"] = \
            to_np(res).astype(np.float32)
        J["n_init_sheets"] += 1

    J["fold_values_in_call_order"] = []

    def r_fold(kw, res):
        J["fold_values_in_call_order"].append(float(res))

    for mod, name, fn in [(pl, "resample_histo_to_mri", r_resample), (pl, "prepare_histology", r_prepare_hist),
                          (pl, "prepare_mri_slab", r_slab), (pl, "search_scale", r_scale),
                          (pl, "search_patch_config", r_patch), (pl, "match_patches", r_match),
                          (pl, "filter_outliers", r_filter), (pl, "extract_roi_plane", r_roi),
                          (pl, "create_common_canvas", r_canvas), (pl, "fit_global_plane", r_G),
                          (pl, "fit_tps_robust", r_tps), (pl, "resample_histology_on_surface", r_surface),
                          (pl, "tps_sheet_xyz_norm", r_sheet), (pl, "sheet_folding_pct", r_fold)]:
        wrap(mod, name, fn)
    if a.skip_dense_qc:
        # Full-resolution MRI-on-histology QC figure: drawn after refinement, not part of the
        # transform; skipping it changes no gated output (see the workflow notes).
        pl._save_mri_on_histo_space = lambda *args, **kwargs: None

    argv = ["bids", view, out, "participant", "--participant-label", sec["sub"],
            "--sample-label", sec["sample"], "--stain-label", sec["stain"]] + RUN_OPTIONS
    t0 = time.perf_counter()
    status = 0
    try:
        cli.main(argv)
    except SystemExit as e:
        status = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    wall = time.perf_counter() - t0
    grids = [os.path.join(dp, f) for dp, _, fs in os.walk(out) for f in fs if f.endswith("_transform_grid.npz")]
    logs = [os.path.join(dp, f) for dp, _, fs in os.walk(out) for f in fs if f.endswith("_process.log")]
    if status != 0 or len(grids) != 1:
        log(f"error: histo2mri exited with {status} and wrote {len(grids)} transform grid(s)")
        return 2
    A["A_hr_to_proc"] = A["A_lr_to_proc"] @ A["A_hr_to_lr"]
    J.update(histo2mri_version=histo2mri.__version__, torch=torch.__version__, numpy=np.__version__,
             simpleitk=sitk.Version_VersionString(), threads=torch.get_num_threads(), wall_s=wall,
             peak_rss_gib=vm_hwm_gib(), log_values=parse_log(logs[0]) if logs else None,
             skip_dense_qc=bool(a.skip_dense_qc), histo2mri_source=imported_from(histo2mri.__file__))
    shutil.copy2(grids[0], os.path.join(work, "candidate_transform_grid.npz"))
    np.savez_compressed(os.path.join(work, "candidate.npz"), **A)
    with open(os.path.join(work, "candidate.json"), "w") as fh:
        json.dump(J, fh, indent=1, default=str)
    log(f"{a.section}: histo2mri {histo2mri.__version__} done in {wall:.0f} s, peak RSS {J['peak_rss_gib']:.1f} GiB")
    return 0


# ----------------------------------------------------------------------------------- compare
class Gates:
    def __init__(self, section):
        self.section, self.rows = section, []

    def add(self, stage, quantity, rule, ok, value):
        self.rows.append({"section": self.section, "stage": stage, "quantity": quantity, "rule": rule,
                          "pass": bool(ok), "value": value})


def _f(x, digits=3):
    return f"{x:.{digits}g}" if isinstance(x, float) else str(x)


def compare_section(section, rdir, work, np):
    g = Gates(section)
    cj_path, ca_path = os.path.join(work, "candidate.json"), os.path.join(work, "candidate.npz")
    if not (os.path.exists(cj_path) and os.path.exists(ca_path)):
        g.add(0, "run", "recorded outputs present", False, "missing (run failed)")
        return g
    with open(cj_path) as fh:
        cj = json.load(fh)
    ca = dict(np.load(ca_path))
    refj = {}
    for st in ("stage1_preprocess", "stage2_matching", "stage3_geometry", "stage4_refine"):
        with open(os.path.join(rdir, f"{st}.json")) as fh:
            refj[st] = json.load(fh)
    ra = {}
    for st in ("stage1_preprocess", "stage2_matching", "stage3_geometry"):
        ra.update(dict(np.load(os.path.join(rdir, f"{st}.npz"))))
    rgrid_p = [os.path.join(rdir, "stage5_export", f) for f in os.listdir(os.path.join(rdir, "stage5_export"))
               if f.endswith(".npz")]
    rgrid = dict(np.load(rgrid_p[0]))
    cgrid = dict(np.load(os.path.join(work, "candidate_transform_grid.npz")))

    def arr_pair(key):
        if key not in ra or key not in ca:
            return None, f"missing in {'fixture' if key not in ra else 'candidate'}"
        x, y = np.asarray(ca[key]), np.asarray(ra[key])
        if x.shape != y.shape:
            return None, f"shape {x.shape} vs {y.shape}"
        return (x, y), None

    def exact(stage, key, x=None, y=None, label=None):
        if x is None:
            pair, err = arr_pair(key)
            if err:
                return g.add(stage, label or key, "exact", False, err)
            x, y = pair
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape:
            return g.add(stage, label or key, "exact", False, f"shape {x.shape} vs {y.shape}")
        ok = np.array_equal(x, y) if x.dtype.kind not in "f" else np.array_equal(x, y, equal_nan=True)
        g.add(stage, label or key, "exact", ok, "identical" if ok else f"{int((x != y).sum())}/{x.size} differ")

    def diff(x, y):
        x = np.atleast_1d(np.asarray(x, np.float64))
        y = np.atleast_1d(np.asarray(y, np.float64))
        with np.errstate(invalid="ignore"):
            d = np.abs(x - y)
        d[(x == y) | (np.isnan(x) & np.isnan(y))] = 0.0   # equal infinities and NaN pairs
        return d

    def max_abs(stage, key, tol, x=None, y=None, label=None):
        if x is None:
            pair, err = arr_pair(key)
            if err:
                return g.add(stage, label or key, f"max abs <= {tol:g}", False, err)
            x, y = pair
        d = diff(x, y)
        v = float(np.nanmax(d)) if d.size else 0.0
        g.add(stage, label or key, f"max abs <= {tol:g}", v <= tol, v)

    def rel(stage, key, tol, x=None, y=None, label=None):
        if x is None:
            pair, err = arr_pair(key)
            if err:
                return g.add(stage, label or key, f"rel <= {tol:g}", False, err)
            x, y = pair
        d = diff(x, y)
        scale = float(np.nanmax(np.abs(np.asarray(y, np.float64)))) if np.asarray(y).size else 0.0
        v = (float(np.nanmax(d)) / scale if scale > 0 else float(np.nanmax(d))) if d.size else 0.0
        g.add(stage, label or key, f"rel <= {tol:g}", v <= tol, v)

    def same(stage, label, cand, ref):
        ok = cand == ref
        g.add(stage, label, "exact", ok, "identical" if ok else f"{cand} vs {ref}")

    # ---------------- Stage 1
    for k in ("A_hr_to_lr", "A_lr_to_proc", "A_hr_to_proc"):
        max_abs(1, k, TOL["affine_abs"])
    s1 = refj["stage1_preprocess"]
    same(1, "proc shape / origin", [cj["proc_meta"]["size_xyz"], cj["proc_meta"]["origin"]],
         [s1["proc_meta"]["size_xyz"], s1["proc_meta"]["origin"]])
    same(1, "pad_multiple", cj["pad_multiple"], s1["pad_multiple"])
    exact(1, "proc_Mh")
    pair, err = arr_pair("proc_Ih")
    if err:
        g.add(1, "proc_Ih", "max abs <= 0.05, mean abs <= 0.005", False, err)
    else:
        d = diff(*pair)
        g.add(1, "proc_Ih", f"max abs <= {TOL['proc_Ih_max']:g}, mean abs <= {TOL['proc_Ih_mean']:g}",
              d.max() <= TOL["proc_Ih_max"] and d.mean() <= TOL["proc_Ih_mean"],
              f"max {d.max():.3g}, mean {d.mean():.3g}")
    rs, cs = s1["slab"], cj["slab"]
    for k in ("norm_lo", "norm_hi"):
        v = abs(cs[k] - rs[k]) / max(abs(rs[k]), 1e-30)
        g.add(1, f"slab {k}", f"rel <= {TOL['norm_rel']:g}", v <= TOL["norm_rel"], v)
    same(1, "slab dilated mask (SHA-256)", cs["slab_Mm_sha256"], rs["slab_Mm_sha256"])
    if cs["slab_Im_sha256"] == rs["slab_Im_sha256"]:
        g.add(1, "normalised slab", f"max abs <= {TOL['slab_abs']:g}", True, "bitwise identical (SHA-256)")
    else:
        # Only SHA-256, sum and non-zero count are stored; a sum difference above n * 1e-6
        # proves a voxel moved by more than the gate.
        dsum = abs(cs["slab_Im_sum_f64"] - rs["slab_Im_sum_f64"])
        ok = cs["slab_Im_nonzero"] == rs["slab_Im_nonzero"] and dsum <= TOL["slab_abs"] * rs["slab_Im_nonzero"]
        g.add(1, "normalised slab", f"max abs <= {TOL['slab_abs']:g} (SHA differs: sum/count bound)", ok,
              f"sum diff {dsum:.3g}, nonzero {cs['slab_Im_nonzero']} vs {rs['slab_Im_nonzero']}")

    # ---------------- Stage 2
    s2 = refj["stage2_matching"]
    tol = TOL["score_abs"]
    exact(2, "scale_grid")
    max_abs(2, "scale_score", tol, label="per-scale score vector")
    exact(2, "scale_n_matches")
    exact(2, "scale_z_center")
    same(2, "chosen scale", cj["best_scale"], s2["best_scale"])
    same(2, "scale-search z band", cj["scale_search_z_band"], s2["scale_search_z_band"])
    same(2, "patch-config ranking",
         [(r["patch"], r["hist_stride"], r["mri_stride"]) for r in cj["patch_ranking"]],
         [(r["patch"], r["hist_stride"], r["mri_stride"]) for r in s2["patch_config_ranking"]])
    same(2, "chosen patch config", cj["chosen"], s2["chosen"])
    for i, r in enumerate(s2["patch_config_ranking"]):
        if i < len(cj["patch_ranking"]):
            v = abs(cj["patch_ranking"][i]["robust_score"] - r["robust_score"])
            g.add(2, f"patch config rank {i} robust score", f"max abs <= {tol:g}", v <= tol, v)
        if f"patchcfg_rank{i}_ransac_inlier_idx" in ra:
            exact(2, f"patchcfg_rank{i}_ransac_inlier_idx", label=f"patch config rank {i} RANSAC inliers")
        for k in ("hist_index", "hist_center_yx", "mri_center_zyx"):
            exact(2, f"patchcfg_rank{i}_matches.{k}")
        max_abs(2, f"patchcfg_rank{i}_matches.score", tol)
    same(2, "z_center", cj["z_center"], s2["z_center"])
    same(2, "z band from inliers", cj["z_band_from_inliers"], s2["z_band_from_inliers"])
    same(2, "fine z window", cj["fine_z_window"],
         {"z_min": s2["fine_z_window"]["z_min"], "z_max": s2["fine_z_window"]["z_max"]})
    for grp in ("fine_all", "fine_clean"):
        for k in ("hist_index", "hist_center_yx", "mri_center_zyx"):
            exact(2, f"{grp}.{k}")
        max_abs(2, f"{grp}.score", tol)
    exact(2, "coarse_hist_index")
    hs = s2.get("hog_spot")
    if hs:
        same(2, "HOG bank config (patch, stride, Nm)", [cj["hog_cfg"][k] for k in ("patch", "stride", "Nm")],
             [hs["cfg"][k] for k in ("patch", "stride", "Nm")])
        for z, tag in zip(hs["z"], ("hog_zm10", "hog_zp0", "hog_zp10")):
            ck, rk = f"hog_z{z}", tag
            if f"{ck}.hog_f16" not in ca or f"{rk}.hog_f16" not in ra:
                g.add(2, f"MRI HOG descriptors z={z}", "present", False, "missing")
                continue
            exact(2, None, ca[f"{ck}.center_zyx"], ra[f"{rk}.center_zyx"], label=f"MRI HOG rows z={z}")
            x, y = ca[f"{ck}.hog_f16"], ra[f"{rk}.hog_f16"]
            if x.shape != y.shape:
                g.add(2, f"MRI HOG descriptors z={z}", "shape", False, f"{x.shape} vs {y.shape}")
                continue
            xi, yi = x.view(np.int16).astype(np.int32), y.view(np.int16).astype(np.int32)
            xi = np.where(xi < 0, -32768 - xi, xi)   # f16 bit patterns -> ordered integers
            yi = np.where(yi < 0, -32768 - yi, yi)
            ulp = np.abs(xi - yi)
            eq = float((ulp == 0).mean()) if ulp.size else 1.0
            g.add(2, f"MRI HOG descriptors z={z}", f">= {TOL['hog_equal_frac'] * 100:g}% bitwise, all <= 1 ulp",
                  eq >= TOL["hog_equal_frac"] and int(ulp.max(initial=0)) <= TOL["hog_ulp"],
                  f"{eq * 100:.3f}% equal, max {int(ulp.max(initial=0))} ulp")

    # ---------------- Stage 3
    s3 = refj["stage3_geometry"]
    same(3, "ROI plane bounds", cj["roi"], s3["roi"])
    same(3, "canvas Hc/Wc/offsets", cj["canvas"], s3["canvas"])
    for k in sorted(x for x in ra if x.startswith("G.")):
        rel(3, k, TOL["float64_rel"])
    v = abs(cj["tilt_deg"] - s3["tilt_deg"]) / max(abs(s3["tilt_deg"]), 1e-30)
    g.add(3, "G tilt", f"rel <= {TOL['float64_rel']:g}", v <= TOL["float64_rel"], v)
    rtps = {t["name"]: t for t in s3["tps_robust"]}
    same(3, "robust TPS calls", [t["name"] for t in cj["tps"]], [t["name"] for t in s3["tps_robust"]])
    for t in cj["tps"]:
        n = t["name"]
        if n not in rtps:
            continue
        rs_, cs_ = rtps[n]["score"], t["score"]
        if rs_ is None or cs_ is None:
            same(3, f"{n} score", cs_, rs_)
        else:
            v = abs(cs_ - rs_) / max(abs(rs_), 1e-30)
            g.add(3, f"{n} score", f"rel <= {TOL['float64_rel']:g}", v <= TOL["float64_rel"], v)
        exact(3, f"{n}.inlier_mask")
        for k in sorted(x for x in ra if x.startswith(f"{n}.state.") or x in (f"{n}.residuals",)):
            rel(3, k, TOL["float64_rel"])
    lv_c, lv_r = cj.get("log_values") or {}, s3.get("log_values") or {}
    for k in ("adaptive_inlier_thresh", "clamp_vox", "inplane_kept", "fold_fix_initial"):
        same(3, f"log: {k}", lv_c.get(k), lv_r.get(k))
    max_abs(3, "xyz_norm_init", TOL["xyz_init_abs"])
    for k in sorted(x for x in ra if x.startswith("xyz_norm_init_foldfix")):
        max_abs(3, k, TOL["xyz_init_abs"])
    max_abs(3, "hist_surface.hist_on_init_tps", TOL["histo_init_abs"], label="histology on initial surface")
    exact(3, "hist_surface.valid_hist", label="valid_hist")
    n_init = cj["n_init_sheets"]
    folds_c, folds_r = cj["fold_values_in_call_order"], s3["fold_values_in_call_order"]
    same(3, "initial fold %", folds_c[:n_init], folds_r[:n_init])
    same(3, "fold fix triggered", bool(folds_c and folds_c[0] > 0.0), bool(s3["fold_fix_triggered"]))

    # ---------------- Stage 4 (final sheet; same canvas required)
    shape_ok = all(k in cgrid and k in rgrid and cgrid[k].shape == rgrid[k].shape
                   for k in ("xyz_norm_final", "valid_surf", "mri_on_surface"))
    if not shape_ok:
        g.add(4, "canvas", "same shape", False, "canvas shape differs; Stage 4 not comparable")
    else:
        dims = rgrid["mri_size"].astype(np.float64) - 1.0
        vc, vr = cgrid["valid_surf"].astype(bool), rgrid["valid_surf"].astype(bool)
        both = vc & vr
        dist = np.linalg.norm((cgrid["xyz_norm_final"].astype(np.float64)
                               - rgrid["xyz_norm_final"].astype(np.float64)) * dims, axis=-1)[both]
        if dist.size:
            stats = {"median": float(np.median(dist)), "p95": float(np.percentile(dist, 95)),
                     "p99": float(np.percentile(dist, 99)), "max": float(dist.max())}
        else:
            stats = {"median": np.inf, "p95": np.inf, "p99": np.inf, "max": np.inf}
        for k in ("median", "p95", "p99", "max"):
            lim = TOL[f"sheet_{k}"]
            g.add(4, f"final sheet 3D distance {k} (vox)", f"<= {lim:g}", stats[k] <= lim, stats[k])
        xor = float((vc ^ vr).sum() / max(1, (vc | vr).sum()))
        g.add(4, "valid_surf XOR / union", f"<= {TOL['valid_xor_frac'] * 100:g}%", xor <= TOL["valid_xor_frac"],
              f"{xor * 100:.3f}% ({int((vc ^ vr).sum())} px)")
        fc = folding_pct(np, cgrid["xyz_norm_final"], vc, cgrid["mri_size"], cgrid["G_e1"], cgrid["G_e2"])
        fr = folding_pct(np, rgrid["xyz_norm_final"], vr, rgrid["mri_size"], rgrid["G_e1"], rgrid["G_e2"])
        g.add(4, "folding % (from the grid)", f"abs diff <= {TOL['fold_pp']:g} pp", abs(fc - fr) <= TOL["fold_pp"],
              f"{fc:.3f} vs {fr:.3f}")
        fin_c, fin_r = folds_c[n_init:], refj["stage4_refine"]["fold_values_in_call_order"][n_init:]
        okf = len(fin_c) == len(fin_r) and all(abs(p - q) <= TOL["fold_pp"] for p, q in zip(fin_c, fin_r))
        g.add(4, "folding % (pipeline, per refinement call)", f"abs diff <= {TOL['fold_pp']:g} pp", okf,
              f"{fin_c} vs {fin_r}")
        dm = np.abs(cgrid["mri_on_surface"].astype(np.float64) - rgrid["mri_on_surface"])[both]
        med, p95 = (float(np.median(dm)), float(np.percentile(dm, 95))) if dm.size else (np.inf, np.inf)
        g.add(4, "MRI on sheet abs diff", f"median <= {TOL['mri_median']:g}, p95 <= {TOL['mri_p95']:g}",
              med <= TOL["mri_median"] and p95 <= TOL["mri_p95"], f"median {med:.3g}, p95 {p95:.3g}")

    # ---------------- Stage 5
    same(5, "v5 key set", sorted(cgrid), sorted(rgrid))
    bad = []
    for k in sorted(set(cgrid) & set(rgrid)):
        x, y = cgrid[k], rgrid[k]
        if k in GRID_PATH_FIELDS:
            if x.dtype.kind != y.dtype.kind or x.shape != y.shape:
                bad.append(k)
        elif x.dtype != y.dtype or x.shape != y.shape:
            bad.append(f"{k} {x.dtype}{x.shape} vs {y.dtype}{y.shape}")
    g.add(5, "dtypes and shapes", "exact", not bad, "identical" if not bad else "; ".join(bad))
    same(5, "version", cgrid.get("version", np.array([-1])).tolist(), [5])
    for k in GRID_FRAME_FIELDS + GRID_LABEL_FIELDS:
        if k in cgrid and k in rgrid:
            exact(5, None, cgrid[k], rgrid[k], label=k)
        else:
            g.add(5, k, "exact", False, "missing")
    if shape_ok:
        both = cgrid["valid_surf"].astype(bool) & rgrid["valid_surf"].astype(bool)
        max_abs(5, None, TOL["xy_map_abs"], cgrid["xy_hist_map"][both], rgrid["xy_hist_map"][both],
                label="xy_hist_map (canvas px)")
        max_abs(5, None, TOL["histo_surface_abs"], cgrid["histo_on_surface"][both], rgrid["histo_on_surface"][both],
                label="histo_on_surface")
    g.run_info = {k: cj.get(k) for k in ("histo2mri_version", "torch", "numpy", "simpleitk", "threads",
                                         "wall_s", "peak_rss_gib", "skip_dense_qc",
                                         "histo2mri_source")}
    return g


def folding_pct(np, xyz_norm, valid, dims_xyz, e1, e2):
    """Folded share (%) of interior valid canvas nodes; the formula of histo2mri 0.2.0."""
    P = np.asarray(xyz_norm, np.float64) * (np.asarray(dims_xyz, np.float64) - 1.0)
    e1 = np.asarray(e1, np.float64) / np.linalg.norm(e1)
    e2 = np.asarray(e2, np.float64) / np.linalg.norm(e2)
    Pv, Pu = np.gradient(P, axis=0), np.gradient(P, axis=1)
    det = (Pu @ e1) * (Pv @ e2) - (Pu @ e2) * (Pv @ e1)
    v = np.asarray(valid, bool)
    inner = v & np.roll(v, 1, 0) & np.roll(v, -1, 0) & np.roll(v, 1, 1) & np.roll(v, -1, 1)
    inner[[0, -1], :] = False
    inner[:, [0, -1]] = False
    return 100.0 * float((det[inner] <= 0).mean()) if inner.any() else 0.0


def write_reports(results, a, reference_verified):
    rows = [r for g in results for r in g.rows]
    failed = [r for r in rows if not r["pass"]]
    verdict = "pass" if rows and not failed else "drift"
    report = {
        "verdict": verdict,
        "tested": {"label": a.tested_label, "histo2mri_version":
                   next((g.run_info.get("histo2mri_version") for g in results if getattr(g, "run_info", None)), None)},
        "webapp_pin": a.webapp_pin,
        "baseline": {"histo2mri_version": BASELINE_VERSION, "container": BASELINE_CONTAINER,
                     "dataset": DATASET_REPO, "revision": DATASET_REVISION, "manifest": MANIFEST_PATH,
                     "reference_verified": reference_verified},
        "sections": {g.section: {"pass": all(r["pass"] for r in g.rows),
                                 "run": getattr(g, "run_info", None),
                                 "stages": {str(s): {"gates": sum(1 for r in g.rows if r["stage"] == s),
                                                     "failed": sum(1 for r in g.rows if r["stage"] == s and not r["pass"])}
                                            for s in sorted({r["stage"] for r in g.rows})}}
                     for g in results},
        "gates": rows,
    }
    if a.report_json:
        with open(a.report_json, "w") as fh:
            json.dump(report, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    L = []
    L.append(f"### Webapp parity: **{'PASS' if verdict == 'pass' else 'DRIFT'}**\n")
    L.append("| | |\n|---|---|")
    src = next((g.run_info.get("histo2mri_source") for g in results if getattr(g, "run_info", None)), None)
    L.append(f"| Tested histo2mri | {a.tested_label or '-'} (package version {report['tested']['histo2mri_version']}"
             f"{', imported from ' + src if src else ''}) |")
    L.append(f"| Webapp container pin | {a.webapp_pin or '-'} |")
    L.append(f"| Fixture baseline | histo2mri {BASELINE_VERSION}, `{BASELINE_CONTAINER.split('@')[0]}` CPU, "
             f"`{DATASET_REPO}@{DATASET_REVISION[:12]}` |")
    if not reference_verified:
        L.append("| Reference | **not the pinned fixtures** (`--reference-dir` override; self-test only) |")
    L.append("")
    stages = sorted({r["stage"] for r in rows})
    L.append("| Section | " + " | ".join(f"Stage {s}" if s else "Run" for s in stages) + " | Wall | Peak RSS |")
    L.append("|---" * (len(stages) + 3) + "|")
    for g in results:
        cells = []
        for s in stages:
            rs = [r for r in g.rows if r["stage"] == s]
            nf = sum(1 for r in rs if not r["pass"])
            cells.append("-" if not rs else (f"pass ({len(rs)})" if nf == 0 else f"**FAIL {nf}/{len(rs)}**"))
        ri = getattr(g, "run_info", None) or {}
        wall = f"{ri['wall_s'] / 60:.1f} min" if ri.get("wall_s") else "-"
        rss = f"{ri['peak_rss_gib']:.1f} GiB" if ri.get("peak_rss_gib") else "-"
        L.append(f"| {g.section} | " + " | ".join(cells) + f" | {wall} | {rss} |")
    L.append("")
    L.append("Stages: " + "; ".join(f"{s} {STAGE_NAMES[s]}" for s in stages if s in STAGE_NAMES) + ".")
    L.append("")
    if failed:
        L.append("#### Failing gates\n")
        L.append("| Section | Stage | Quantity | Gate | Measured |\n|---|---|---|---|---|")
        for r in failed[:200]:
            L.append(f"| {r['section']} | {r['stage']} | `{r['quantity']}` | {r['rule']} | {_f(r['value'])} |")
        if len(failed) > 200:
            L.append(f"\n... and {len(failed) - 200} more (see the JSON report).")
        L.append("\nThe tested version does **not** reproduce the fixtures the webapp was validated against. "
                 "Do not move the webapp pin until the change is understood; if the new outputs are intended, "
                 "new fixtures and a new browser-parity run are needed.")
    else:
        L.append(f"All {len(rows)} gates pass: the tested version reproduces the histo2mri {BASELINE_VERSION} "
                 "parity fixtures within tolerance, so the webapp container pin can be moved to it without new "
                 "fixtures (the browser engine itself still needs its own parity run against the new container "
                 "if the webapp's engine changes).")
    md = "\n".join(L) + "\n"
    if a.report_md:
        with open(a.report_md, "w") as fh:
            fh.write(md)
    print(md)
    return 0 if verdict == "pass" else 1


def cmd_compare(a):
    import numpy as np
    sections = parse_sections(a.sections)
    reference_verified = a.reference_dir is None
    if reference_verified:
        verify_or_fetch(a.data_dir, sections, offline=True)
    results = []
    for s in sections:
        rdir = os.path.join(a.reference_dir, s, "cpu12") if a.reference_dir else ref_dir(a.data_dir, s)
        results.append(compare_section(s, rdir, os.path.join(a.work_dir, s), np))
    return write_reports(results, a, reference_verified)


def cmd_fetch(a):
    try:
        verify_or_fetch(a.data_dir, parse_sections(a.sections), offline=False)
    except (urllib.error.URLError, IOError) as e:
        die(f"error: could not fetch the pinned fixtures: {e}")
    return 0


def cmd_check(a):
    sections = parse_sections(a.sections)
    try:
        verify_or_fetch(a.data_dir, sections, offline=a.offline)
    except (urllib.error.URLError, IOError) as e:
        log(f"error: could not fetch the pinned fixtures: {e}")
        return 2
    env = dict(os.environ)
    n = str(a.threads)
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n,
               NUMEXPR_NUM_THREADS=n, PYTHONHASHSEED="0")
    env.setdefault("MPLBACKEND", "Agg")
    run_failed = False
    for s in sections:
        work = os.path.join(a.work_dir, s)
        os.makedirs(work, exist_ok=True)
        for f in ("candidate.json", "candidate.npz", "candidate_transform_grid.npz"):
            if os.path.exists(os.path.join(work, f)):
                os.remove(os.path.join(work, f))
        cmd = [sys.executable, os.path.abspath(__file__), "run", "--data-dir", a.data_dir, "--work-dir",
               a.work_dir, "--section", s, "--threads", n] + (["--skip-dense-qc"] if a.skip_dense_qc else [])
        log(f"running {s} ({n} CPU threads) ...")
        t0 = time.time()
        with open(os.path.join(work, "run.log"), "w") as fh:
            p = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
            _, status, ru = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
        log(f"  {s}: exit {p.returncode}, {time.time() - t0:.0f} s, child peak RSS {ru.ru_maxrss / 1048576:.1f} GiB")
        if p.returncode != 0:
            run_failed = True
            with open(os.path.join(work, "run.log")) as fh:
                log("".join(fh.readlines()[-40:]))
    rc = cmd_compare(a)
    return 2 if run_failed else rc


def parse_sections(text):
    out = [s.strip() for s in (text or "").split(",") if s.strip()]
    for s in out:
        if s not in SECTIONS:
            die(f"error: unknown section {s!r}; known: {', '.join(SECTIONS)}")
    return out or list(SECTIONS)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, work=True):
        sp.add_argument("--data-dir", required=True,
                        help="local mirror of the dataset at the pinned commit (created by fetch)")
        if work:
            sp.add_argument("--work-dir", required=True, help="scratch folder for runs and recorded outputs")

    def reports(sp):
        sp.add_argument("--sections", default=",".join(SECTIONS), help="comma-separated section ids")
        sp.add_argument("--report-json", default=None)
        sp.add_argument("--report-md", default=None)
        sp.add_argument("--tested-label", default=None, help="tested ref/version, shown in the report")
        sp.add_argument("--webapp-pin", default=None, help="histo2mri version the webapp pins, shown in the report")
        sp.add_argument("--reference-dir", default=None,
                        help="compare against <dir>/<section>/cpu12 instead of the verified fixtures (self-test)")

    sp = sub.add_parser("fetch", help="download and verify the pinned fixtures and inputs")
    common(sp, work=False)
    sp.add_argument("--sections", default=",".join(SECTIONS))
    sp.set_defaults(fn=cmd_fetch)

    sp = sub.add_parser("run", help="run one section with the recorders (used by check)")
    common(sp)
    sp.add_argument("--section", required=True, choices=sorted(SECTIONS))
    sp.add_argument("--threads", type=int, default=4)
    sp.add_argument("--skip-dense-qc", action="store_true")
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("compare", help="compare recorded outputs with the fixtures")
    common(sp)
    reports(sp)
    sp.set_defaults(fn=cmd_compare)

    sp = sub.add_parser("check", help="fetch, run every section, compare")
    common(sp)
    reports(sp)
    sp.add_argument("--offline", action="store_true", help="do not download; the data dir must be complete")
    sp.add_argument("--threads", type=int, default=4)
    sp.add_argument("--skip-dense-qc", action="store_true",
                    help="skip the full-resolution MRI-on-histology QC figure (not part of the transform)")
    sp.set_defaults(fn=cmd_check)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
