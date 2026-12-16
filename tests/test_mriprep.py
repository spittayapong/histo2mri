"""The optional MRI preparation (histo2mri.mriprep, histo2mri.synthseg) on synthetic volumes.

SynthSeg itself is replaced by a stand-in that labels the synthetic head, so these tests need
neither the 53 MB model nor a network; the real model runs in the parity check described in
the README.
"""
import json
import os
import sys

import numpy as np
import pytest
import SimpleITK as sitk

from histo2mri import cli, io, mriprep, synthseg

pytest.importorskip("nibabel", reason="nibabel is not installed")
pytest.importorskip("onnxruntime", reason="onnxruntime is not installed")


def synthetic_t1(path, size=(48, 44, 24), spacing=(1.0, 1.0, 2.0)):
    """A bright ellipsoidal 'brain' with a dark core (a 'ventricle') and a smooth bias field."""
    x, y, z = np.meshgrid(*(np.arange(n) * s for n, s in zip(size, spacing)), indexing="ij")
    cx, cy, cz = (np.array(size) - 1) * np.array(spacing) / 2
    r = ((x - cx) / 16) ** 2 + ((y - cy) / 14) ** 2 + ((z - cz) / 16) ** 2
    vol = np.where(r <= 1, 100.0, 5.0)
    vol[r <= 0.08] = 30.0
    vol *= 1.0 + 0.3 * (x / x.max())
    img = sitk.GetImageFromArray(vol.transpose(2, 1, 0).astype(np.float32))   # (z, y, x)
    img.SetSpacing(spacing)
    img.SetOrigin((-10.0, 5.0, 2.0))
    sitk.WriteImage(img, str(path))
    return path


def fake_synthseg(in_path, out_path, model_path, *, threads=None):
    """Label 2 for the bright tissue, 4 (lateral ventricle) for the dark core, 0 outside."""
    img = sitk.ReadImage(in_path, sitk.sitkFloat32)
    a = sitk.GetArrayFromImage(img)
    hi = np.percentile(a, 99)
    labels = np.zeros(a.shape, np.int32)
    labels[a > 0.5 * hi] = 2
    core = (a > 0.15 * hi) & (a <= 0.5 * hi)
    labels[core] = 4
    out = sitk.GetImageFromArray(labels)
    out.CopyInformation(img)
    sitk.WriteImage(out, out_path)
    return 0.0


@pytest.fixture
def no_model(monkeypatch, tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"stand-in")
    monkeypatch.setattr(synthseg, "resolve_model", lambda path=None, progress=None: str(model))
    monkeypatch.setattr(synthseg, "run_synthseg", fake_synthseg)


def test_brain_mask_excludes_csf_labels_keeps_fourth_ventricle_and_closes():
    labels = np.full((9, 9, 9), 2, np.int32)
    labels[0] = 0                     # background
    labels[4, 4, 4] = 15              # fourth ventricle: kept
    labels[1:3] = 44                  # inferior lateral ventricle next to background: excluded
    labels[6, 6, 6] = 24              # an isolated CSF voxel: closed over
    m = mriprep.brain_mask(labels)
    assert m.dtype == np.uint8
    assert m[4, 4, 4] == 1 and m[6, 6, 6] == 1
    assert m[0].sum() == 0
    assert m[1:3, 2:7, 2:7].sum() == 0
    assert set(mriprep.EXCLUDE_LABELS) == {0, 4, 5, 14, 24, 31, 43, 44, 63}


def test_crop_keeps_the_margin_in_voxels_per_axis():
    mask = np.zeros((30, 40, 50), np.uint8)    # (z, y, x)
    mask[10:20, 15:25, 20:30] = 1
    img = sitk.GetImageFromArray(mask)
    img.SetSpacing((0.5, 1.0, 2.0))
    t1, m, index, size = mriprep.crop_around_mask(img, img, margin_mm=5.0)
    # x: ceil(5/0.5)=10 voxels, y: 5, z: ceil(5/2)=3.
    assert index == [10, 10, 7]
    assert size == [30, 20, 16]
    assert t1.GetSize() == tuple(size)
    with pytest.raises(RuntimeError, match="empty"):
        mriprep.crop_around_mask(img * 0, img * 0)


def test_preprocess_file_resamples_anisotropic_voxels(tmp_path, no_model):
    raw = synthetic_t1(tmp_path / "sub-01_T1w.nii.gz")
    out = mriprep.preprocess_file(str(raw), str(tmp_path / "out"))

    assert os.path.basename(out["mri"]) == "sub-01_T1w.nii.gz"
    assert os.path.basename(out["mri_mask"]) == "sub-01_desc-brain_mask.nii.gz"
    assert os.path.basename(out["qc"]) == "sub-01_qc_00_mri_preproc.png"
    for key in ("mri", "mri_mask", "sidecar", "qc"):
        assert os.path.exists(out[key]), key

    t1, mask = sitk.ReadImage(out["mri"]), sitk.ReadImage(out["mri_mask"])
    assert t1.GetSpacing() == pytest.approx((1.0, 1.0, 1.0))
    assert t1.GetSize() == mask.GetSize()
    a, m = sitk.GetArrayFromImage(t1), sitk.GetArrayFromImage(mask)
    assert set(np.unique(m)) == {0, 1}
    # Linear resampling of the masked T1w spreads it by at most one input voxel (two output voxels) past the
    # nearest-neighbour mask.
    from scipy.ndimage import binary_dilation
    assert np.all(a[~binary_dilation(m > 0, iterations=2)] == 0)
    # The 'ventricle' core is excluded from the mask.
    centre = tuple(s // 2 for s in m.shape)
    assert m[centre] == 0

    side = json.load(open(out["sidecar"]))
    assert side["Measurements"]["resampled_isotropic"] is True
    assert side["Parameters"]["SynthSeg"]["ModelSHA256"] == synthseg.MODEL_SHA256
    assert side["Parameters"]["CropMarginMM"] == 5.0
    assert side["Parameters"]["ExcludedLabels"] == list(mriprep.EXCLUDE_LABELS)


def test_preprocess_file_keeps_isotropic_voxels_native(tmp_path, no_model):
    raw = synthetic_t1(tmp_path / "t1.nii.gz", size=(48, 44, 40), spacing=(0.8, 0.8, 0.82))
    out = mriprep.preprocess_file(str(raw), str(tmp_path / "out"), "x", crop_margin_mm=0.0)
    t1 = sitk.ReadImage(out["mri"])
    assert t1.GetSpacing() == pytest.approx((0.8, 0.8, 0.82))
    assert out["info"]["resampled_isotropic"] is False
    assert out["info"]["final_size"] == out["info"]["crop_size_xyz"]
    m = sitk.GetArrayFromImage(sitk.ReadImage(out["mri_mask"]))
    assert np.all(sitk.GetArrayFromImage(t1)[m == 0] == 0)   # background = 0 exactly


def test_default_prefix():
    assert mriprep.default_prefix("/a/sub-01_T1w.nii.gz") == "sub-01"
    assert mriprep.default_prefix("head.nii") == "head"


def test_preprocess_bids_once_per_subject(tmp_path, no_model):
    bids = tmp_path / "bids"
    (bids / "sub-01" / "anat").mkdir(parents=True)
    synthetic_t1(bids / "sub-01" / "anat" / "sub-01_T1w.nii.gz")
    out_root = tmp_path / "out" / "mri_preproc"
    lines = []
    results = mriprep.preprocess_bids(str(bids), str(out_root), ["01", "sub-01", "02"],
                                      progress=lines.append)
    assert [r["subject"] for r in results] == ["01", "02"]
    assert results[0]["status"] == "ok" and results[1]["status"] == "error"
    assert "FileNotFoundError" in results[1]["error"]
    assert (out_root / "dataset_description.json").exists()
    assert (out_root / "qc" / "sub-01_qc_00_mri_preproc.png").exists()
    assert not list((out_root).glob("sub-02/anat/*"))
    assert len(lines) == 2
    # The input dataset is only read.
    assert sorted(p.name for p in (bids / "sub-01" / "anat").iterdir()) == ["sub-01_T1w.nii.gz"]


def test_resolve_section_reads_the_prepared_mri(tmp_path):
    histo = tmp_path / "bids" / "derivatives" / "cleanslide" / "sub-01" / "micr"
    histo.mkdir(parents=True)
    (histo / "sub-01_sample-1_stain-HE_desc-clean_BF.tif").write_bytes(b"")
    default = io.resolve_section(str(tmp_path / "bids"), "01", "1")
    assert default["mri"].endswith(os.path.join("bids", "sub-01", "anat", "sub-01_T1w.nii.gz"))
    assert os.path.join("derivatives", "brainmask") in default["mri_mask"]
    prepared = io.resolve_section(str(tmp_path / "bids"), "01", "1", mri_root=str(tmp_path / "prep"))
    assert prepared["mri"] == str(tmp_path / "prep" / "sub-01" / "anat" / "sub-01_T1w.nii.gz")
    assert prepared["mri_mask"] == str(tmp_path / "prep" / "sub-01" / "anat" / "sub-01_desc-brain_mask.nii.gz")


# --- model resolution -------------------------------------------------------------------

def test_model_from_option_env_and_cache(tmp_path, monkeypatch):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(synthseg, "MODEL_SHA256", synthseg._sha256(str(model)))
    monkeypatch.delenv(synthseg.MODEL_ENV, raising=False)
    assert synthseg.resolve_model(str(model)) == str(model)
    monkeypatch.setenv(synthseg.MODEL_ENV, str(model))
    assert synthseg.resolve_model() == str(model)
    monkeypatch.delenv(synthseg.MODEL_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cached = synthseg.cache_path()
    assert cached.startswith(str(tmp_path / "cache" / "neurodesk" / "synthseg"))
    os.makedirs(os.path.dirname(cached))
    model.rename(cached)
    assert synthseg.resolve_model() == cached


def test_model_with_the_wrong_checksum_is_refused(tmp_path, monkeypatch):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"not the model")
    with pytest.raises(ValueError, match="SHA-256"):
        synthseg.resolve_model(str(model))
    with pytest.raises(FileNotFoundError):
        synthseg.resolve_model(str(tmp_path / "missing.onnx"))


def test_missing_model_offline_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.delenv(synthseg.MODEL_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HISTO2MRI_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="--synthseg-model"):
        synthseg.resolve_model()


def test_unwritable_cache_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.delenv(synthseg.MODEL_ENV, raising=False)
    monkeypatch.delenv("HISTO2MRI_OFFLINE", raising=False)
    monkeypatch.delenv("NEURODESK_OFFLINE", raising=False)
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("XDG_CACHE_HOME", str(blocker))   # a file, so no folder can be made in it
    with pytest.raises(RuntimeError, match="cannot write"):
        synthseg.resolve_model()


def test_missing_onnxruntime_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ImportError, match=r"histo2mri\[mri\]"):
        synthseg._deps()


# --- command line -----------------------------------------------------------------------

REGISTER = ["register", "--histo", "h.tif", "--histo-mask", "m.tif", "--mri", "t1.nii.gz",
            "--orientation", "coronal", "--histo-pixel-size", "5", "-o", "out/sec",
            "--device", "cpu"]


def _exit(argv):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    return stop.value.code


def test_register_needs_a_brain_mask_without_preprocess_mri():
    assert "--mri-mask is required" in str(_exit(REGISTER))


def test_preprocess_mri_makes_the_brain_mask_itself():
    assert "leave out --mri-mask" in str(_exit(REGISTER + ["--mri-mask", "b.nii.gz", "--preprocess-mri"]))


@pytest.mark.parametrize("option", [["--synthseg-model", "m.onnx"], ["--crop-margin-mm", "3"]])
def test_mri_settings_need_preprocess_mri(option):
    assert "only applies with --preprocess-mri" in str(_exit(REGISTER + ["--mri-mask", "b.nii.gz"] + option))
    assert "only applies with --preprocess-mri" in str(
        _exit(["bids", "in", "out", "participant", "--device", "cpu"] + option))


def test_mri_options_parse():
    parser = cli.build_arg_parser()
    r = parser.parse_args(REGISTER + ["--preprocess-mri", "--synthseg-model", "m.onnx"])
    assert r.preprocess_mri and r.mri_mask is None and r.synthseg_model == "m.onnx"
    assert cli._mri_kwargs(r) == {"model_path": "m.onnx", "crop_margin_mm": 5.0}
    b = parser.parse_args(["bids", "d", "o", "participant", "--preprocess-mri", "--cleanslide",
                           "--crop-margin-mm", "2.5"])
    assert b.preprocess_mri and b.cleanslide and cli._mri_kwargs(b)["crop_margin_mm"] == 2.5
    assert not parser.parse_args(["bids", "d", "o", "participant"]).preprocess_mri
    p = parser.parse_args(["preprocess-mri", "--mri", "t1.nii.gz", "-o", "out/sub-01"])
    assert (p.command, p.mri, p.output, p.crop_margin_mm) == ("preprocess-mri", "t1.nii.gz", "out/sub-01", None)
    with pytest.raises(SystemExit):
        parser.parse_args(["preprocess-mri", "--mri", "t1.nii.gz", "-o", "o", "--crop-margin-mm", "-1"])


def test_preprocess_mri_subcommand_writes_and_prints_paths(tmp_path, no_model, capsys):
    raw = synthetic_t1(tmp_path / "sub-01_T1w.nii.gz")
    assert _exit(["preprocess-mri", "--mri", str(raw), "-o", str(tmp_path / "out") + os.sep]) == 0
    printed = capsys.readouterr().out
    assert "sub-01 ... DONE" in printed
    for name in ("sub-01_T1w.nii.gz", "sub-01_desc-brain_mask.nii.gz", "sub-01_T1w.json",
                 "sub-01_qc_00_mri_preproc.png"):
        assert (tmp_path / "out" / name).exists()
        assert name in printed


def test_preprocess_mri_subcommand_exits_1_on_a_missing_file(tmp_path, no_model, capsys):
    assert _exit(["preprocess-mri", "--mri", str(tmp_path / "none.nii.gz"), "-o", str(tmp_path / "o")]) == 1
    assert "FAILED (FileNotFoundError" in capsys.readouterr().out


def test_bids_preprocess_mri_prepares_each_subject_once_and_registers_to_it(tmp_path, no_model, monkeypatch):
    bids = tmp_path / "bids"
    for sub, samples in (("01", ("1", "2")), ("02", ("1",))):
        anat = bids / f"sub-{sub}" / "anat"
        anat.mkdir(parents=True)
        if sub == "01":   # sub-02 has no T1w, so its MRI preparation fails
            synthetic_t1(anat / f"sub-{sub}_T1w.nii.gz")
        micr = bids / "derivatives" / "cleanslide" / f"sub-{sub}" / "micr"
        micr.mkdir(parents=True, exist_ok=True)
        for sample in samples:
            (micr / f"sub-{sub}_sample-{sample}_stain-HE_desc-clean_BF.tif").write_bytes(b"")

    prepared, registered = [], []
    real = mriprep.preprocess_file
    monkeypatch.setattr(mriprep, "preprocess_file",
                        lambda raw, *a, **k: prepared.append(raw) or real(raw, *a, **k))

    def fake_register(bids_root, subject, sample, out_dir, *, stain=None, histo_root=None,
                      mri_root=None, **kwargs):
        paths = io.resolve_section(bids_root, subject, sample, stain, histo_root, mri_root)
        assert os.path.exists(paths["mri"]) and os.path.exists(paths["mri_mask"])
        registered.append((subject, sample, mri_root))
        return {"output_npz": "x.npz", "n_clean_matches": 10, "best_scale": 1.0, "elapsed_sec": 0.0}

    monkeypatch.setattr(cli, "register_section", fake_register)
    out = tmp_path / "out"
    assert _exit(["bids", str(bids), str(out), "participant", "--preprocess-mri",
                  "--device", "cpu", "--summary", str(out / "log.tsv")]) == 0

    # Once per subject (sub-01 has two sections), not per section.
    assert sorted(os.path.basename(p) for p in prepared) == ["sub-01_T1w.nii.gz", "sub-02_T1w.nii.gz"]
    root = str(out / "mri_preproc")
    assert registered == [("01", "1", root), ("01", "2", root)]
    for sample in ("1", "2"):
        base = f"sub-01_sample-{sample}_stain-HE"
        assert (out / "sub-01" / base / f"{base}_qc_00_mri_preproc.png").exists()
    import pandas as pd
    log = pd.read_csv(out / "log.tsv", sep="\t")
    assert sorted(log["status"]) == ["error", "ok", "ok"]
    assert "MRI preprocessing" in log.loc[log["status"] == "error", "error"].item()
    assert not (bids / "sub-01" / "anat" / "sub-01_desc-brain_mask.nii.gz").exists()
