"""SynthSeg 2.0 whole-head segmentation with ONNX Runtime, for the optional MRI preprocessing.

A pure-Python port of the Neurodesk SynthSeg command line (the neurodesk/webapps "synthseg"
package, whose pre- and postprocessing live in exes/synthseg/src/{volume,post}.rs and
exes/synth-common/src/volume.rs), run on ONNX Runtime's CPU provider in 64-bit Python, so a
large or high-resolution volume is not limited by WebAssembly memory. It uses the same model
file, synthseg-2.0.onnx (a float32 export of FreeSurfer's synthseg_2.0.h5), and reproduces
that tool's labels voxel for voxel in the default mode (flip averaging and topology
postprocessing, as mri_synthseg does by default).

The model (53 MB) is found, in this order:

    1. the model_path argument (histo2mri --synthseg-model PATH)
    2. the HISTO2MRI_SYNTHSEG_MODEL environment variable
    3. the cache shared with the Neurodesk SynthSeg tool,
       $XDG_CACHE_HOME/neurodesk/synthseg/<digest>/synthseg-2.0.onnx
       (~/.cache/... when XDG_CACHE_HOME is not set), downloaded there and checked when
       missing, unless HISTO2MRI_OFFLINE=1 or NEURODESK_OFFLINE=1.

Every copy is checked against MODEL_SHA256 before use.

onnxruntime and nibabel are optional dependencies: pip install "histo2mri[mri]".
"""
import hashlib
import math
import os
import tempfile
import time
import urllib.request

import numpy as np
from scipy import ndimage

MODEL_FILENAME = "synthseg-2.0.onnx"
MODEL_SHA256 = "94412cd4ece229cee1ec21ac05d9aa6f084ea7b600303d2e598707d86a9a9b13"
MODEL_BYTES = 52983030
MODEL_URL = ("https://huggingface.co/datasets/neurodeskorg/webapps/resolve/"
             "356a4adbce52cf9052d61ef90b14ba263e7c25e9/synthseg/models/" + MODEL_FILENAME)
MODEL_ENV = "HISTO2MRI_SYNTHSEG_MODEL"

# FreeSurfer label of each of the 33 output channels.
LABELS = np.array([
    0, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28,
    41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60,
], dtype=np.int32)

# Channel that each channel becomes when the volume is mirrored left-right.
FLIP = [
    0, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 11, 12, 13, 29, 30, 16, 31, 32,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 17, 18,
]

# Topology class of each channel: the channels of one class keep only their largest
# 6-connected component together.
TOPOLOGY = [
    0, 4, 4, 4, 4, 5, 5, 6, 7, 8, 9, 1, 2, 3, 10, 11, 0, 12, 13,
    14, 14, 14, 14, 15, 15, 16, 17, 18, 19, 20, 21, 22, 23,
]


def _deps():
    """Import onnxruntime and nibabel, or say how to install them."""
    try:
        import nibabel
        import onnxruntime
    except ImportError as e:
        raise ImportError(
            "MRI preprocessing (--preprocess-mri, histo2mri preprocess-mri) needs onnxruntime "
            "and nibabel; install them with pip install \"histo2mri[mri]\"") from e
    return onnxruntime, nibabel


def default_threads():
    """CPU threads available to this process (Slurm and taskset aware), at most 8."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    return max(1, min(8, n))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path, where):
    """Return path if it is the expected model, otherwise raise."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"SynthSeg model not found: {path} ({where})")
    found = _sha256(path)
    if found != MODEL_SHA256:
        raise ValueError(f"SynthSeg model {path} ({where}) has SHA-256 {found}, expected "
                         f"{MODEL_SHA256}; delete it or point to an intact copy of {MODEL_FILENAME}")
    return path


def cache_path():
    """Where the model is cached: $XDG_CACHE_HOME (or ~/.cache)/neurodesk/synthseg/<digest>/."""
    root = os.environ.get("XDG_CACHE_HOME")
    if not root:
        root = os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(root, "neurodesk", "synthseg", MODEL_SHA256[:16], MODEL_FILENAME)


def _offline():
    return any(os.environ.get(name) == "1" for name in ("HISTO2MRI_OFFLINE", "NEURODESK_OFFLINE"))


def _download(path):
    """Download the model to path, checking its size and SHA-256 before it is moved in place."""
    folder = os.path.dirname(path)
    try:
        os.makedirs(folder, exist_ok=True)
        handle, partial = tempfile.mkstemp(prefix=MODEL_FILENAME + ".", suffix=".partial", dir=folder)
    except OSError as e:
        raise RuntimeError(
            f"cannot write the SynthSeg model cache {folder} ({e}). Download {MODEL_URL} "
            f"yourself and pass it with --synthseg-model PATH or {MODEL_ENV}=PATH") from e
    try:
        with os.fdopen(handle, "wb") as out, urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                out.write(block)
        size = os.path.getsize(partial)
        if size != MODEL_BYTES or _sha256(partial) != MODEL_SHA256:
            raise RuntimeError(f"the downloaded {MODEL_FILENAME} ({size} bytes) failed its "
                               f"SHA-256 check")
        os.replace(partial, path)
    except Exception as e:
        if os.path.exists(partial):
            os.remove(partial)
        if isinstance(e, RuntimeError):
            raise
        raise RuntimeError(
            f"could not download the SynthSeg model from {MODEL_URL} ({type(e).__name__}: {e}). "
            f"When offline, pass a copy with --synthseg-model PATH or {MODEL_ENV}=PATH") from e
    return path


def resolve_model(model_path=None, progress=None):
    """Find the SynthSeg model (see the module docstring for the order) and check it.

    Args:
        model_path: Explicit model file, or None.
        progress: Optional callable given one status line before a download.
    Returns:
        Path of a model file whose SHA-256 is MODEL_SHA256.
    Raises:
        FileNotFoundError, ValueError: An explicit or environment path is missing or wrong.
        RuntimeError: The model is not cached and cannot be downloaded.
    """
    if model_path:
        return _check(os.path.abspath(model_path), "--synthseg-model")
    if os.environ.get(MODEL_ENV):
        return _check(os.path.abspath(os.environ[MODEL_ENV]), MODEL_ENV)
    path = cache_path()
    if os.path.exists(path):
        return _check(path, "cache")
    if _offline():
        raise RuntimeError(
            f"the SynthSeg model is not in the cache {path} and downloading is switched off "
            f"(HISTO2MRI_OFFLINE/NEURODESK_OFFLINE); pass it with --synthseg-model PATH or {MODEL_ENV}=PATH")
    if progress:
        progress(f"Downloading {MODEL_FILENAME} ({MODEL_BYTES / 1e6:.0f} MB) to {path}")
    return _download(path)


def _separable_trilinear(vol, coords_list):
    """Separable 1D linear interpolation along axes 0, 1, 2 (exact trilinear, low RAM)."""
    cur = vol
    for axis, coords in enumerate(coords_list):
        n = cur.shape[axis]
        i0 = np.floor(coords).astype(np.intp)
        i1 = np.minimum(i0 + 1, n - 1)
        t = (coords - i0).astype(np.float64)
        shape_t = [1, 1, 1]
        shape_t[axis] = len(coords)
        t = t.reshape(shape_t)
        v0 = np.take(cur, i0, axis=axis)
        v1 = np.take(cur, i1, axis=axis)
        cur = v0 * (1.0 - t) + v1 * t
    return cur


def _resample_1mm(data, aff, voxel_size_mm=1.0):
    """Resample to voxel_size_mm along each stored axis, as the Neurodesk tool does."""
    spacing = np.sqrt(np.sum(aff[:3, :3] ** 2, axis=0))
    if all(0.95 <= s <= 1.05 for s in spacing) and voxel_size_mm == 1.0:
        return data, aff.copy()

    factors = spacing / voxel_size_mm
    sigmas = [0.0 if f > 1.0 else 0.25 / f for f in factors]
    filtered = ndimage.gaussian_filter(data, sigma=sigmas, mode="reflect", truncate=4.0)

    coords_list = []
    for a in range(3):
        f = float(factors[a])
        start = -(f - 1.0) / (2.0 * f)
        step = 1.0 / f
        n_out = int(math.ceil(data.shape[a] * f))
        c = np.clip(start + np.arange(n_out, dtype=np.float64) * step, 0.0, data.shape[a] - 1.0)
        coords_list.append(c)

    out = _separable_trilinear(filtered, coords_list)
    new_aff = aff.copy()
    for a in range(3):
        new_aff[:3, a] /= factors[a]
    for a in range(3):
        new_aff[:3, 3] -= new_aff[:3, a] * 0.5 * (factors[a] - 1.0)
    return out, new_aff


def _blur_posteriors_inplace(post):
    """Exact 3x3x3 separable GaussianBlur(sigma=0.5) with zero padding, per channel."""
    side = math.exp(-1.0 / (2.0 * 0.25))
    k_side = np.float32(side / (1.0 + 2.0 * side))
    k_mid = np.float32(1.0 / (1.0 + 2.0 * side))
    tmp = np.empty_like(post[0])
    for c in range(post.shape[0]):
        ch = post[c]
        tmp[:] = ch * k_mid
        tmp[1:] += ch[:-1] * k_side
        tmp[:-1] += ch[1:] * k_side
        ch[:] = tmp
        tmp[:] = ch * k_mid
        tmp[:, 1:] += ch[:, :-1] * k_side
        tmp[:, :-1] += ch[:, 1:] * k_side
        ch[:] = tmp
        tmp[:] = ch * k_mid
        tmp[:, :, 1:] += ch[:, :, :-1] * k_side
        tmp[:, :, :-1] += ch[:, :, 1:] * k_side
        ch[:] = tmp


def _largest_cc_6(mask):
    labeled, n = ndimage.label(mask)
    if n <= 1:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return labeled == int(np.argmax(counts))


def run_synthseg(in_path, out_path, model_path, *, threads=None):
    """Segment a NIfTI head volume with SynthSeg 2.0 (default mode) and write its labels.

    Steps, as in the Neurodesk tool: resample to 1 mm, align to RAS, rescale the
    0.5-99.5 percentile range to [0, 1], pad to a multiple of 32 (at least 128), run the
    network on the volume and on its left-right mirror and average the blurred posteriors,
    keep the largest foreground component and the largest component of each topology class,
    take the arg-max label and restore the stored axis order.

    Args:
        in_path: Input NIfTI (any contrast; the first volume of a 4D file is used).
        out_path: Output NIfTI of int32 FreeSurfer labels on the 1 mm grid.
        model_path: A checked synthseg-2.0.onnx (see resolve_model).
        threads: ONNX Runtime intra-op threads; default_threads() when None.
    Returns:
        Elapsed seconds.
    Raises:
        ImportError: If onnxruntime or nibabel is missing.
        RuntimeError: If the network returns non-finite values.
    """
    ort, nib = _deps()
    t0 = time.perf_counter()
    nii = nib.load(in_path)
    data = np.asarray(nii.dataobj, dtype=np.float64)
    if data.ndim > 3:
        data = data[..., 0]
    aff = nii.affine.astype(np.float64)

    data_1mm, aff_1mm = _resample_1mm(data, aff, 1.0)
    del data

    ornt = nib.orientations.io_orientation(aff_1mm)
    ras = nib.orientations.apply_orientation(data_1mm, ornt)
    del data_1mm

    lo, hi = np.percentile(ras, [0.5, 99.5])
    if hi > lo:
        scaled = np.clip((ras - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    else:
        scaled = np.zeros(ras.shape, dtype=np.float32)
    aligned_shape = ras.shape
    del ras

    padded = tuple(max(128, ((s + 31) // 32) * 32) for s in aligned_shape)
    o0, o1, o2 = ((p - a) // 2 for p, a in zip(padded, aligned_shape))
    a0, a1, a2 = aligned_shape
    inp = np.zeros((1, 1, *padded), dtype=np.float32)
    inp[0, 0, o0:o0 + a0, o1:o1 + a1, o2:o2 + a2] = scaled
    del scaled

    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False   # bounds the peak memory
    opts.enable_mem_pattern = False
    opts.intra_op_num_threads = threads or default_threads()
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    post = sess.run(None, {in_name: inp})[0][0]   # (33, px, py, pz)
    if not np.all(np.isfinite(post)):
        raise RuntimeError("SynthSeg inference produced non-finite values")
    _blur_posteriors_inplace(post)

    inp_flip = np.ascontiguousarray(inp[:, :, ::-1, :, :])
    del inp
    other = sess.run(None, {in_name: inp_flip})[0][0]
    del inp_flip, sess
    if not np.all(np.isfinite(other)):
        raise RuntimeError("SynthSeg flipped inference produced non-finite values")
    _blur_posteriors_inplace(other)
    for c in range(33):
        post[c] = 0.5 * (post[c] + other[FLIP[c], ::-1, :, :])
    del other

    fg = _largest_cc_6(post[1:].sum(axis=0) > 0.25)
    post[1:, ~fg] = 0.0
    del fg
    for cls in range(1, max(TOPOLOGY) + 1):
        chs = [c for c in range(33) if TOPOLOGY[c] == cls]
        m = np.zeros(post.shape[1:], dtype=bool)
        for c in chs:
            m |= post[c] > 0.25
        m = _largest_cc_6(m)
        for c in chs:
            post[c][~m] = 0.0
    post = np.ascontiguousarray(post[:, o0:o0 + a0, o1:o1 + a1, o2:o2 + a2])

    labels_ras = LABELS[np.argmax(post, axis=0)].astype(np.int32)
    del post

    # Exact inverse of nib.orientations.apply_orientation.
    labels_out = np.transpose(labels_ras, [int(ornt[i, 0]) for i in range(3)])
    for i in range(3):
        if ornt[i, 1] == -1:
            labels_out = np.flip(labels_out, axis=i)
    labels_out = np.ascontiguousarray(labels_out, dtype=np.int32)

    out_nii = nib.Nifti1Image(labels_out, aff_1mm)
    out_nii.set_sform(aff_1mm, code=2)
    out_nii.set_qform(aff_1mm, code=0)
    tmp = out_path + ".tmp.nii.gz"
    nib.save(out_nii, tmp)
    os.replace(tmp, out_path)
    return time.perf_counter() - t0
