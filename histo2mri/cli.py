"""Command-line entry point, with one subcommand per way of giving the input.

    histo2mri register --histo H --histo-mask M --mri T1 --mri-mask B -o OUT/PREFIX \\
                       --orientation coronal --histo-pixel-size 5 [--rotation DEG] [--flip xy]
    histo2mri bids <bids_dir> <output_dir> participant [--participant-label LABEL ...]
    histo2mri preprocess-mri --mri RAW_T1 -o OUT/PREFIX

register runs one section given as explicit files (pipeline.register_files), as tools such as
FSL BET do; what a BIDS sidecar would hold (cutting plane, rotation, flip, pixel size) is
given as options. Its outputs are written as <OUT>/<PREFIX>_*. It exits with status 1 if the
section fails.

bids is a BIDS App. The dataset is the list of what there is to process: it takes the sections
the dataset holds, narrowed by the label options, and for each one calls
pipeline.register_section and writes that section's outputs to
<output_dir>/<sub-X>/<sub-X_sample-Y_stain-Z>/. The output folder is a BIDS derivative, so a
dataset_description.json is written at its root, and a run summary TSV records one row per
section.

With --cleanslide, either subcommand first cleans raw histology with the cleanslide package
(histo2mri.clean) and then registers the cleaned section: register takes the raw slide as
--histo and writes the cleaned files and cleanslide's QC panels next to its outputs; bids reads
the raw sections of the dataset and writes the cleanslide derivative to <output_dir>/cleanslide/,
leaving the input dataset untouched.

With --preprocess-mri, either subcommand first prepares the raw T1w (histo2mri.mriprep: N4
bias correction, a SynthSeg 2.0 brain mask, masking, crop and, for anisotropic voxels,
isotropic resampling) and registers to the prepared volume and mask: register takes the raw
T1w as --mri, needs no --mri-mask, and writes the prepared files and their QC figure next to
its outputs; bids prepares each selected subject's raw T1w once, into
<output_dir>/mri_preproc/, leaving the input dataset untouched. preprocess-mri does only this
step, for one T1w, so the prepared MRI can be checked and reused.

Console output: one status line per section. Warnings from the pipeline are shown; with
--verbose, each pipeline step as it starts ("[k/N] name"), all log messages (including
per-iteration progress) and progress bars are shown.
Each section's own log file always contains the INFO-level messages.
"""
import matplotlib
matplotlib.use("Agg")
import argparse
import logging
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
import pandas as pd
import torch
from . import __version__
from .clean import clean_bids, clean_file, parse_background_threshold
from .mriprep import CROP_MARGIN_MM, default_prefix, preprocess_bids, preprocess_file
from .io import ORIENTATION_PERMUTE, find_sections, resolve_section, write_dataset_description
from .pipeline import PROFILES, _histo_stem, register_files, register_section


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _pipeline_options():
    """Parent parser with the pipeline settings both subcommands share."""
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_argument_group("pipeline settings")
    g.add_argument("--profile", default="default", choices=sorted(PROFILES),
                   help="Named parameter set (see histo2mri.pipeline.PROFILES); applies to the "
                        "whole run. Use he-cblock only for H&E cerebellum-block sections.")
    g.add_argument("--ransac-sample-size", type=int, default=5,
                   help="Matches per RANSAC TPS hypothesis. Sections that yield few matches "
                        "sparse section need 3; this will be derived from the match count later.")
    g.add_argument("--pad-multiple", type=int, default=64,
                   help="The histology is padded to a multiple of this (px).")
    g.add_argument("--pclip", nargs=2, type=float, default=(1, 99), metavar=("LOW", "HIGH"),
                   help="Percentiles for the MRI intensity normalisation.")
    g.add_argument("--scale-max", type=float, default=1.30, help="Upper end of the histology scale search.")
    g.add_argument("--scale-step", type=float, default=0.05, help="Step of the histology scale search.")
    g.add_argument("--device", default=None, help="cuda:0 / cpu; auto-detect if omitted")
    g.add_argument("--mri-on-histo-tile-size", type=_positive_int, default=None, metavar="N",
                   help="MRI-on-histology checkerboard tile size in pixels (default: about six tiles across the shorter side).")
    g.add_argument("--lam-area", type=float, default=2.0,
                   help="Local rigidity: weight on log(area/area0)^2 (properness). 0 disables rigidity.")
    g.add_argument("--lam-shape", type=float, default=0.0,
                   help="Local rigidity: weight on first-fundamental-form drift (orthonormality).")
    g.add_argument("--w-rigid-mode", default="mask", choices=["mask", "conf", "edge", "none"],
                   help="Spatial rigidity weight map used by the refinement.")
    g.add_argument("--save-roi-qc", action="store_true", default=True,
                   help="Save ROI QC figures (enabled by default, retained for compatibility).")
    g.add_argument("--verbose", action="store_true",
                   help="Show all log messages and progress bars on the console.")
    return p


def _threshold_arg(text):
    try:
        return parse_background_threshold(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _cleaning_options():
    """Parent parser with the optional cleanslide step both subcommands share."""
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_argument_group("cleaning raw histology first (needs the cleanslide package)")
    g.add_argument("--cleanslide", action="store_true",
                   help="clean the raw histology with cleanslide (artifact removal and tissue "
                        "masking) before registering it; cleanslide's QC panels are written too")
    g.add_argument("--cleanslide-background-threshold", type=_threshold_arg, default=None,
                   metavar="N|auto",
                   help="grey level (0-255) above which a pixel is slide, or 'auto' to estimate "
                        "it per section. bids: overrides each sidecar's BackgroundThreshold; "
                        "default: the sidecar's value, else cleanslide's default (240)")
    return p


def _non_negative_float(text):
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError("expected a number >= 0")
    return value


def _mri_options(with_flag):
    """Parent parser with the optional MRI preparation; with_flag adds --preprocess-mri."""
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_argument_group(("preparing a raw T1w first" if with_flag else "MRI preparation settings")
                             + " (needs pip install \"histo2mri[mri]\")")
    if with_flag:
        g.add_argument("--preprocess-mri", action="store_true",
                       help="prepare the raw T1w (N4 bias correction, SynthSeg 2.0 brain mask, "
                            "masking, crop, isotropic resampling of anisotropic voxels) before "
                            "registering; its QC figure is written too")
    g.add_argument("--synthseg-model", default=None, metavar="PATH",
                   help="synthseg-2.0.onnx to use; default: $HISTO2MRI_SYNTHSEG_MODEL, else the "
                        "Neurodesk cache (~/.cache/neurodesk/synthseg/), downloaded if missing")
    g.add_argument("--crop-margin-mm", type=_non_negative_float, default=None, metavar="MM",
                   help=f"margin kept around the brain mask when cropping (default {CROP_MARGIN_MM:g})")
    return p


def build_arg_parser():
    """Build the argument parser."""
    common = _pipeline_options()
    cleaning = _cleaning_options()
    mri = _mri_options(with_flag=True)
    p = argparse.ArgumentParser(
        prog="histo2mri", description="Register 2D histology sections to their MRI volume")
    p.add_argument("--version", action="version", version=f"histo2mri {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="{register,bids,preprocess-mri}")

    r = sub.add_parser("register", parents=[common, cleaning, mri],
                       help="register one section given as explicit files",
                       description="Register one histology section given as explicit files.")
    g = r.add_argument_group("inputs and output")
    g.add_argument("--histo", required=True,
                   help="cleaned gray histology image (e.g. 2D TIFF); with --cleanslide, the raw "
                        "RGB slide (.tif, .tiff or .png)")
    g.add_argument("--histo-mask", default=None,
                   help="tissue mask on the histology grid; required unless --cleanslide, which "
                        "makes it")
    g.add_argument("--mri", required=True,
                   help="MRI volume with its geometry in the header (e.g. .nii.gz); with "
                        "--preprocess-mri, the raw T1w")
    g.add_argument("--mri-mask", default=None,
                   help="brain mask on the MRI grid; required unless --preprocess-mri, which "
                        "makes it")
    g.add_argument("--histo-rgb", default=None,
                   help="optional RGB histology on the histology grid, used only for QC figures "
                        "(made by --cleanslide)")
    g.add_argument("-o", "--output", required=True, metavar="OUT/PREFIX",
                   help="output prefix: files are written as OUT/PREFIX_*. A path ending in '/' "
                        "uses the histology file name as the prefix.")
    g = r.add_argument_group("section placement (what a BIDS sidecar would hold)")
    g.add_argument("--orientation", required=True, choices=sorted(ORIENTATION_PERMUTE),
                   help="cutting plane of the section")
    g.add_argument("--histo-pixel-size", required=True, type=float, nargs="+", metavar="UM",
                   help="histology pixel size in micrometres: one value, or X Y")
    g.add_argument("--rotation", type=float, default=0.0,
                   help="in-plane rotation of the histology in degrees, positive "
                        "counter-clockwise, applied before the flip (default 0)")
    g.add_argument("--flip", default="",
                   help="axes to mirror after the rotation: letters from x/y ('y' = top-bottom, "
                        "'x' = left-right); default none")

    b = sub.add_parser("bids", parents=[common, cleaning, mri],
                       help="register the sections of a BIDS dataset (BIDS App)",
                       description="Register the histology sections of a BIDS dataset.")
    b.add_argument("bids_dir", help="BIDS dataset to read")
    b.add_argument("output_dir", help="where the derivative is written")
    b.add_argument("analysis_level", choices=["participant"],
                   help="level of the analysis; only 'participant' is supported")
    b.add_argument("--participant-label", nargs="+", metavar="LABEL",
                   help="only these subjects, with or without the 'sub-' prefix; "
                        "all of them when omitted")
    b.add_argument("--sample-label", nargs="+", metavar="LABEL",
                   help="only these samples, with or without the 'sample-' prefix")
    b.add_argument("--stain-label", nargs="+", metavar="LABEL",
                   help="only these stains, with or without the 'stain-' prefix")
    b.add_argument("--limit", type=int, default=None, help="Only process the first N sections (dry-run)")
    b.add_argument("--summary", default=None,
                   help="Run summary path; defaults to <output_dir>/run_log_<timestamp>.tsv")

    m = sub.add_parser("preprocess-mri", parents=[_mri_options(with_flag=False)],
                       help="only prepare a raw T1w (brain mask, crop) for registration",
                       description="Prepare a raw T1w for registration: N4 bias correction, "
                                   "SynthSeg 2.0 brain mask, masking, crop and, for anisotropic "
                                   "voxels, isotropic resampling.")
    m.add_argument("--mri", required=True, help="raw T1w volume (.nii or .nii.gz)")
    m.add_argument("-o", "--output", required=True, metavar="OUT/PREFIX",
                   help="output prefix: writes OUT/PREFIX_T1w.nii.gz, _desc-brain_mask.nii.gz, "
                        "_T1w.json and _qc_00_mri_preproc.png. A path ending in '/' uses the "
                        "T1w file name (without _T1w) as the prefix.")
    m.add_argument("--verbose", action="store_true", help="Print each step as it starts.")
    return p


def _setup_console_logging(verbose):
    """Show the package's warnings (or, with verbose, all its messages) on the console.

    A handler left by an earlier main() call in the same process is replaced, not stacked,
    so messages are not repeated and none goes to a stream that has since been closed.
    """
    pkg_logger = logging.getLogger("histo2mri")
    for old in [h for h in pkg_logger.handlers if getattr(h, "_histo2mri_console", False)]:
        pkg_logger.removeHandler(old)
    handler = logging.StreamHandler()
    handler._histo2mri_console = True
    handler.setLevel(logging.DEBUG if verbose else logging.WARNING)
    handler.setFormatter(logging.Formatter("    %(levelname)s %(name)s: %(message)s"))
    pkg_logger.addHandler(handler)
    pkg_logger.setLevel(logging.DEBUG if verbose else logging.INFO)


def _pipeline_kwargs(args):
    """The register_section / register_files keyword arguments shared by both subcommands."""
    return dict(
        profile=args.profile,
        device=torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")),
        ransac_sample_size=args.ransac_sample_size,
        pad_multiple=args.pad_multiple, pclip=tuple(args.pclip),
        scale_max=args.scale_max, scale_step=args.scale_step,
        lam_area=args.lam_area, lam_shape=args.lam_shape, w_rigid_mode=args.w_rigid_mode,
        mri_on_histo_tile_size=args.mri_on_histo_tile_size,
        save_roi_qc=args.save_roi_qc, verbose=args.verbose,
    )


def _done_line(label, profile, info):
    return (f"{label} ... DONE (profile={profile}, n_matches={info['n_clean_matches']}, "
            f"best_scale={info['best_scale']:.3f}, elapsed={info['elapsed_sec']:.1f}s)")


def _split_output(output):
    """OUT/PREFIX -> (OUT, PREFIX); PREFIX is None when output ends in a separator."""
    out_dir, prefix = os.path.split(output)
    return out_dir or ".", prefix or None


def _check_mri_options(args):
    """The MRI-preparation settings only apply with --preprocess-mri."""
    for flag, value in (("--synthseg-model", args.synthseg_model),
                        ("--crop-margin-mm", args.crop_margin_mm)):
        if value is not None and not args.preprocess_mri:
            raise SystemExit(f"{flag} only applies with --preprocess-mri")


def _mri_kwargs(args):
    """The mriprep keyword arguments shared by the subcommands."""
    return dict(model_path=args.synthseg_model,
                crop_margin_mm=CROP_MARGIN_MM if args.crop_margin_mm is None else args.crop_margin_mm)


def run_register(args):
    """Run one section given as files; return the exit status (0 ok, 1 failed).

    With --cleanslide, --histo is the raw slide: it is cleaned first (clean.clean_file) and
    the cleaned image, mask and RGB image, written next to the outputs, are registered.
    With --preprocess-mri, --mri is the raw T1w: it is prepared first
    (mriprep.preprocess_file) and the prepared T1w and brain mask, written next to the
    outputs as <PREFIX>_T1w.nii.gz and <PREFIX>_desc-brain_mask.nii.gz, are registered to.
    """
    if len(args.histo_pixel_size) > 2:
        raise SystemExit("--histo-pixel-size takes one value, or two (X Y)")
    if args.cleanslide and (args.histo_mask or args.histo_rgb):
        raise SystemExit("--cleanslide makes the mask and RGB image from the raw --histo; "
                         "leave out --histo-mask and --histo-rgb")
    if not args.cleanslide and not args.histo_mask:
        raise SystemExit("--histo-mask is required unless --cleanslide is given")
    if args.cleanslide_background_threshold is not None and not args.cleanslide:
        raise SystemExit("--cleanslide-background-threshold only applies with --cleanslide")
    if args.preprocess_mri and args.mri_mask:
        raise SystemExit("--preprocess-mri makes the brain mask from the raw --mri; "
                         "leave out --mri-mask")
    if not args.preprocess_mri and not args.mri_mask:
        raise SystemExit("--mri-mask is required unless --preprocess-mri is given")
    _check_mri_options(args)

    out_dir, prefix = _split_output(args.output)
    section_id = prefix or _histo_stem(args.histo)
    print(f"{section_id} ... RUNNING", flush=True)
    start = time.perf_counter()
    label = section_id
    try:
        histo, histo_mask, histo_rgb, crop = args.histo, args.histo_mask, args.histo_rgb, None
        if args.cleanslide:
            cleaned = clean_file(args.histo, args.histo_pixel_size, out_dir, section_id,
                                 background_threshold=args.cleanslide_background_threshold)
            histo, histo_mask, histo_rgb = cleaned["histo_gray"], cleaned["histo_mask"], cleaned["histo_rgb"]
            crop = cleaned["crop"]
            print(f"{section_id} ... cleaned with cleanslide (QC: {cleaned['qc_stages']})", flush=True)
        mri, mri_mask = args.mri, args.mri_mask
        if args.preprocess_mri:
            prepared = preprocess_file(args.mri, out_dir, section_id, **_mri_kwargs(args))
            mri, mri_mask = prepared["mri"], prepared["mri_mask"]
            print(f"{section_id} ... prepared the MRI (QC: {prepared['qc']})", flush=True)
        info = register_files(
            histo, histo_mask, mri, mri_mask, out_dir,
            orientation=args.orientation, pixel_size_um=args.histo_pixel_size,
            rotation=args.rotation, flip=args.flip, histo_rgb=histo_rgb, crop=crop,
            section_id=section_id, **_pipeline_kwargs(args),
        )
    except Exception as e:
        print(f"{label} ... FAILED ({type(e).__name__}: {e}, "
              f"elapsed={time.perf_counter() - start:.1f}s)", flush=True)
        traceback.print_exc()
        return 1
    print(_done_line(label, args.profile, info), flush=True)
    print(f"Transform -> {info['output_npz']}")
    return 0


def _select_sections(args, histo_root=None):
    """List the sections to run: what the dataset holds, narrowed by the label options.

    Each option takes several labels, so the selection is the union over them; an option
    left out matches everything.

    Returns:
        List of dicts with the keys subject, sample and stain, each section listed once.
    Raises:
        SystemExit: If no section of the dataset matches.
    """
    selected, seen = [], set()
    for subject in args.participant_label or [None]:
        for sample in args.sample_label or [None]:
            for stain in args.stain_label or [None]:
                for section in find_sections(args.bids_dir, subject, sample, stain, histo_root):
                    if section["base"] not in seen:
                        seen.add(section["base"])
                        selected.append(section)

    if not selected:
        asked = {name: value for name, value in (
            ("participant", args.participant_label), ("sample", args.sample_label),
            ("stain", args.stain_label)) if value}
        raise SystemExit(f"No section in {args.bids_dir} matches {asked or 'the dataset'}")
    return sorted(selected, key=lambda s: s["base"])


def run_bids(args):
    """Run the pipeline on every selected section and write the derivative.

    For each section (up to --limit): resolve its BIDS files to get the section id, delete
    any previous output of that section under output_dir, and call
    pipeline.register_section, which reads the cutting plane, rotation, flip and pixel size
    from the section's sidecars. A failure in one section is reported (message and traceback
    on the console) and the loop continues.

    The run summary (--summary, default <output_dir>/run_log_<YYYYmmdd_HHMMSS>.tsv) is
    rewritten after every section, so it survives an interrupted run. It has one row per
    section with the columns subject, sample, stain, section_id, status ("ok" or "error"),
    profile, and either the values returned by register_section (output_npz,
    n_clean_matches, best_scale, elapsed_sec) or error and elapsed_sec.

    With --cleanslide, the raw sections selected by the label options are first cleaned into
    <output_dir>/cleanslide/ (clean.clean_bids), and only the sections cleaned in this run
    are registered, from there; a section whose cleaning failed gets an "error" row.

    With --preprocess-mri, the raw T1w of each subject that has a section to run is prepared
    once into <output_dir>/mri_preproc/ (mriprep.preprocess_bids) and the sections are
    registered to it; a section whose subject's MRI failed gets an "error" row.

    Returns:
        0; failed sections are recorded in the summary rather than in the exit status.
    """
    _check_mri_options(args)
    kwargs = _pipeline_kwargs(args)
    write_dataset_description(args.output_dir, __version__)
    summary_path = args.summary or os.path.join(
        args.output_dir, f"run_log_{datetime.now():%Y%m%d_%H%M%S}.tsv")

    histo_root, results = None, []
    if args.cleanslide:
        histo_root = os.path.join(args.output_dir, "cleanslide")
        cleaned = clean_bids(args.bids_dir, histo_root,
                             participant_labels=args.participant_label,
                             sample_labels=args.sample_label, stain_labels=args.stain_label,
                             background_threshold=args.cleanslide_background_threshold,
                             progress=lambda line: print(line, flush=True))
        cleaned_ok = {c["name"] for c in cleaned if c["status"] == "ok"}
        results = [{"subject": c["subject"], "sample": c["sample"], "stain": c["stain"],
                    "section_id": c["name"], "profile": args.profile, "status": "error",
                    "error": c["error"]} for c in cleaned if c["status"] != "ok"]
        sections = (_select_sections(args, histo_root) if cleaned_ok else [])
        sections = [s for s in sections if s["base"] in cleaned_ok]
    else:
        sections = _select_sections(args)
    if args.limit is not None:
        sections = sections[: args.limit]

    mri_root = None
    if args.preprocess_mri and sections:
        mri_root = os.path.join(args.output_dir, "mri_preproc")
        prepared = preprocess_bids(args.bids_dir, mri_root, [s["subject"] for s in sections],
                                   progress=lambda line: print(line, flush=True), **_mri_kwargs(args))
        failed = {p["subject"]: p["error"] for p in prepared if p["status"] != "ok"}
        results += [{"subject": s["subject"], "sample": s["sample"], "stain": s["stain"],
                     "section_id": s["base"], "profile": args.profile, "status": "error",
                     "error": failed[s["subject"]]} for s in sections if s["subject"] in failed]
        sections = [s for s in sections if s["subject"] not in failed]
    if results:
        pd.DataFrame(results).to_csv(summary_path, sep="\t", index=False, na_rep="n/a")

    total = len(sections)
    for i, section in enumerate(sections, start=1):
        entry = {k: section[k] for k in ("subject", "sample", "stain")}
        entry["profile"] = args.profile
        row_start = time.perf_counter()
        try:
            # Resolved here as well as in register_section, so that a missing or ambiguous
            # section is reported against this row rather than aborting the batch.
            paths = resolve_section(args.bids_dir, section["subject"], section["sample"],
                                    section["stain"], histo_root, mri_root)
            section_id = paths["base"]
            entry["section_id"] = section_id
            print(f"[{i}/{total}] {section_id} ... RUNNING", flush=True)

            out_dir = os.path.join(args.output_dir, paths["subject"], section_id)
            if os.path.exists(out_dir):
                shutil.rmtree(out_dir)

            if args.cleanslide:
                # Keep the cleanslide derivative intact and group all stages by section.
                os.makedirs(out_dir, exist_ok=True)
                shutil.copyfile(os.path.join(histo_root, "qc", f"{section_id}_qc.png"),
                                os.path.join(out_dir, f"{section_id}_qc_00_cleanslide_stages.png"))
            if mri_root:
                os.makedirs(out_dir, exist_ok=True)
                shutil.copyfile(os.path.join(mri_root, "qc", f"{paths['subject']}_qc_00_mri_preproc.png"),
                                os.path.join(out_dir, f"{section_id}_qc_00_mri_preproc.png"))

            info = register_section(
                args.bids_dir, section["subject"], section["sample"], out_dir,
                stain=section["stain"], histo_root=histo_root, mri_root=mri_root, **kwargs,
            )
            entry.update(status="ok", **info)
            print(f"[{i}/{total}] " + _done_line(section_id, args.profile, info), flush=True)
        except Exception as e:
            entry.update(status="error", error=f"{type(e).__name__}: {e}",
                         elapsed_sec=time.perf_counter() - row_start)
            label = entry.get("section_id") or f"{section['subject']}/{section['sample']}"
            print(f"[{i}/{total}] {label} ... FAILED "
                  f"({type(e).__name__}: {e}, elapsed={entry['elapsed_sec']:.1f}s)", flush=True)
            traceback.print_exc()
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        results.append(entry)
        # Tab-separated, the format BIDS uses for every table it defines.
        pd.DataFrame(results).to_csv(summary_path, sep="\t", index=False, na_rep="n/a")

    print(f"\nDone. Run summary -> {summary_path}")
    n_ok = sum(r["status"] == "ok" for r in results)
    print(f"{n_ok}/{len(results)} sections succeeded")
    return 0


def run_preprocess_mri(args):
    """Prepare one raw T1w (mriprep.preprocess_file); return the exit status (0 ok, 1 failed)."""
    out_dir, prefix = _split_output(args.output)
    prefix = prefix or default_prefix(args.mri)
    print(f"{prefix} ... RUNNING", flush=True)
    start = time.perf_counter()
    progress = (lambda line: print(f"    {line}", flush=True)) if args.verbose else None
    try:
        out = preprocess_file(args.mri, out_dir, prefix, progress=progress, **_mri_kwargs(args))
    except Exception as e:
        print(f"{prefix} ... FAILED ({type(e).__name__}: {e}, "
              f"elapsed={time.perf_counter() - start:.1f}s)", flush=True)
        if args.verbose:
            traceback.print_exc()
        return 1
    info = out["info"]
    print(f"{prefix} ... DONE ({'x'.join(map(str, info['final_size']))} voxels at "
          f"{'x'.join(f'{v:.4g}' for v in info['final_spacing_mm'])} mm, "
          f"mask {info['brain_mask_cm3']:.1f} cm³, elapsed={info['total_sec']:.1f}s)", flush=True)
    for key in ("mri", "mri_mask", "sidecar", "qc"):
        print(f"{key:9s}-> {out[key]}")
    return 0


def main(argv=None):
    """Parse the command line and run the chosen subcommand."""
    args = build_arg_parser().parse_args(argv)
    _setup_console_logging(args.verbose)
    run = {"register": run_register, "bids": run_bids, "preprocess-mri": run_preprocess_mri}
    sys.exit(run[args.command](args))


if __name__ == "__main__":
    main()
