"""Regression tests for the standalone orientation and the sheet's MRI slice cuts."""
import matplotlib.pyplot as plt
import numpy as np
import pytest

from histo2mri import qc
from histo2mri.pipeline import _save_target_histo_on_sheet


def test_standalone_histo_has_first_row_at_top(tmp_path):
    hist = np.zeros((8, 8), np.float32)
    hist[:4] = 1
    _save_target_histo_on_sheet("sec", tmp_path, hist, np.ones_like(hist, dtype=bool))
    image = plt.imread(tmp_path / "sec_histo_in_mri_space.png")
    h, w = image.shape[:2]
    assert image[h // 4, w // 2, 0] > 0.99
    assert image[3 * h // 4, w // 2, 0] < 0.01


def test_sheet_panels_show_only_intersections(monkeypatch, tmp_path):
    # A sparse sloping quad with z = x. The central z slice intersects just
    # one column, and the x view reverses z. No node lies on any central cut.
    vol = np.arange(9 * 7 * 6).reshape(9, 7, 6)
    xyz = np.array([[[1, 1, 1], [3, 1, 3]], [[1, 5, 1], [3, 5, 3]]])
    valid = np.ones((2, 2), bool)
    size = np.array(vol.shape[::-1])
    figures = []
    monkeypatch.setattr(qc, "_show", lambda: figures.append(plt.gcf()))
    qc.plot_histology_in_mri_space(
        xyz / (size - 1), valid, np.ones_like(valid), vol, size, max_points=1,
        save_file=tmp_path / "sec_qc_07_sheet_in_mri_volume.png",
    )
    cloud, x, y, z = figures[0].axes
    assert cloud.name == "3d" and cloud.collections
    expected = np.zeros_like(vol, dtype=bool)
    for i in range(1, 4):
        expected[i, 1:6, i] = True
    for ax, take in ((x, lambda a: np.rot90(a[:, :, 2], k=-1)),
                     (y, lambda a: a[:, 3, :]), (z, lambda a: a[2, :, :])):
        assert not ax.collections
        mri, overlay = ax.images
        np.testing.assert_array_equal(mri.get_array(), take(vol))
        np.testing.assert_array_equal(overlay.get_array()[..., 3] > 0, take(expected))


def test_sheet_does_not_fill_invalid_regions():
    valid = np.array([[True, False, True], [True, False, True]])
    xyz = np.array([[0, 0, 1], [4, 0, 1], [0, 1, 1], [4, 1, 1]])
    rgb = np.tile([1., 0., 0.], (4, 1))
    overlay = qc._rasterize_sheet(xyz, rgb, valid, (3, 2, 5))
    assert np.count_nonzero(overlay[..., 3]) == 4
    np.testing.assert_array_equal(overlay[1, 0, 0], [255, 0, 0, 255])


def test_roi_support_with_collinear_matches(tmp_path):
    matches = [{"hist_center_yx": (2, i), "mri_center_zyx": (1, 2, i)} for i in range(3)]
    img = np.zeros((5, 5))
    path = tmp_path / "sec_qc_04_roi_support.png"
    with qc.figures_hidden():
        qc.plot_roi_support(matches, img, img, 0, 0, save_file=path)
    assert path.is_file()


def test_preprocessed_panels_match_selected_slice_and_mask(monkeypatch, tmp_path):
    import SimpleITK as sitk

    hist = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    vol = np.arange(36, dtype=np.float32).reshape(3, 3, 4)
    tissue = (hist > 3).astype(np.uint8)
    brain = (vol % 2).astype(np.uint8)
    figures = []
    monkeypatch.setattr(qc, "_show", lambda: figures.append(plt.gcf()))
    qc.plot_preprocessed_inputs(
        *map(sitk.GetImageFromArray, (hist, tissue, vol, brain)), z_center=1,
        save_file=tmp_path / "sec_qc_01_preprocessed_inputs.png",
    )
    expected = (hist[0], tissue[0], vol[1] * brain[1], brain[1])
    for ax, data in zip(figures[0].axes, expected, strict=True):
        assert ax.images[0].origin == "upper"
        np.testing.assert_array_equal(ax.images[0].get_array(), data)


@pytest.mark.parametrize("shape, expected", [
    ((9655, 10788), 1600), ((1931, 2158), 320), ((500, 384), 64),
    ((500, 383), 63), ((31, 72), 5), ((2, 1), 1),
])
def test_auto_checker_tile_size(shape, expected):
    assert qc.auto_checker_tile_size(shape) == expected


@pytest.mark.parametrize("tile, expected", [(None, 5), (17, 17)])
def test_mri_on_histology_figures_share_tile(monkeypatch, tmp_path, tile, expected):
    import SimpleITK as sitk
    from histo2mri import pipeline

    hist = np.zeros((1, 31, 72), np.float32)
    tiles = []

    def resample(**kwargs):
        tiles.append(kwargs["tile_size"])
        return hist[0], hist[0] > 0, None, None, None

    monkeypatch.setattr(pipeline, "mri_on_histology_space", resample)
    monkeypatch.setattr(pipeline, "plot_mri_on_histology_rgb",
                        lambda *args, tile, **kwargs: tiles.append(tile))
    pipeline._save_mri_on_histo_space(
        "sec", tmp_path, tile_size=tile, verbose=False, Ih_hr=sitk.GetImageFromArray(hist),
        Ih_rgb_hr=sitk.GetImageFromArray(np.repeat(hist[..., None], 3, axis=-1), isVector=True),
        Mh_hr=None, proc_Ih=None, scaled_proc_Ih=None, A_hr_to_proc=None, oy_h=0, ox_h=0,
        xyz_norm_final=None, xy_map_sym=None, valid_display=None, mri_on_final_sheet=None,
        slab_Im=None, device="cpu",
    )
    assert tiles == [expected, expected]
