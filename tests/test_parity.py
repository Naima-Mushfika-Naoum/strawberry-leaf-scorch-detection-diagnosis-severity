"""The package must give the same numbers as the published notebook."""
import numpy as np
import pytest

from leafscorch import Config
from leafscorch import symptoms as S
from leafscorch.preprocessing import enhance, extract_foreground

from . import notebook_reference as nb
from .synthetic import make_leaf

CASES = [(s, n, b) for s in range(6) for n, b in [(0, 0.0), (15, 0.1), (60, 0.4), (150, 0.75)]]


def notebook_measure(img):
    """The diseased-leaf branch of the notebook's evaluation loop (cell 21)."""
    foreground, fg_mask = nb.extract_foreground(img)
    pre = nb.preprocess_shiny(foreground)
    peak = nb.calculate_green_peak(pre)
    gmask = nb.threshold_green(foreground, peak)
    _, non_green = nb.separate_regions(foreground, gmask)
    pg, png, _, _ = nb.calculate_area_percentages(gmask, non_green, fg_mask)
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    density = nb.calculate_spot_density(nb.segment_spots(hsv), hsv)
    tex = nb.analyze_texture(cv2.cvtColor(non_green, cv2.COLOR_BGR2GRAY))
    return peak, pg, png, density, nb.classify_plant_stress(pg), nb.classify_plant_health(png), tex


@pytest.mark.parametrize("seed,n_spots,brown", CASES)
def test_handcrafted_matches_notebook(seed, n_spots, brown):
    img = make_leaf(seed, n_spots, brown)
    peak, pg, png, density, stress, health, tex = notebook_measure(img)
    r = S.measure(img, Config())
    assert r.green_peak == peak
    assert r.pct_green == pytest.approx(pg)
    assert r.pct_non_green == pytest.approx(png)
    assert r.density == pytest.approx(density)
    stress_map = {"Low": "Low stress", "Medium": "Medium stress", "High": "High stress"}
    assert r.greenness == stress_map[stress]
    assert r.infection == health
    assert list(r.glcm.keys()) == list(tex.keys())
    np.testing.assert_allclose(list(r.glcm.values()), list(tex.values()), rtol=1e-6)


@pytest.mark.parametrize("peak", range(0, 90))
def test_lower_green_bound_matches_notebook(peak):
    assert S.lower_green_bound(peak) == nb.set_lower_green(peak)


@pytest.mark.parametrize("d", np.linspace(0, 0.4, 81))
def test_density_label_matches_notebook(d):
    expected = "Low" if d < 0.022 else ("Moderate" if d < 0.17 else "High")
    assert S.density_label(d) == expected


def test_preprocessing_matches_notebook():
    img = make_leaf(3, 40, 0.3)
    fg, m = extract_foreground(img)
    fg2, m2 = nb.extract_foreground(img)
    assert np.array_equal(fg, fg2) and np.array_equal(m, m2)
    assert np.array_equal(enhance(fg), nb.preprocess_shiny(fg))
