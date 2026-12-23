# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Tests for the electromagnetism router.

As for statistical physics, answers are checked against closed forms or limits
that the library is not asked for.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eigora_api.main import app

client = TestClient(app)


def propagation(**request) -> dict:
    response = client.post("/v1/em/propagation", json=request)
    assert response.status_code == 200, response.text
    return response.json()


def intensity(data: dict) -> np.ndarray:
    return np.array(data["field"]["re"]) ** 2 + np.array(data["field"]["im"]) ** 2


class TestPropagation:
    def test_the_map_covers_the_region_asked_for(self):
        data = propagation(half_width=6, depth=10)
        x, z = np.array(data["x"]), np.array(data["z"])
        assert (x[0], x[-1], z[-1]) == (-6, 6, 10)
        assert 0 < z[0] < 0.2
        assert intensity(data).shape == (x.size, z.size)
        # Close enough to draw a wave of wavelength 1.
        assert max(np.diff(x).max(), np.diff(z).max()) < 0.11

    def test_far_from_a_slit_the_wave_spreads_as_a_cylinder(self):
        # On the axis, amplitude width / sqrt(wavelength z).
        data = propagation(slits=1, width=1, half_width=4, depth=40)
        centre = len(data["x"]) // 2
        assert intensity(data)[centre, -1] == pytest.approx(1 / 40, rel=0.02)

    def test_the_pattern_is_the_one_of_a_grating(self):
        n, width, spacing = 4, 0.8, 2.5
        pattern = propagation(slits=n, width=width, spacing=spacing)["pattern"]
        s = np.sin(pattern["angle"])
        one_slit = np.sinc(width * s) ** 2
        with np.errstate(invalid="ignore"):
            grating = (np.sin(n * np.pi * spacing * s) / (n * np.sin(np.pi * spacing * s))) ** 2
        np.testing.assert_allclose(pattern["envelope"], one_slit, atol=5e-3)
        np.testing.assert_allclose(pattern["intensity"], one_slit * np.nan_to_num(grating, nan=1), atol=5e-3)

    def test_the_approximations_become_right_far_away(self):
        request = {"slits": 1, "width": 1.5, "half_width": 3, "depth": 40}
        exact = intensity(propagation(**request))
        near, far = 5, -1  # 0.6 and 40 wavelengths
        for method, wrong_near in (("fresnel", 0.1), ("fraunhofer", 1.0)):
            approximate = intensity(propagation(method=method, **request))
            error = np.abs(approximate - exact).max(axis=0) / exact.max(axis=0)
            assert error[far] < 0.05
            assert error[near] > wrong_near

    def test_one_slit_does_not_need_a_spacing(self):
        narrow, wide = (propagation(slits=1, width=3, spacing=s) for s in (0.5, 5))
        assert narrow["field"] == wide["field"]

    @pytest.mark.parametrize(
        "request_, reason",
        [
            ({"slits": 2, "width": 3, "spacing": 2}, "overlap"),
            ({"slits": 9, "width": 1, "spacing": 4, "half_width": 8}, "window"),
            ({"method": "magic"}, "fraunhofer"),
            ({"width": 0}, "greater"),
        ],
    )
    def test_impossible_requests_are_refused(self, request_, reason):
        response = client.post("/v1/em/propagation", json=request_)
        assert response.status_code == 422
        assert reason in response.text

    def test_the_answer_travels_compressed(self):
        response = client.post("/v1/em/propagation", json={})
        assert response.headers["content-encoding"] == "gzip"
        assert int(response.headers["content-length"]) < len(response.content) / 3
