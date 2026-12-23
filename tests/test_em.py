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

    def test_the_plane_waves_of_every_direction_rebuild_the_field(self):
        exact, rebuilt = (propagation(slits=2, width=1.5, spacing=3, max_angle=m) for m in (None, np.pi / 2))
        gap = np.abs(np.array(rebuilt["field"]["re"]) - np.array(exact["field"]["re"]))
        z = np.array(exact["z"])
        # Only the evanescent waves are missing: they stay within a wavelength.
        assert gap[:, z > 2].max() < 0.01 < 0.1 < gap[:, z < 0.2].max()

    def test_a_beam_made_of_few_directions_is_wide(self):
        # A very thin slit sends all directions equally: kept up to an angle, they
        # add up to a sinc of width wavelength / sin(angle).
        width, angle = 0.1, 0.2
        data = propagation(slits=1, width=width, max_angle=angle, half_width=10)
        s = np.sin(angle)
        expected = 2 * width * s * np.abs(np.sinc(2 * s * np.array(data["x"])))
        np.testing.assert_allclose(np.sqrt(intensity(data))[:, 0], expected, atol=1.5e-3)

    def test_the_spot_holds_80_percent_of_the_light(self):
        # Far from one slit: the light between -S and S is the integral of sinc^2.
        width = 2
        data = propagation(slits=1, width=width, half_width=20, depth=40)
        s = np.linspace(0, 1, 5001)
        inside = np.cumsum(np.sinc(width * s) ** 2)
        edge = s[np.searchsorted(inside / inside[-1], 0.8)]
        assert data["spot"][-1] == pytest.approx(2 * 40 * edge / np.sqrt(1 - edge**2), rel=0.03)
        # Close to it, its shadow.
        assert data["spot"][4] == pytest.approx(0.8 * width, rel=0.15)

    def test_a_spot_wider_than_the_window_has_no_width(self):
        spot = propagation(slits=1, width=0.5, half_width=2, depth=20)["spot"]
        assert spot[0] is not None and spot[-1] is None

    def test_the_error_is_the_gap_between_the_two_screens(self):
        request = {"slits": 1, "width": 2, "half_width": 5, "depth": 10}
        exact = propagation(**request)
        assert exact["error"] is None
        for method in ("fresnel", "fraunhofer"):
            data = propagation(method=method, **request)
            light, right = intensity(data), intensity(exact)
            gap = np.abs(light - right).max(axis=0) / right.max(axis=0)
            np.testing.assert_allclose(data["error"], gap, rtol=0.01, atol=0.01)

    @pytest.mark.parametrize(
        "request_, reason",
        [
            ({"slits": 2, "width": 3, "spacing": 2}, "overlap"),
            ({"slits": 9, "width": 1, "spacing": 4, "half_width": 8}, "window"),
            ({"method": "magic"}, "fraunhofer"),
            ({"width": 0}, "greater"),
            ({"max_angle": 0.5, "method": "fresnel"}, "exact"),
            ({"max_angle": 2}, "less"),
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


class TestWaves:
    @staticmethod
    def waves(*waves, **request) -> dict:
        response = client.post("/v1/em/waves", json={"waves": list(waves), **request})
        assert response.status_code == 200, response.text
        return response.json()

    def test_one_wave_travels_along_its_direction(self):
        angle, phase = 0.5, 1.0
        data = self.waves({"angle": angle, "amplitude": 2, "phase": phase}, half_width=3, depth=5)
        x, z = np.meshgrid(data["x"], data["z"], indexing="ij")
        assert (x[0, 0], x[-1, 0], z[0, 0], z[0, -1]) == (-3, 3, 0, 5)
        turns = 2 * np.pi * (x * np.sin(angle) + z * np.cos(angle)) + phase
        np.testing.assert_allclose(data["field"]["re"], 2 * np.cos(turns), atol=1e-3)
        np.testing.assert_allclose(data["field"]["im"], 2 * np.sin(turns), atol=1e-3)

    def test_two_waves_make_fringes(self):
        # Symmetric directions: dark lines every wavelength / (2 sin angle).
        angle = np.pi / 6
        data = self.waves({"angle": angle}, {"angle": -angle}, half_width=2, depth=2)
        x = np.array(data["x"])
        np.testing.assert_allclose(intensity(data)[:, 0], 4 * np.cos(np.pi * x) ** 2, atol=5e-3)

    def test_facing_waves_leave_lines_that_are_really_dark(self):
        # The closest lines there are, half a wavelength apart.
        data = self.waves({"angle": np.pi / 2}, {"angle": -np.pi / 2}, half_width=2, depth=2)
        assert intensity(data).min() < 1e-3

    @pytest.mark.parametrize("waves", [[], [{"angle": 0}] * 9, [{"angle": 0, "amplitude": -1}]])
    def test_impossible_requests_are_refused(self, waves):
        assert client.post("/v1/em/waves", json={"waves": waves}).status_code == 422
