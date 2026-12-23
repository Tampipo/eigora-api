# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Tests for the electromagnetism router.

As for statistical physics, answers are checked against closed forms or limits
that the library is not asked for.
"""

import math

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


class TestPolarisation:
    @staticmethod
    def stages(elements=(), **light) -> list[dict]:
        request = {"light": light, "elements": list(elements)}
        response = client.post("/v1/em/polarisation", json=request)
        assert response.status_code == 200, response.text
        return response.json()["stages"]

    def test_the_first_stage_is_the_incoming_light(self):
        (light,) = self.stages(x=0.6, y=0.8, delay=math.pi / 2)
        assert light["x"] == pytest.approx({"re": 0.6, "im": 0})
        assert light["y"] == pytest.approx({"re": 0, "im": 0.8})
        assert light["intensity"] == pytest.approx(1)
        # Parts along the circular vectors (1, i) and (1, -i), over sqrt 2.
        assert light["left"] == pytest.approx((0.6 + 0.8) ** 2 / 2)
        assert light["right"] == pytest.approx((0.6 - 0.8) ** 2 / 2)

    def test_a_third_polariser_lets_light_through_two_crossed_ones(self):
        polarisers = [{"kind": "polariser", "angle": a * math.pi / 180} for a in (0, 45, 90)]
        assert [s["intensity"] for s in self.stages(polarisers, x=1, y=0)] == pytest.approx(
            [1, 1, 0.5, 0.25]
        )

    def test_a_quarter_wave_plate_makes_circular_light(self):
        plate = {"kind": "plate", "angle": -math.pi / 4, "delay": math.pi / 2}
        behind = self.stages([plate], x=1, y=0)[-1]
        assert (behind["left"], behind["right"]) == pytest.approx((1, 0))

    @pytest.mark.parametrize(
        "elements",
        [[{"kind": "mirror", "angle": 0}], [{"kind": "polariser", "angle": 0}] * 7],
        ids=["unknown element", "too many"],
    )
    def test_impossible_requests_are_refused(self, elements):
        request = {"light": {"x": 1, "y": 0}, "elements": elements}
        assert client.post("/v1/em/polarisation", json=request).status_code == 422


def values(field: dict) -> np.ndarray:
    return np.array(field["re"]) + 1j * np.array(field["im"])


class TestRadiation:
    @staticmethod
    def source(**request) -> dict:
        response = client.post("/v1/em/radiation", json=request)
        assert response.status_code == 200, response.text
        return response.json()

    def test_far_from_a_dipole_the_wave_is_exp_ikr_over_r(self):
        data = self.source(half_width=2, depth=12)
        middle, last = len(data["x"]) // 2, -1
        assert (data["x"][middle], data["z"][last]) == (0, 12)
        for field in ("electric_x", "magnetic"):
            assert abs(values(data[field])[middle, last]) == pytest.approx(1 / 12, abs=2e-3)
        assert abs(values(data["electric_z"])[middle, last]) < 2e-3

    def test_the_gap_says_how_far_the_wave_is_from_a_plane_one(self):
        # Straight ahead of a dipole, with u = 1 / kr: u^2 / |1 + iu - u^2|.
        data = self.source(half_width=2, depth=4)
        u = 1 / (2 * np.pi * np.array(data["z"]))
        gap = np.array(data["gap"])[len(data["x"]) // 2]
        np.testing.assert_allclose(gap[1:], (u**2 / np.abs(1 + 1j * u - u**2))[1:], atol=2e-3)

    def test_straight_ahead_the_fields_leave_the_1_over_r_law_close_to_a_dipole(self):
        # With u = 1 / kr: E is |1 + iu - u^2| / r, up to 1 / r^3, and B |1 + iu| / r.
        data = self.source(half_width=2, depth=4)["ahead"]
        r = np.array(data["r"])
        assert (r[0], r[-1]) == pytest.approx((0.02, 4))
        u = 1 / (2 * np.pi * r)
        np.testing.assert_allclose(data["electric"], np.abs(1 + 1j * u - u**2) / r, rtol=1e-3)
        np.testing.assert_allclose(data["magnetic"], np.abs(1 + 1j * u) / r, rtol=1e-3)

    def test_the_pattern_of_a_short_wire_is_the_one_of_a_dipole(self):
        data = self.source(length=0.01, half_width=2, depth=4)["pattern"]
        dipole = np.cos(data["angle"]) ** 2
        np.testing.assert_allclose(data["dipole"], dipole, atol=1e-9)
        np.testing.assert_allclose(data["exact"], dipole, atol=1e-3)

    def test_a_wire_of_one_wavelength_sends_nothing_along_itself(self):
        # sinc of its projected length, squared, times the dipole.
        data = self.source(length=1, half_width=2, depth=4)["pattern"]
        angle = np.array(data["angle"])
        expected = (np.sinc(np.sin(angle)) * np.cos(angle)) ** 2
        np.testing.assert_allclose(data["exact"], expected, atol=2e-3)


class TestLoop:
    LOOP = {"x": 0.5, "z": 1.2, "width": 0.7, "height": 0.4}

    def test_one_loop_ties_the_three_fields_together(self):
        response = client.post("/v1/em/loop", json=self.LOOP).json()
        flux, potential, electric = (
            complex(response[key]["re"], response[key]["im"])
            for key in ("flux", "potential", "electric")
        )
        assert abs(flux) > 0.05
        assert potential == pytest.approx(flux, abs=1e-6)  # B = curl A
        assert electric == pytest.approx(2j * np.pi * flux, abs=1e-5)  # curl E = -dB/dt

    def test_a_loop_cannot_reach_the_source(self):
        loop = {**self.LOOP, "x": 0, "z": 0.3}
        assert client.post("/v1/em/loop", json=loop).status_code == 422



def post(path: str, **request) -> dict:
    response = client.post(f"/v1/em/{path}", json=request)
    assert response.status_code == 200, response.text
    return response.json()


def numbers(waves: list[dict]) -> np.ndarray:
    return np.array([complex(w["re"], w["im"]) for w in waves])


class TestArray:
    ARRAY = {"antennas": 5, "spacing": 0.6, "phase_step": 1.2}

    def test_the_pattern_is_the_interference_of_n_waves(self):
        pattern = post("array", **self.ARRAY)["pattern"]
        angle = np.array(pattern["angle"])
        assert (angle[0], angle[-1]) == pytest.approx((-np.pi / 2, np.pi / 2))
        half = np.pi * 0.6 * np.sin(angle) - 0.6
        expected = (np.sin(5 * half) / (5 * np.sin(half))) ** 2
        np.testing.assert_allclose(pattern["intensity"], expected, atol=1e-6)

    def test_the_wave_goes_towards_the_antennas_that_are_late(self):
        delay = 2 * np.pi * 0.5 * np.sin(np.radians(30))
        pattern = post("array", antennas=8, spacing=0.5, phase_step=delay)["pattern"]
        best = np.argmax(pattern["intensity"])
        assert np.degrees(pattern["angle"][best]) == pytest.approx(30, abs=0.5)

    def test_an_antenna_alone_sends_exp_ikr_over_r(self):
        data = post("array", antennas=1, half_width=2, depth=12)
        assert data["positions"] == [0]
        assert abs(values(data["field"])[len(data["x"]) // 2, -1]) == pytest.approx(1 / 12, abs=2e-3)

    def test_the_waves_at_a_point_add_up_to_the_field_there(self):
        data = post("array", **self.ARRAY, half_width=4, depth=8)
        i, j = np.argmin(np.abs(np.array(data["x"]) - 1.5)), -1
        waves = numbers(post("array/waves", **self.ARRAY, x=data["x"][i], z=data["z"][j])["waves"])
        assert waves.sum() == pytest.approx(values(data["field"])[i, j], abs=1e-3)
        distance = np.hypot(data["x"][i] - np.array(data["positions"]), data["z"][j])
        np.testing.assert_allclose(np.abs(waves), 1 / distance, rtol=2e-3)

    def test_on_a_plane_the_amplitude_is_the_one_of_the_waves_that_reach_it(self):
        data = post("array/plane", **self.ARRAY, z=3)
        i = 150
        angle = data["angle"][i]
        point = {"x": 3 * math.tan(angle), "z": 3}
        waves = numbers(post("array/waves", **self.ARRAY, **point)["waves"])
        r = 3 / math.cos(angle)  # without the 1 / r that any wave loses
        assert data["amplitude"][i] == pytest.approx(r * abs(waves.sum()))

    def test_a_plane_far_away_shows_the_pattern(self):
        plane = post("array/plane", **self.ARRAY, z=1000)
        pattern = post("array", **self.ARRAY)["pattern"]
        far = 5 * np.sqrt(np.interp(plane["angle"], pattern["angle"], pattern["intensity"]))
        np.testing.assert_allclose(plane["amplitude"], far, atol=0.02)
        assert np.ptp(plane["angle"]) == pytest.approx(np.pi, abs=0.02)

    @pytest.mark.parametrize(
        "request_",
        [{"antennas": 0}, {"antennas": 12, "spacing": 1.0, "half_width": 4}],
        ids=["no antenna", "wider than the window"],
    )
    def test_impossible_requests_are_refused(self, request_):
        assert client.post("/v1/em/array", json=request_).status_code == 422


class TestCrystal:
    CRYSTAL = {"side": 4, "spacing": 1.25}
    BRAGG = math.asin(1 / (2 * 1.25))  # on the planes x = constant

    def test_the_spots_are_on_the_reciprocal_lattice(self):
        data = post("crystal/structure", side=4, extent=2)
        q, intensity = np.array(data["q"]), np.array(data["intensity"])
        with np.errstate(invalid="ignore"):
            line = np.abs(np.sin(4 * np.pi * q) / (4 * np.sin(np.pi * q)))
        line[np.abs(q - np.round(q)) < 1e-9] = 1
        np.testing.assert_allclose(intensity, np.outer(line, line) ** 2, atol=1e-3)
        assert np.isclose(q, 1).any()

    def test_an_atom_at_the_centre_of_the_cells_puts_out_every_other_spot(self):
        data = post("crystal/structure", side=4, centred=True, extent=2)
        at = {round(q, 6): i for i, q in enumerate(data["q"])}
        spot = lambda m, n: data["intensity"][at[m]][at[n]]
        assert [spot(0, 0), spot(1, 0), spot(1, 1), spot(2, 0)] == pytest.approx([1, 0, 1, 1])

    def test_all_the_atoms_are_in_phase_where_bragg_says(self):
        angles = {"incidence": -self.BRAGG, "direction": self.BRAGG}
        waves = numbers(post("crystal/waves", **self.CRYSTAL, **angles)["waves"])
        np.testing.assert_allclose(np.abs(waves), np.ones(16))
        assert abs(waves.sum()) == pytest.approx(16)

    @pytest.mark.parametrize("centred", [False, True])
    def test_the_waves_agree_with_the_map_of_spots(self, centred):
        # 1.25 (sin d - sin i, cos d - cos i) is q in units of 2 pi / a.
        incidence, direction = -0.3, 0.9
        q = 1.25 * np.array(
            [math.sin(direction) - math.sin(incidence), math.cos(direction) - math.cos(incidence)]
        )
        crystal = {**self.CRYSTAL, "centred": centred}
        waves = numbers(
            post("crystal/waves", **crystal, incidence=incidence, direction=direction)["waves"]
        )
        spots = post("crystal/structure", side=4, centred=centred, extent=3)
        i, j = (np.argmin(np.abs(np.array(spots["q"]) - v)) for v in q)
        assert np.abs(waves.mean()) ** 2 == pytest.approx(spots["intensity"][i][j], abs=0.05)

    def test_the_map_is_the_sum_of_the_waves_of_the_atoms(self):
        data = post("crystal", side=2, spacing=1.5, incidence=0.4, half_width=12, half_depth=9)
        x, z = np.array(data["x"]), np.array(data["z"])
        assert (x[0], x[-1], z[0], z[-1]) == (-12, 12, -9, 9)
        atoms = np.array([(p["x"], p["z"]) for p in data["positions"]])
        assert sorted(map(tuple, atoms)) == [(-0.75, -0.75), (-0.75, 0.75), (0.75, -0.75), (0.75, 0.75)]
        i, j = np.argmin(np.abs(x - 9)), np.argmin(np.abs(z - 6))
        r = np.hypot(x[i] - atoms[:, 0], z[j] - atoms[:, 1])
        lit = np.exp(2j * np.pi * atoms @ [math.sin(0.4), math.cos(0.4)])
        expected = np.sum(lit * np.exp(2j * np.pi * r) / r)
        assert values(data["field"])[i, j] == pytest.approx(expected, abs=0.02 * abs(expected) + 2e-3)

    def test_a_crystal_too_large_for_the_window_is_refused(self):
        request = {"side": 8, "spacing": 2, "half_width": 5}
        assert client.post("/v1/em/crystal", json=request).status_code == 422
