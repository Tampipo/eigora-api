# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Electromagnetism router.

Mounted at /v1 (see main.py), so paths below are relative to that prefix.

POST /em/waves        — plane waves added together
POST /em/propagation  — the wave behind slits, and what it becomes far away

A field at one frequency is sent once, as a complex amplitude: the page animates
it and reads any screen position from it without asking again.
"""

import math

import numpy as np
from fastapi import APIRouter
from scipy.integrate import cumulative_trapezoid

from eigora.em import (
    Slit,
    Slits,
    angular_spectrum,
    fraunhofer,
    fresnel,
    plane_wave,
    propagate,
)
from eigora.grids import Axis, GridND

from eigora_api.schemas.em import (
    ComplexFieldSchema,
    Method,
    PatternSchema,
    PropagationRequest,
    PropagationResponse,
    WavesRequest,
    WavesResponse,
)

router = APIRouter(prefix="/em", tags=["Electromagnetism"])

OMEGA = 2 * math.pi  # wavelength 1
DISPLAY_STEP = 0.1  # enough samples to draw a wavelength
FRINGE_STEP = 0.05  # crossed waves have dark lines, half a wavelength apart at the closest


@router.post("/waves", response_model=WavesResponse)
def waves(req: WavesRequest) -> WavesResponse:
    """
    Add plane waves of the same frequency, seen in the (x, z) plane.

    The field is the component along y, which all these waves can share: their
    amplitudes then add up as numbers.
    """
    grid = GridND(
        (
            Axis(-req.half_width, req.half_width, round(2 * req.half_width / FRINGE_STEP) + 1, "x"),
            Axis(0, req.depth, round(req.depth / FRINGE_STEP) + 1, "z"),
        )
    )
    total = sum(
        wave.amplitude
        * np.exp(1j * wave.phase)
        * plane_wave(grid, OMEGA, (math.sin(wave.angle), 0, math.cos(wave.angle))).values
        for wave in req.waves
    )
    x, z = (axis.values.tolist() for axis in grid.axes)
    return WavesResponse(x=x, z=z, field=_field_schema(total))


@router.post("/propagation", response_model=PropagationResponse)
def propagation(req: PropagationRequest) -> PropagationResponse:
    """
    Send a plane wave through slits and return the field behind them.

    Lengths are in wavelengths. `method` chooses between the exact field and its
    two approximations, on the same points so that they can be compared.
    `max_angle` builds the field from part of its plane waves only.
    """
    # The slits need finer samples than the drawing: compute `finer` times more.
    columns = round(2 * req.half_width / DISPLAY_STEP)
    finer = math.ceil(DISPLAY_STEP / min(0.05, req.width / 8))
    screen = GridND.line(-req.half_width, req.half_width, columns * finer + 1, name="x")
    rows = round(req.depth / DISPLAY_STEP)
    axis = Axis(req.depth / rows, req.depth, rows, name="z")

    wave = plane_wave(screen, OMEGA)
    one = Slit(req.width)
    opening = one if req.slits == 1 else Slits(req.slits, req.width, req.spacing)
    behind = opening.transmit(wave)
    x = screen.x[::finer]

    # E(x, z) = sum of F(k sin t) exp(ik(x sin t + z cos t)) k cos t dt / 2 pi over the
    # directions t. In this sum propagation only turns phases: the light, the
    # sum of |F|^2 with the same weights, is the same at every z.
    direction = np.linspace(-1, 1, 721) * (req.max_angle or np.pi / 2)
    weight = np.cos(direction) * (direction[1] - direction[0])  # k = 2 pi
    weight[[0, -1]] /= 2
    amplitude = angular_spectrum(behind, OMEGA * np.sin(direction))
    light = np.sum(np.abs(amplitude) ** 2 * weight)

    if req.max_angle is not None:
        across = np.exp(1j * OMEGA * np.outer(x, np.sin(direction)))
        along = np.exp(1j * OMEGA * np.outer(np.cos(direction), axis.values))
        field = (across * amplitude * weight) @ along
    elif req.method is Method.fraunhofer:
        field = np.stack([fraunhofer(behind, z).values[::finer] for z in axis.values], axis=-1)
    else:
        carry = {Method.exact: propagate, Method.fresnel: fresnel}[req.method]
        field = carry(behind, axis).values[::finer]

    error = None
    if req.method is not Method.exact:
        right = np.abs(propagate(behind, axis).values[::finer]) ** 2
        gap = np.abs(np.abs(field) ** 2 - right)
        error = (gap.max(axis=0) / right.max(axis=0)).tolist()

    angle = np.linspace(-np.pi / 2, np.pi / 2, 721)
    sent, sent_by_one = (
        np.abs(angular_spectrum(source, OMEGA * np.sin(angle))) ** 2
        for source in (behind, one.transmit(wave))
    )
    centre = angle.size // 2
    return PropagationResponse(
        x=x.tolist(),
        z=axis.values.tolist(),
        field=_field_schema(field),
        pattern=PatternSchema(
            angle=angle.tolist(),
            intensity=(sent / sent[centre]).tolist(),
            envelope=(sent_by_one / sent_by_one[centre]).tolist(),
        ),
        spot=_spot(x, np.abs(field) ** 2 / light),
        error=error,
    )


def _spot(x: np.ndarray, share: np.ndarray) -> list[float | None]:
    """Width around the axis that holds 80% of the light, for each column."""
    centre = x.size // 2  # the slits are symmetric: one half is enough
    inside = 2 * cumulative_trapezoid(share[centre:], x[centre:], axis=0, initial=0)
    return [
        2 * float(np.interp(0.8, column, x[centre:])) if column[-1] >= 0.8 else None
        for column in inside.T
    ]


def _field_schema(values: np.ndarray) -> ComplexFieldSchema:
    # Three decimals are below what a colour scale can show, and compress well.
    rounded = np.round(values, 3)
    return ComplexFieldSchema(re=rounded.real.tolist(), im=rounded.imag.tolist())
