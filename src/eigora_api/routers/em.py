# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Electromagnetism router.

Mounted at /v1 (see main.py), so paths below are relative to that prefix.

POST /em/propagation  — the wave behind slits, and what it becomes far away

A field at one frequency is sent once, as a complex amplitude: the page animates
it and reads any screen position from it without asking again.
"""

import math

import numpy as np
from fastapi import APIRouter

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
)

router = APIRouter(prefix="/em", tags=["Electromagnetism"])

OMEGA = 2 * math.pi  # wavelength 1
DISPLAY_STEP = 0.1  # enough samples to draw a wavelength


@router.post("/propagation", response_model=PropagationResponse)
def propagation(req: PropagationRequest) -> PropagationResponse:
    """
    Send a plane wave through slits and return the field behind them.

    Lengths are in wavelengths. `method` chooses between the exact field and its
    two approximations, on the same points so that they can be compared.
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
    if req.method is Method.fraunhofer:
        field = np.stack([fraunhofer(behind, z).values for z in axis.values], axis=-1)
    else:
        field = {Method.exact: propagate, Method.fresnel: fresnel}[req.method](behind, axis).values

    angle = np.linspace(-np.pi / 2, np.pi / 2, 721)
    sent, sent_by_one = (
        np.abs(angular_spectrum(source, OMEGA * np.sin(angle))) ** 2
        for source in (behind, one.transmit(wave))
    )
    centre = angle.size // 2
    return PropagationResponse(
        x=screen.x[::finer].tolist(),
        z=axis.values.tolist(),
        field=_field_schema(field[::finer]),
        pattern=PatternSchema(
            angle=angle.tolist(),
            intensity=(sent / sent[centre]).tolist(),
            envelope=(sent_by_one / sent_by_one[centre]).tolist(),
        ),
    )


def _field_schema(values: np.ndarray) -> ComplexFieldSchema:
    # Three decimals are below what a colour scale can show, and compress well.
    rounded = np.round(values, 3)
    return ComplexFieldSchema(re=rounded.real.tolist(), im=rounded.imag.tolist())
