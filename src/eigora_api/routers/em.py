# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Electromagnetism router.

Mounted at /v1 (see main.py), so paths below are relative to that prefix.

POST /em/waves        — plane waves added together
POST /em/propagation  — the wave behind slits, and what it becomes far away
POST /em/polarisation — light through polarisers and birefringent plates
POST /em/radiation    — potential and fields of a wire or a dipole
POST /em/loop         — flux of B and circulations of A and E around a loop

A field at one frequency is sent once, as a complex amplitude: the page animates
it and reads any screen position from it without asking again.
"""

import math

import numpy as np
from fastapi import APIRouter
from scipy.integrate import cumulative_trapezoid

from eigora.em import (
    Currents,
    Polariser,
    Slit,
    Slits,
    WavePlate,
    angular_spectrum,
    fraunhofer,
    fresnel,
    plane_wave,
    propagate,
)
from eigora.grids import Axis, GridND

from eigora_api.schemas.em import (
    ComplexFieldSchema,
    ComplexSchema,
    ElementKind,
    LoopRequest,
    LoopResponse,
    Method,
    PatternSchema,
    PolarisationRequest,
    PolarisationResponse,
    PropagationRequest,
    PropagationResponse,
    RadiationPatternSchema,
    RadiationProfileSchema,
    RadiationRequest,
    RadiationResponse,
    StageSchema,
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


@router.post("/polarisation", response_model=PolarisationResponse)
def polarisation(req: PolarisationRequest) -> PolarisationResponse:
    """
    Follow the polarisation of a plane wave through polarisers and plates.

    One stage per gap between elements. The phase gained along the way is left
    out: at a distance z behind an element, multiply by exp(ikz).
    """
    spot = GridND.line(0, 1, 2, name="x")  # the wave is the same everywhere on its plane
    light = req.light
    wave = plane_wave(spot, OMEGA, polarisation=(light.x, light.y * np.exp(1j * light.delay), 0))
    stages = [_stage(wave.values[:2, 0])]
    for element in req.elements:
        if element.kind is ElementKind.polariser:
            wave = Polariser(element.angle).transmit(wave)
        else:
            wave = WavePlate(element.delay, element.angle).transmit(wave)
        stages.append(_stage(wave.values[:2, 0]))
    return PolarisationResponse(stages=stages)


def _stage(field: np.ndarray) -> StageSchema:
    x, y = field
    return StageSchema(
        x=_complex(x),
        y=_complex(y),
        intensity=abs(x) ** 2 + abs(y) ** 2,
        # Projections on the circular unit vectors (1, i) and (1, -i), over sqrt 2.
        left=abs(x - 1j * y) ** 2 / 2,
        right=abs(x + 1j * y) ** 2 / 2,
    )


@router.post("/radiation", response_model=RadiationResponse)
def radiation(req: RadiationRequest) -> RadiationResponse:
    """
    Potential and fields around a source, near and far.

    One complex map each: the page animates them and reads them at any point.
    """
    source = _wire(req.length)
    region = GridND(
        (
            Axis(-req.half_width, req.half_width, round(2 * req.half_width / DISPLAY_STEP) + 1, "x"),
            Axis(0, req.depth, round(req.depth / DISPLAY_STEP) + 1, "z"),
        )
    )
    electric, magnetic = (np.nan_to_num(field.values) for field in source.fields(region))
    potential = np.nan_to_num(source.potential(region).values)

    # Unit vector away from the source, and what a plane wave going that way would have.
    x, z = region.coordinates()
    r = np.hypot(x, z)
    with np.errstate(divide="ignore", invalid="ignore"):
        plane = magnetic[1] * np.stack([z, -x]) / r
        away = np.linalg.norm(electric[[0, 2]] - plane, axis=0)
        gap = np.nan_to_num(away / np.linalg.norm(electric, axis=0))

    r = np.geomspace(0.02, req.depth, 80)
    ahead = [np.linalg.norm(field, axis=0) for field in source.fields_at(0, 0, r)]

    angle = np.linspace(-np.pi / 2, np.pi / 2, 361)
    directions = np.stack([np.sin(angle), 0 * angle, np.cos(angle)])
    exact, dipole = (
        np.sum(np.abs(s.far_field(directions)) ** 2, axis=0)
        for s in (source, source.dipole_approximation())
    )
    return RadiationResponse(
        x=region.axis("x").values.tolist(),
        z=region.axis("z").values.tolist(),
        potential=_field_schema(OMEGA * potential[0]),
        electric_x=_field_schema(electric[0]),
        electric_z=_field_schema(electric[2]),
        magnetic=_field_schema(magnetic[1]),
        gap=np.round(gap, 4).tolist(),
        ahead=RadiationProfileSchema(
            r=r.tolist(), electric=ahead[0].tolist(), magnetic=ahead[1].tolist()
        ),
        pattern=RadiationPatternSchema(
            angle=angle.tolist(), exact=exact.tolist(), dipole=dipole.tolist()
        ),
    )


@router.post("/loop", response_model=LoopResponse)
def loop(req: LoopRequest) -> LoopResponse:
    """
    Follow A and E around a rectangle, and add up B inside it.

    curl A = B and curl E = -dB/dt make the three results the same number, up to a
    factor i omega. Each one is computed on its own.
    """
    source = _wire(0)
    # Gauss points: the fields are smooth away from the source.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    half_x, half_z = req.height / 2, req.width / 2
    x, z = req.x + half_x * nodes, req.z + half_z * nodes

    def around(field) -> complex:
        bottom, top = (field(req.x + side * half_x, 0, z)[2] for side in (-1, 1))
        left, right = (field(x, 0, req.z + side * half_z)[0] for side in (-1, 1))
        return half_z * weights @ (bottom - top) + half_x * weights @ (right - left)

    inside = source.fields_at(x[:, None], 0, z)[1][1]
    return LoopResponse(
        flux=_complex(half_x * half_z * weights @ inside @ weights),
        potential=_complex(around(source.potential_at)),
        electric=_complex(around(lambda *r: source.fields_at(*r)[0])),
    )


def _wire(length: float) -> Currents:
    """Same current all along x, such that |E| = 1 / r far away on the z axis."""
    # Twice as fine as the maps: closer to the wire than that, its elements would show.
    n = max(1, math.ceil(20 * length))
    x = length * ((np.arange(n) + 0.5) / n - 0.5)
    each = 4 * math.pi / OMEGA / n
    return Currents(np.outer(x, [1, 0, 0]), np.tile([each, 0, 0], (n, 1)), OMEGA)


def _complex(value: complex) -> ComplexSchema:
    return ComplexSchema(re=value.real, im=value.imag)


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
