# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Pydantic schemas for the electromagnetism router.

Units follow the library: c = 1, and the wavelength is 1, so every length is a
number of wavelengths.
"""

import math
from enum import Enum

from pydantic import BaseModel, Field, model_validator


class Method(str, Enum):
    exact = "exact"
    fresnel = "fresnel"
    fraunhofer = "fraunhofer"


class PropagationRequest(BaseModel):
    """
    A plane wave through identical slits, and the region behind them:
    |x| <= half_width across, 0 < z <= depth along the way.
    """

    slits: int = Field(default=2, ge=1, le=20)
    width: float = Field(default=1.0, ge=0.1, le=20, description="of each slit")
    spacing: float = Field(
        default=4.0, gt=0, le=20, description="centre to centre, unused for one slit"
    )
    method: Method = Method.exact
    max_angle: float | None = Field(
        default=None,
        gt=0,
        le=math.pi / 2,
        description="keep only the plane waves closer to the z axis than this, in radians",
    )
    half_width: float = Field(default=8.0, ge=2, le=20)
    depth: float = Field(default=16.0, ge=2, le=40)

    @model_validator(mode="after")
    def check_max_angle(self) -> "PropagationRequest":
        if self.max_angle is not None and self.method is not Method.exact:
            raise ValueError("max_angle needs the exact method")
        return self

    @model_validator(mode="after")
    def check_slits(self) -> "PropagationRequest":
        if self.slits == 1:
            return self
        if self.spacing < self.width:
            raise ValueError("the slits overlap: spacing must be at least width")
        if (self.slits - 1) * self.spacing + self.width > 2 * self.half_width:
            raise ValueError("the slits do not fit in the window: increase half_width")
        return self


class ComplexFieldSchema(BaseModel):
    """
    Complex amplitude E, one row per x and one column per z.

    The field at time t is re cos(omega t) + im sin(omega t), with omega = 2 pi.
    """

    re: list[list[float]]
    im: list[list[float]]


class PatternSchema(BaseModel):
    """
    Light sent far away in each direction, 1 being the straight-ahead value.

    `envelope` is what a single one of the slits would send.
    """

    angle: list[float] = Field(description="from the z axis, in radians")
    intensity: list[float]
    envelope: list[float]


class PropagationResponse(BaseModel):
    x: list[float]
    z: list[float]
    field: ComplexFieldSchema
    pattern: PatternSchema
    spot: list[float | None] = Field(
        description="for each z, width around the axis that holds 80% of the light, "
        "null when it is wider than the window"
    )
    error: list[float] | None = Field(
        description="for each z, largest gap in intensity with the exact field, "
        "as a fraction of its brightest point; null for the exact method"
    )


class WaveSchema(BaseModel):
    """One plane wave: amplitude * exp(i(k.r + phase))."""

    angle: float = Field(ge=-math.pi, le=math.pi, description="from the z axis, in radians")
    amplitude: float = Field(default=1.0, ge=0, le=10)
    phase: float = Field(default=0.0, description="at the origin, in radians")


class WavesRequest(BaseModel):
    """Plane waves of wavelength 1 added on |x| <= half_width, 0 <= z <= depth."""

    waves: list[WaveSchema] = Field(min_length=1, max_length=8)
    half_width: float = Field(default=5.0, ge=1, le=20)
    depth: float = Field(default=10.0, ge=1, le=40)


class WavesResponse(BaseModel):
    x: list[float]
    z: list[float]
    field: ComplexFieldSchema


class ComplexSchema(BaseModel):
    """The oscillation re cos(omega t) + im sin(omega t)."""

    re: float
    im: float


class LightSchema(BaseModel):
    """Light travelling along z: E_x = x and E_y = y exp(i delay)."""

    x: float = Field(default=1.0, ge=0, le=1)
    y: float = Field(default=0.0, ge=0, le=1)
    delay: float = Field(default=0.0, description="of E_y after E_x, in radians")


class ElementKind(str, Enum):
    polariser = "polariser"
    plate = "plate"


class ElementSchema(BaseModel):
    """A polariser, or a birefringent plate."""

    kind: ElementKind
    angle: float = Field(
        description="of the polariser's axis or the plate's fast axis, from x towards y, in radians"
    )
    delay: float = Field(
        default=math.pi / 2,
        description="plates only: phase lag of the slow axis, in radians",
    )


class PolarisationRequest(BaseModel):
    """Light through elements placed one after the other."""

    light: LightSchema = LightSchema()
    elements: list[ElementSchema] = Field(default=[], max_length=6)


class StageSchema(BaseModel):
    """The light between two elements."""

    x: ComplexSchema
    y: ComplexSchema
    intensity: float = Field(description="|E_x|^2 + |E_y|^2")
    left: float = Field(
        description="intensity of its left circular part, counterclockwise for who receives it"
    )
    right: float


class PolarisationResponse(BaseModel):
    stages: list[StageSchema] = Field(
        description="the incoming light, then the light behind each element"
    )


class RadiationRequest(BaseModel):
    """
    A wire along x with the same current everywhere, or a dipole when `length` is 0.

    It is centred on the origin and seen in the half plane z >= 0. The field is
    exp(ikr) / r far away on the z axis, whatever the length.
    """

    length: float = Field(default=0.0, ge=0, le=3, description="in wavelengths")
    half_width: float = Field(default=5.0, ge=1, le=10)
    depth: float = Field(default=8.0, ge=1, le=16)


class RadiationPatternSchema(BaseModel):
    """Light sent in each direction, 1 being the most a dipole sends."""

    angle: list[float] = Field(description="from the z axis, in radians")
    exact: list[float]
    dipole: list[float] = Field(description="the same source taken as a single dipole")


class RadiationProfileSchema(BaseModel):
    """Amplitude of both fields on the z axis, closer to the source than the maps go."""

    r: list[float]
    electric: list[float]
    magnetic: list[float]


class RadiationResponse(BaseModel):
    """
    The fields in the plane that contains the wire, where A and E have no y
    component and B has no other. They are infinite on the wire, and 0 here.
    """

    x: list[float]
    z: list[float]
    potential: ComplexFieldSchema = Field(description="omega A_x, of the same size as E far away")
    electric_x: ComplexFieldSchema
    electric_z: ComplexFieldSchema
    magnetic: ComplexFieldSchema = Field(description="B_y")
    gap: list[list[float]] = Field(
        description="part of E that a plane wave moving away from the source, with the same B, "
        "would not have: |E - B x u| / |E|"
    )
    ahead: RadiationProfileSchema
    pattern: RadiationPatternSchema


class LoopRequest(BaseModel):
    """A rectangle in the (x, z) plane, near a dipole along x at the origin."""

    x: float = Field(ge=-10, le=10, description="of its centre, in wavelengths")
    z: float = Field(gt=0, le=20)
    width: float = Field(gt=0, le=4, description="along z")
    height: float = Field(gt=0, le=4, description="along x")

    @model_validator(mode="after")
    def clear_of_the_source(self) -> "LoopRequest":
        if self.z - self.width / 2 < 0.1:
            raise ValueError("the loop must stay at 0.1 wavelength or more from the plane z = 0")
        return self


class LoopResponse(BaseModel):
    """Counterclockwise around the loop for who has z on the right and x upwards."""

    flux: ComplexSchema = Field(description="of B through the loop, towards y")
    potential: ComplexSchema = Field(description="circulation of A")
    electric: ComplexSchema = Field(description="circulation of E")


__all__ = [
    "ComplexFieldSchema",
    "Method",
    "PatternSchema",
    "PropagationRequest",
    "PropagationResponse",
    "WaveSchema",
    "WavesRequest",
    "WavesResponse",
    "ComplexSchema",
    "LightSchema",
    "ElementKind",
    "ElementSchema",
    "PolarisationRequest",
    "StageSchema",
    "PolarisationResponse",
    "RadiationRequest",
    "RadiationPatternSchema",
    "RadiationProfileSchema",
    "RadiationResponse",
    "LoopRequest",
    "LoopResponse",
]
