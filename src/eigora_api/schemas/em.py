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


__all__ = [
    "ComplexFieldSchema",
    "Method",
    "PatternSchema",
    "PropagationRequest",
    "PropagationResponse",
    "WaveSchema",
    "WavesRequest",
    "WavesResponse",
]
