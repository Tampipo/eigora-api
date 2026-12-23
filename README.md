<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="Eigora" src="assets/logo-light.svg" width="240">
  </picture>
</p>

# eigora-api

FastAPI backend for the [Eigora](https://eigora.tampipo.fr) platform. Exposes physics simulations from `eigora` (and future modules) as an HTTP/WebSocket API.

Live at: **https://api.eigora.tampipo.fr**  
Interactive docs: **https://api.eigora.tampipo.fr/docs**

---

## Structure

```
src/eigora_api/
  main.py              # FastAPI app, CORS, lifespan
  routers/
    qm.py              # /v1/qm/eigenstates, /v1/qm/separable-state,
                       # /v1/qm/single-atom-state (POST), /v1/qm/evolve (WebSocket)
    em.py              # /v1/em/waves, /v1/em/propagation, /v1/em/polarisation,
                       # /v1/em/radiation, /v1/em/loop, /v1/em/array, /v1/em/crystal
  schemas/
    qm.py, em.py       # Pydantic request/response models
  utils/
    potentials.py      # Maps PotentialSchema → eigora.qm Potential objects
```

---

## Running locally

```bash
git clone https://github.com/Tampipo/eigora-api
cd eigora-api
pip install -e ".[dev]"
uvicorn eigora_api.main:app --reload --port 8000
```

CORS is configured via the `ALLOWED_ORIGINS` environment variable (comma-separated). Defaults to `http://localhost:3000` for local development.

```bash
ALLOWED_ORIGINS=http://localhost:3000,https://eigora.tampipo.fr uvicorn eigora_api.main:app
```

---

## Running with Docker

```bash
docker build -t eigora-api .
docker run -p 8000:8000 -e ALLOWED_ORIGINS=http://localhost:3000 eigora-api
```

---

## API reference

### `POST /v1/qm/eigenstates`

Solves the time-independent Schrödinger equation and returns eigenstates.

**Request:**

```json
{
  "grid": { "x_min": -8, "x_max": 8, "n_points": 512 },
  "potential": {
    "type": "harmonic",
    "params": { "omega": 1.0, "x0": 0.0 }
  },
  "n_states": 5
}
```

**Potential types (Option A):** `free`, `harmonic`, `infinite_well`, `finite_well`, `barrier`, `step`, `double_well`

**Custom potential (Option B):** pass `type: "custom"` and a `values` array of length `n_points` :

```json
{
  "potential": {
    "type": "custom",
    "values": [0.0, 0.1, 0.5, ...]
  }
}
```

**Response:**

```json
{
  "x": [...],
  "potential": [...],
  "energies": [0.5, 1.5, 2.5, 3.5, 4.5],
  "wavefunctions": [[...], [...], ...],
  "n_states": 5
}
```

---

### `POST /v1/qm/separable-state`

Returns one eigenstate of a system that separates along x and y — a particle in
a well in both directions, a 2D trap, or any pair of 1D potentials. Each axis is
solved analytically when its potential has a known solution (`harmonic`,
`infinite_well`) and numerically otherwise.

**Request:**

```json
{
  "grid": { "x_min": 0, "x_max": 6, "y_min": 0, "y_max": 3, "nx": 128, "ny": 128 },
  "potential_x": { "type": "infinite_well", "params": { "width": 6.0, "x0": 3.0 } },
  "potential_y": { "type": "infinite_well", "params": { "width": 3.0, "x0": 1.5 } },
  "n1": 2,
  "n2": 3,
  "n_states": 20
}
```

`n1` and `n2` are **positions in the ascending list of states**, 0 being the
ground state — not the physical quantum numbers, which differ per potential (a
box starts at n=1, an oscillator at n=0) and come back in `label`.

**Response:** the state as its two 1D factors, so the payload grows like
`nx + ny` rather than `nx * ny`. Rebuild the field with an outer product:
`psi[i][j] = psi_x[i] * psi_y[j]`.

```json
{
  "x": [...], "y": [...],
  "psi_x": [...], "psi_y": [...],
  "potential_x": [...], "potential_y": [...],
  "energy": 10.0067, "energy_x": 1.2337, "energy_y": 8.773,
  "label": [3, 4],
  "quantum_numbers": ["n_1", "n_2"],
  "degeneracy": 1,
  "is_exact": true
}
```

---

### `POST /v1/em/waves`

Adds plane waves of wavelength 1 in the (x, z) plane. The angle is taken from
the z axis, in radians.

```json
{
  "waves": [{ "angle": 0.5 }, { "angle": -0.5, "amplitude": 0.8, "phase": 3.14 }],
  "half_width": 5, "depth": 10
}
```

**Response:** `x`, `z` and `field`, as below.

---

### `POST /v1/em/propagation`

Sends a plane wave through identical slits and returns the field behind them, on
|x| <= `half_width` and 0 < z <= `depth`. Lengths are in wavelengths and c = 1.

**Request** (these are the defaults):

```json
{
  "slits": 2, "width": 1, "spacing": 4,
  "method": "exact",
  "half_width": 8, "depth": 16
}
```

`method` is `exact`, `fresnel` or `fraunhofer`: the same points, so that the
approximations can be compared with the exact field. An optional `max_angle` (in
radians) builds the exact field from only the plane waves closer to the z axis
than this angle.

**Response:** one complex amplitude, not a series of frames. The field at time t
is `re * cos(omega t) + im * sin(omega t)` with omega = 2 pi, the time-averaged
intensity is proportional to `re^2 + im^2`, and what a screen at any z shows is
one column of the map.

```json
{
  "x": [...], "z": [...],
  "field": { "re": [[...]], "im": [[...]] },
  "pattern": { "angle": [...], "intensity": [...], "envelope": [...] },
  "spot": [...],
  "error": null
}
```

`field` has one row per x and one column per z. `pattern` is the light sent far
away in each direction (radians from the z axis), 1 being straight ahead;
`envelope` is what a single slit would send. It depends neither on `method` nor
on `max_angle`. `spot` gives, for each z, the width around the axis that holds
80% of the light, or null when it is wider than the window. `error` gives, for
each z, how far an approximation is from the exact field: the largest gap in
intensity, divided by the brightest point (null for `exact`).

---

### `POST /v1/em/polarisation`

Light travelling along z, through polarisers and birefringent plates. Angles go
from x towards y, in radians. `delay` is the phase lag of E_y for the light, and
of the slow axis for a plate (a quarter wave by default).

```json
{
  "light": { "x": 1, "y": 0, "delay": 0 },
  "elements": [
    { "kind": "plate", "angle": -0.785, "delay": 1.571 },
    { "kind": "polariser", "angle": 0 }
  ]
}
```

**Response:** `stages`, the incoming light then the light behind each element.
Each has its complex components `x` and `y`, its `intensity`, and the parts of
it that are `left` and `right` circular. Left is counterclockwise for who
receives the light.

---

### `POST /v1/em/radiation`

Vector potential and fields around a wire along x that carries the same current
everywhere, or around a dipole when `length` is 0. Lengths are in wavelengths.

```json
{ "length": 1.0, "half_width": 2.5, "depth": 8 }
```

**Response:** complex maps on `x` and `z` of `potential` (ω A_x), `electric_x`,
`electric_z` and `magnetic` (B_y), and `gap`, how far the field is from the one
of a plane wave. `ahead` gives the amplitude of E and B on the z axis, down to
0.02 wavelength from the source. `pattern` gives the light sent far away in each
direction, `exact` and for a single `dipole`. The unit is such that |E| = 1 / r
far away on the z axis.

---

### `POST /v1/em/loop`

A rectangle in the (x, z) plane, near the same dipole, centred on `x`, `z`.

```json
{ "x": 0.5, "z": 1.2, "width": 0.7, "height": 0.4 }
```

**Response:** the complex `flux` of B through it, and the circulations around it
of A (`potential`, equal to the flux) and of E (`electric`, iω times the flux).
Each one is integrated on its own. The loop must stay 0.1 wavelength away from
the plane z = 0.

---

### `POST /v1/em/array`

Identical antennas in a row along x, pointing along y. Each one is late by
`phase_step` radians on the previous one. Lengths are in wavelengths.

```json
{ "antennas": 8, "spacing": 0.5, "phase_step": 1.571, "half_width": 6, "depth": 16 }
```

**Response:** the `positions` of the antennas, the complex map `field` (E_y) on `x`
and `z`, and `pattern`, the light sent far away in each direction, 1 when all the
antennas are in phase. The unit is such that one antenna sends |E| = 1 / r.

`POST /v1/em/array/waves` takes the same antennas and a point `x`, `z`. It returns
`waves`, the complex field that each antenna sends there.

`POST /v1/em/array/plane` takes the same antennas and a distance `z`. It returns the
`amplitude` of the field on that plane for each `angle` from the centre, times the
distance to the centre: far away, it is the square root of the pattern times the
number of antennas.

---

### `POST /v1/em/crystal`

A square of `side` × `side` cells in the (x, z) plane, of side `spacing`, lit by a
plane wave at an angle `incidence` from z. `centred` adds an atom in the middle of
each cell. Each atom only feels the incoming wave.

```json
{ "side": 5, "spacing": 1.2, "centred": false, "incidence": -0.43, "half_width": 15, "half_depth": 15 }
```

**Response:** the `positions` of the atoms, and the complex map `field` of the
scattered light (E_y), without the incoming wave.

`POST /v1/em/crystal/waves` takes the same crystal and a `direction`. It returns
`waves`, what each atom sends far away in that direction.

`POST /v1/em/crystal/structure` takes `side`, `centred` and an `extent`. It returns
the `intensity` for every **q** = **k**_d − **k**_i with components `q`, in units of
2π/a. It is 1 on the spots of the reciprocal lattice, whatever the wavelength.

---

### `WS /v1/qm/evolve`

Streams wavepacket time evolution frames.

**Protocol:**

1. Client connects to `ws://host/v1/qm/evolve`
2. Client sends `EvolveRequest` as JSON
3. Server sends `{ "type": "metadata", "x": [...], "potential": [...], ... }`
4. Server streams `{ "type": "frame", "frame": i, "t": 0.1, "probability_density": [...], "norm": 1.0 }`
5. Server sends `{ "type": "done" }`

**Request:**

```json
{
  "grid": { "x_min": -20, "x_max": 20, "n_points": 512 },
  "potential": { "type": "barrier", "params": { "height": 2.0, "width": 2.0 } },
  "wavepacket": { "x0": -8.0, "k0": 1.5, "sigma": 1.5 },
  "t_max": 10.0,
  "dt": 0.005,
  "n_frames": 80
}
```

**Example (Python):**

```python
import asyncio, websockets, json

async def test():
    async with websockets.connect("wss://api.eigora.tampipo.fr/v1/qm/evolve") as ws:
        await ws.send(json.dumps({
            "grid": {"x_min": -20, "x_max": 20, "n_points": 512},
            "potential": {"type": "barrier", "params": {"height": 2.0, "width": 2.0}},
            "wavepacket": {"x0": -8.0, "k0": 1.5, "sigma": 1.5},
            "t_max": 10.0, "dt": 0.005, "n_frames": 60,
        }))
        async for msg in ws:
            data = json.loads(msg)
            print(data["type"], data.get("t", ""))
            if data["type"] == "done":
                break

asyncio.run(test())
```

---

## Limits

| Parameter | Min | Max |
|---|---|---|
| `n_points` | 64 | 2048 |
| `n_states` | 1 | 20 |
| `n_frames` | 10 | 200 |
| `t_max` | — | 50.0 |
| `dt` | — | 0.1 |

---

## Exporting the OpenAPI schema

```bash
pip install pyyaml
python scripts/export_openapi.py
```

Outputs `openapi.yaml` at the project root, consumed by `orval` in the frontend to generate TypeScript clients.

---

## Running tests

```bash
pytest
```

---

## Deployment

The API is containerised and deployed on a k3s cluster via ArgoCD. The CI pipeline (GitHub Actions) builds and pushes a multi-arch Docker image to GHCR on every push to `main`. ArgoCD Image Updater automatically bumps the image tag in the gitops repo and triggers a rollout.

```
push to main → CI → ghcr.io/tampipo/eigora-api:x.y.z → ArgoCD → k3s
```

---

## Dependencies

- `fastapi >= 0.115`
- `uvicorn >= 0.30`
- `websockets >= 13.0`
- `eigora`
- `eigora`
