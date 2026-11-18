"""Vehicle classes and stochastic vehicle sampling for bridge traffic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import truncnorm

KN = 1000.0


@dataclass(frozen=True)
class VehicleClass:
    """Parameters shared by one vehicle class.

    ``W_min`` and ``W_max`` are gross vehicle weights in kN. Axle locations
    are longitudinal offsets from the leading axle in metres, and
    ``axle_frac`` partitions the gross weight among those axles. Speeds and
    IDM parameters use SI units: m/s, m/s², and seconds.
    """

    name: str
    n_axle: int
    W_min: float
    W_max: float
    axle_spacing: tuple[float, ...]
    axle_frac: tuple[float, ...]
    is_heavy: bool
    speed_profile: str
    a_max: float
    b_comf: float
    T_gap: float
    s0: float
    overhang: float = 2.0

    @property
    def length(self) -> float:
        """Effective vehicle length in metres."""

        return self.axle_spacing[-1] + self.overhang


VEHICLE_LIBRARY: dict[str, VehicleClass] = {
    "car": VehicleClass(
        "car",
        2,
        12.0,
        25.0,
        (0.0, 2.7),
        (0.5, 0.5),
        False,
        "car",
        1.5,
        2.0,
        1.1,
        2.0,
    ),
    "van": VehicleClass(
        "van",
        2,
        25.0,
        60.0,
        (0.0, 3.2),
        (0.4, 0.6),
        False,
        "car",
        1.2,
        1.8,
        1.3,
        2.5,
    ),
    "truck2": VehicleClass(
        "truck2",
        2,
        80.0,
        180.0,
        (0.0, 4.2),
        (0.35, 0.65),
        True,
        "truck",
        0.9,
        1.5,
        1.5,
        3.0,
    ),
    "truck3": VehicleClass(
        "truck3",
        3,
        150.0,
        260.0,
        (0.0, 4.0, 5.3),
        (0.25, 0.375, 0.375),
        True,
        "truck",
        0.8,
        1.4,
        1.6,
        3.0,
    ),
    "semi5": VehicleClass(
        "semi5",
        5,
        250.0,
        440.0,
        (0.0, 3.6, 9.0, 10.3, 11.6),
        (0.15, 0.25, 0.2, 0.2, 0.2),
        True,
        "truck",
        0.7,
        1.3,
        1.7,
        3.5,
    ),
}

LIGHT_CLASSES = ("car", "van")
HEAVY_CLASSES = ("truck2", "truck3", "semi5")
LIGHT_SUB = (0.7, 0.3)
HEAVY_SUB = (0.5, 0.3, 0.2)

# Mean, standard deviation, lower bound, and upper bound, all in m/s.
SPEED_TN = {
    "car": (30.0, 3.0, 20.0, 38.0),
    "truck": (23.0, 2.0, 15.0, 30.0),
}


@dataclass
class SampledVehicle:
    """A realized vehicle used by the microscopic traffic simulator.

    The gross weight ``W`` and entries of ``axle_load`` are forces in N;
    ``v0`` is the desired speed in m/s; ``track`` and geometric fields are in
    metres. ``axle_offset`` and ``axle_load`` each have shape ``(n_axle,)``.
    """

    cls: str
    is_heavy: bool
    W: float
    v0: float
    track: float
    axle_offset: np.ndarray
    axle_load: np.ndarray
    length: float
    a_max: float
    b_comf: float
    T_gap: float
    s0: float


def _truncnorm(rng: np.random.Generator, mu, sigma, lo, hi) -> float:
    a, b = ((lo - mu) / sigma, (hi - mu) / sigma)
    return float(
        truncnorm.rvs(a, b, loc=mu, scale=sigma, random_state=rng)
    )


def sample_class(
    rng: np.random.Generator,
    p_heavy: float = 0.15,
    heavy_sub: tuple[float, ...] | None = None,
) -> str:
    """Draw a vehicle-class name from the light/heavy mixture.

    Args:
        rng: NumPy random-number generator controlling the draw.
        p_heavy: Probability of drawing from the heavy-vehicle classes.
        heavy_sub: Optional categorical probabilities for ``HEAVY_CLASSES``.

    Returns:
        A key in ``VEHICLE_LIBRARY``.
    """

    hs = HEAVY_SUB if heavy_sub is None else heavy_sub
    if rng.random() < p_heavy:
        return HEAVY_CLASSES[int(rng.choice(len(HEAVY_CLASSES), p=hs))]
    return LIGHT_CLASSES[int(rng.choice(len(LIGHT_CLASSES), p=LIGHT_SUB))]


def sample_vehicle(
    rng: np.random.Generator,
    p_heavy: float = 0.15,
    track_range: tuple[float, float] = (1.8, 2.0),
    heavy_sub: tuple[float, ...] | None = None,
    speed_scale: float = 1.0,
) -> SampledVehicle:
    """Sample one vehicle with SI-valued dynamics and axle forces.

    Gross weight is sampled uniformly within its class interval and converted
    from kN to N. Desired speed follows the class-specific truncated normal;
    ``speed_scale`` multiplies all four distribution parameters. Track width
    is sampled uniformly from ``track_range`` in metres.
    """

    cls = sample_class(rng, p_heavy, heavy_sub)
    vc = VEHICLE_LIBRARY[cls]
    W = float(rng.uniform(vc.W_min, vc.W_max)) * KN
    mu, sig, lo, hi = SPEED_TN[vc.speed_profile]
    v0 = _truncnorm(
        rng,
        mu * speed_scale,
        sig * speed_scale,
        lo * speed_scale,
        hi * speed_scale,
    )
    g = float(rng.uniform(*track_range))
    axle_offset = np.asarray(vc.axle_spacing, dtype=np.float64)
    axle_load = np.asarray(vc.axle_frac, dtype=np.float64) * W
    return SampledVehicle(
        cls=cls,
        is_heavy=vc.is_heavy,
        W=W,
        v0=v0,
        track=g,
        axle_offset=axle_offset,
        axle_load=axle_load,
        length=vc.length,
        a_max=vc.a_max,
        b_comf=vc.b_comf,
        T_gap=vc.T_gap,
        s0=vc.s0,
    )


__all__ = [
    "VehicleClass",
    "VEHICLE_LIBRARY",
    "LIGHT_CLASSES",
    "HEAVY_CLASSES",
    "SPEED_TN",
    "SampledVehicle",
    "sample_class",
    "sample_vehicle",
]
