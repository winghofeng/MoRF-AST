"""Microscopic multi-lane traffic simulation for bridge load generation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid import PlateParams, lane_centerlines
from .vehicles import SampledVehicle, sample_vehicle


@dataclass
class SimConfig:
    """Traffic-arrival, car-following, and lane-change parameters.

    Lengths are in metres, time variables are in seconds, speeds are in m/s,
    accelerations are in m/s², and ``Q_per_lane`` is vehicles per hour. The
    seeded NumPy generator controls arrivals, vehicle properties, lateral
    wander, and lane-change durations.
    """

    n_lane: int = 4
    b_lane: float = 3.5
    b_sh: float = 0.75
    buffer_len: float = 200.0
    exit_margin: float = 5.0
    track_range: tuple[float, float] = (1.8, 2.0)
    dt: float = 0.1
    delta: float = 4.0
    gap_eps: float = 0.1
    gap_min: float = 0.3
    Q_per_lane: tuple[float, ...] = (800.0, 800.0, 800.0, 800.0)
    h_min: float = 0.6
    gamma_k: float = 2.0
    p_heavy: float | tuple[float, ...] = 0.15
    heavy_sub: tuple[float, ...] | None = None
    speed_scale: float = 1.0
    mobil_interval: float = 0.5
    politeness: float = 0.3
    b_safe: float = 4.0
    da_th: float = 0.15
    da_bias: float = 0.2
    T_lc: tuple[float, float] = (3.0, 5.0)
    sigma_e: float = 0.15
    e_clip: float = 0.35
    sigma_ou: float = 0.08
    tau_ou: float = 3.0
    ou_clip: float = 0.3
    seed: int = 0


@dataclass
class ThetaTr:
    """Traffic-domain variables retained with every response snapshot."""

    Q_per_lane: tuple[float, ...]
    p_heavy: float | tuple[float, ...]
    seed: int


@dataclass
class TrafficSnapshot:
    """Wheel loads present on the bridge at one simulation time.

    ``wheel_x`` and ``wheel_y`` are metre coordinates, ``wheel_P`` contains
    wheel forces in N, and ``vehicle_id`` identifies the parent vehicle. Each
    array has shape ``(n_wheels,)`` and includes only wheels whose longitudinal
    position lies in the closed deck interval ``[0, L]``.
    """

    t: float
    wheel_x: np.ndarray
    wheel_y: np.ndarray
    wheel_P: np.ndarray
    vehicle_id: np.ndarray
    theta_tr: ThetaTr
    veh_records: list = field(default_factory=list)

    @property
    def n_wheels(self) -> int:
        """Number of wheel forces in the snapshot."""

        return int(self.wheel_x.size)

    @property
    def total_force(self) -> float:
        """Sum of on-deck wheel forces in N."""

        return float(self.wheel_P.sum())


_FLOAT_FIELDS = (
    "x",
    "v",
    "v0",
    "amax",
    "bcomf",
    "T",
    "s0",
    "length",
    "e0",
    "ou",
    "y_center",
    "lc_from",
    "lc_to",
    "lc_t0",
    "lc_T",
)
_INT_FIELDS = ("lane", "gid")
_BOOL_FIELDS = ("lc_active",)


class TrafficSimulator:
    """Simulate stochastic IDM/MOBIL traffic across a bridge deck.

    Vehicles enter upstream at ``x = -buffer_len`` and are retained until the
    rear passes ``x = L + exit_margin``. Longitudinal motion follows the
    Intelligent Driver Model (IDM), lane changes use the MOBIL incentive and
    safety rules, and lateral wander follows a clipped Ornstein--Uhlenbeck
    process. All state is advanced in fixed increments ``cfg.dt``.
    """

    def __init__(
        self,
        params: PlateParams,
        cfg: SimConfig | None = None,
    ):
        """Initialize an empty, deterministically seeded traffic stream."""

        self.params = params
        self.L = params.L
        self.B = params.B
        self.cfg = cfg or SimConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.lane_y = lane_centerlines(
            self.cfg.n_lane,
            self.cfg.b_lane,
            self.cfg.b_sh,
        )

        for name in _FLOAT_FIELDS:
            setattr(self, name, np.zeros(0, dtype=np.float64))
        for name in _INT_FIELDS:
            setattr(self, name, np.zeros(0, dtype=np.int64))
        for name in _BOOL_FIELDS:
            setattr(self, name, np.zeros(0, dtype=bool))

        self.sv: list[SampledVehicle] = []
        self.t = 0.0
        self._gid = 0
        self.next_arrival = np.array(
            [self._draw_headway(lane) for lane in range(self.cfg.n_lane)],
            dtype=np.float64,
        )
        self._last_mobil = -1000000000.0
        self.lc_events: list[dict] = []
        self.ondeck_history: list[tuple[float, int]] = []

    @property
    def n(self) -> int:
        """Number of vehicles currently retained by the simulator."""

        return self.x.size

    @property
    def theta_tr(self) -> ThetaTr:
        """Return the traffic-domain variables associated with this run."""

        return ThetaTr(
            tuple(self.cfg.Q_per_lane),
            self.cfg.p_heavy,
            self.cfg.seed,
        )

    def _p_heavy_lane(self, lane: int) -> float:
        probability = self.cfg.p_heavy
        if isinstance(probability, (tuple, list, np.ndarray)):
            return float(probability[lane])
        return float(probability)

    def _idm_accel(self, v, v0, amax, bcomf, T, s0, gap, dv):
        desired_gap = s0 + np.maximum(
            0.0,
            v * T + v * dv / (2.0 * np.sqrt(amax * bcomf)),
        )
        effective_gap = np.maximum(gap, self.cfg.gap_eps)
        free_road = 1.0 - (v / v0) ** self.cfg.delta
        return amax * (free_road - (desired_gap / effective_gap) ** 2)

    def _accel_all(self) -> np.ndarray:
        n_vehicles = self.n
        gap = np.full(n_vehicles, np.inf)
        relative_speed = np.zeros(n_vehicles)
        lane = self.lane

        for lane_index in range(self.cfg.n_lane):
            indices = np.where(lane == lane_index)[0]
            if indices.size < 2:
                continue
            order = indices[np.argsort(self.x[indices])]
            follower, leader = (order[:-1], order[1:])
            gap[follower] = (
                self.x[leader] - self.x[follower] - self.length[leader]
            )
            relative_speed[follower] = self.v[follower] - self.v[leader]

        return self._idm_accel(
            self.v,
            self.v0,
            self.amax,
            self.bcomf,
            self.T,
            self.s0,
            gap,
            relative_speed,
        )

    def _idm_pair(self, vehicle: int, leader: int | None) -> float:
        if leader is None:
            gap, relative_speed = (np.inf, 0.0)
        else:
            gap = (
                self.x[leader]
                - self.x[vehicle]
                - self.length[leader]
            )
            relative_speed = self.v[vehicle] - self.v[leader]
        return float(
            self._idm_accel(
                self.v[vehicle],
                self.v0[vehicle],
                self.amax[vehicle],
                self.bcomf[vehicle],
                self.T[vehicle],
                self.s0[vehicle],
                gap,
                relative_speed,
            )
        )

    def _draw_headway(self, lane: int) -> float:
        flow = self.cfg.Q_per_lane[lane]
        mean_gamma = max(3600.0 / flow - self.cfg.h_min, 0.001)
        theta = mean_gamma / self.cfg.gamma_k
        return self.cfg.h_min + float(
            self.rng.gamma(self.cfg.gamma_k, theta)
        )

    def _spawn(self) -> None:
        cfg = self.cfg
        for lane in range(cfg.n_lane):
            if self.t < self.next_arrival[lane]:
                continue

            vehicle = sample_vehicle(
                self.rng,
                self._p_heavy_lane(lane),
                cfg.track_range,
                heavy_sub=cfg.heavy_sub,
                speed_scale=cfg.speed_scale,
            )
            x0 = -cfg.buffer_len
            indices = np.where(self.lane == lane)[0]
            if indices.size:
                rear = indices[np.argmin(self.x[indices])]
                gap = self.x[rear] - x0 - self.length[rear]
                required_gap = vehicle.s0 + vehicle.v0 * vehicle.T_gap
                if gap < required_gap:
                    continue
                entry_speed = min(vehicle.v0, float(self.v[rear]))
            else:
                entry_speed = vehicle.v0

            lateral_offset = float(
                np.clip(
                    self.rng.normal(0.0, cfg.sigma_e),
                    -cfg.e_clip,
                    cfg.e_clip,
                )
            )
            self._append(
                vehicle,
                x0,
                entry_speed,
                lane,
                lateral_offset,
            )
            self.next_arrival[lane] = self.t + self._draw_headway(lane)

    def _append(
        self,
        vehicle: SampledVehicle,
        x0,
        entry_speed,
        lane,
        lateral_offset,
    ) -> None:
        floats = {
            "x": x0,
            "v": entry_speed,
            "v0": vehicle.v0,
            "amax": vehicle.a_max,
            "bcomf": vehicle.b_comf,
            "T": vehicle.T_gap,
            "s0": vehicle.s0,
            "length": vehicle.length,
            "e0": lateral_offset,
            "ou": 0.0,
            "y_center": float(self.lane_y[lane]),
            "lc_from": 0.0,
            "lc_to": 0.0,
            "lc_t0": 0.0,
            "lc_T": 1.0,
        }
        for name, value in floats.items():
            setattr(
                self,
                name,
                np.append(getattr(self, name), float(value)),
            )

        self.lane = np.append(self.lane, np.int64(lane))
        self.gid = np.append(self.gid, np.int64(self._gid))
        self.lc_active = np.append(self.lc_active, False)
        self.sv.append(vehicle)
        self._gid += 1

    def _compact(self, keep: np.ndarray) -> None:
        for name in _FLOAT_FIELDS + _INT_FIELDS + _BOOL_FIELDS:
            setattr(self, name, getattr(self, name)[keep])
        self.sv = [vehicle for vehicle, retain in zip(self.sv, keep) if retain]

    def _lane_orders(self) -> dict[int, np.ndarray]:
        orders = {}
        for lane in range(self.cfg.n_lane):
            indices = np.where(self.lane == lane)[0]
            if indices.size:
                orders[lane] = indices[np.argsort(self.x[indices])]
            else:
                orders[lane] = indices
        return orders

    @staticmethod
    def _neighbors_for_query(
        order: np.ndarray,
        positions: np.ndarray,
        query_position: float,
    ) -> tuple[int | None, int | None]:
        position = int(np.searchsorted(positions, query_position))
        leader = int(order[position]) if position < order.size else None
        follower = int(order[position - 1]) if position - 1 >= 0 else None
        return (leader, follower)

    def _mobil(self) -> None:
        cfg = self.cfg
        if self.n == 0:
            return

        acceleration = self._accel_all()
        orders = self._lane_orders()
        candidates = []

        for vehicle in range(self.n):
            current_lane = int(self.lane[vehicle])
            current_order = orders[current_lane]
            rank = int(np.where(current_order == vehicle)[0][0])
            current_leader = (
                int(current_order[rank + 1])
                if rank + 1 < current_order.size
                else None
            )
            current_follower = (
                int(current_order[rank - 1]) if rank - 1 >= 0 else None
            )
            acceleration_vehicle = acceleration[vehicle]
            acceleration_old = (
                acceleration[current_follower]
                if current_follower is not None
                else 0.0
            )
            acceleration_old_new = (
                self._idm_pair(current_follower, current_leader)
                if current_follower is not None
                else 0.0
            )

            for target_lane in (current_lane - 1, current_lane + 1):
                if target_lane < 0 or target_lane >= cfg.n_lane:
                    continue

                target_order = orders[target_lane]
                target_leader, target_follower = self._neighbors_for_query(
                    target_order,
                    self.x[target_order],
                    self.x[vehicle],
                )
                if (
                    target_leader is not None
                    and self.x[target_leader]
                    - self.x[vehicle]
                    - self.length[target_leader]
                    < self.s0[vehicle]
                ):
                    continue
                if (
                    target_follower is not None
                    and self.x[vehicle]
                    - self.x[target_follower]
                    - self.length[vehicle]
                    < self.s0[target_follower]
                ):
                    continue

                acceleration_vehicle_new = self._idm_pair(
                    vehicle,
                    target_leader,
                )
                if target_follower is not None:
                    acceleration_new = acceleration[target_follower]
                    acceleration_new_after = self._idm_pair(
                        target_follower,
                        vehicle,
                    )
                    if acceleration_new_after < -cfg.b_safe:
                        continue
                else:
                    acceleration_new = acceleration_new_after = 0.0

                bias = (
                    -cfg.da_bias if target_lane < current_lane else cfg.da_bias
                )
                incentive = (
                    acceleration_vehicle_new
                    - acceleration_vehicle
                    + cfg.politeness
                    * (
                        acceleration_new_after
                        - acceleration_new
                        + (acceleration_old_new - acceleration_old)
                    )
                )
                if incentive > cfg.da_th + bias:
                    candidates.append((incentive, vehicle, target_lane))

        moved: set[int] = set()
        for _, vehicle, target_lane in sorted(
            candidates,
            key=lambda candidate: -candidate[0],
        ):
            if vehicle in moved or self.lane[vehicle] == target_lane:
                continue

            indices = np.where(self.lane == target_lane)[0]
            if indices.size:
                order = indices[np.argsort(self.x[indices])]
                target_leader, target_follower = self._neighbors_for_query(
                    order,
                    self.x[order],
                    self.x[vehicle],
                )
                if (
                    target_leader is not None
                    and self.x[target_leader]
                    - self.x[vehicle]
                    - self.length[target_leader]
                    < self.s0[vehicle]
                ):
                    continue
                if (
                    target_follower is not None
                    and self.x[vehicle]
                    - self.x[target_follower]
                    - self.length[vehicle]
                    < self.s0[target_follower]
                ):
                    continue
                acceleration_new_after = (
                    self._idm_pair(target_follower, vehicle)
                    if target_follower is not None
                    else 0.0
                )
            else:
                acceleration_new_after = 0.0

            self._start_lane_change(vehicle, target_lane)
            self.lc_events.append(
                {
                    "t": self.t,
                    "gid": int(self.gid[vehicle]),
                    "frm": int(self.lane[vehicle]),
                    "to": target_lane,
                    "a_n_new": acceleration_new_after,
                }
            )
            self.lane[vehicle] = target_lane
            moved.add(vehicle)

    def _start_lane_change(self, vehicle: int, target_lane: int) -> None:
        self.lc_active[vehicle] = True
        self.lc_from[vehicle] = self.y_center[vehicle]
        self.lc_to[vehicle] = float(self.lane_y[target_lane])
        self.lc_t0[vehicle] = self.t
        self.lc_T[vehicle] = float(self.rng.uniform(*self.cfg.T_lc))

    def _update_lateral(self) -> None:
        cfg = self.cfg
        if self.n == 0:
            return

        rho = np.exp(-cfg.dt / cfg.tau_ou)
        noise = (
            cfg.sigma_ou
            * np.sqrt(1.0 - rho**2)
            * self.rng.standard_normal(self.n)
        )
        self.ou = np.clip(
            self.ou * rho + noise,
            -cfg.ou_clip,
            cfg.ou_clip,
        )

        active = self.lc_active
        if active.any():
            tau = np.clip(
                (self.t - self.lc_t0[active]) / self.lc_T[active],
                0.0,
                1.0,
            )
            smoothstep = 3.0 * tau**2 - 2.0 * tau**3
            self.y_center[active] = self.lc_from[active] + (
                self.lc_to[active] - self.lc_from[active]
            ) * smoothstep
            done = active.copy()
            done[active] = tau >= 1.0
            self.lc_active[done] = False

    def _resolve_overlaps(self) -> None:
        minimum_gap = self.cfg.gap_min
        for lane in range(self.cfg.n_lane):
            indices = np.where(self.lane == lane)[0]
            if indices.size < 2:
                continue
            order = indices[np.argsort(self.x[indices])]
            for rank in range(order.size - 2, -1, -1):
                follower, leader = (order[rank], order[rank + 1])
                maximum_position = (
                    self.x[leader]
                    - self.length[leader]
                    - minimum_gap
                )
                if self.x[follower] > maximum_position:
                    self.x[follower] = maximum_position
                    if self.v[follower] > self.v[leader]:
                        self.v[follower] = self.v[leader]

    def step(self) -> None:
        """Advance arrivals and vehicle states by one ``cfg.dt`` time step."""

        cfg = self.cfg
        self.t += cfg.dt
        self._spawn()
        if self.n:
            acceleration = self._accel_all()
            velocity_new = self.v + acceleration * cfg.dt
            displacement = (
                self.v * cfg.dt + 0.5 * acceleration * cfg.dt**2
            )
            stopping = velocity_new < 0.0
            displacement[stopping] = (
                -self.v[stopping] ** 2 / (2.0 * acceleration[stopping])
            )
            velocity_new[stopping] = 0.0
            self.x = self.x + displacement
            self.v = np.clip(velocity_new, 0.0, self.v0)
            self._resolve_overlaps()

            if self.t - self._last_mobil >= cfg.mobil_interval:
                self._mobil()
                self._last_mobil = self.t
            self._update_lateral()

            keep = self.x - self.length <= self.L + cfg.exit_margin
            if not keep.all():
                self._compact(keep)

        self.ondeck_history.append((self.t, self._count_on_deck()))

    def _count_on_deck(self) -> int:
        if self.n == 0:
            return 0
        return int(((self.x >= 0.0) & (self.x <= self.L)).sum())

    def snapshot(self) -> TrafficSnapshot:
        """Return all wheel forces whose axle positions lie on the deck."""

        wheel_x, wheel_y, wheel_force, vehicle_id, records = (
            [],
            [],
            [],
            [],
            [],
        )
        for vehicle in range(self.n):
            sampled_vehicle = self.sv[vehicle]
            lateral = (
                self.y_center[vehicle]
                + self.e0[vehicle]
                + self.ou[vehicle]
            )
            on_deck = False
            for axle_index in range(sampled_vehicle.axle_offset.size):
                axle_x = (
                    self.x[vehicle]
                    - sampled_vehicle.axle_offset[axle_index]
                )
                if not 0.0 <= axle_x <= self.L:
                    continue
                on_deck = True
                half_load = 0.5 * sampled_vehicle.axle_load[axle_index]
                for sign in (-1.0, 1.0):
                    wheel_x.append(axle_x)
                    wheel_y.append(
                        lateral + sign * 0.5 * sampled_vehicle.track
                    )
                    wheel_force.append(half_load)
                    vehicle_id.append(int(self.gid[vehicle]))

            if on_deck:
                records.append(
                    {
                        "gid": int(self.gid[vehicle]),
                        "cls": sampled_vehicle.cls,
                        "W": sampled_vehicle.W,
                        "v0": sampled_vehicle.v0,
                        "lane": int(self.lane[vehicle]),
                        "x": float(self.x[vehicle]),
                        "y_center": float(self.y_center[vehicle]),
                    }
                )

        return TrafficSnapshot(
            t=self.t,
            wheel_x=np.asarray(wheel_x, dtype=np.float64),
            wheel_y=np.asarray(wheel_y, dtype=np.float64),
            wheel_P=np.asarray(wheel_force, dtype=np.float64),
            vehicle_id=np.asarray(vehicle_id, dtype=np.int64),
            theta_tr=self.theta_tr,
            veh_records=records,
        )


def burn_in_traffic(
    simulator: TrafficSimulator,
    window_seconds: float = 20.0,
    tolerance: float = 0.04,
    maximum_seconds: float = 240.0,
) -> float:
    """Advance traffic until the in-system vehicle count stabilizes.

    Stability is reached when the relative change between two adjacent count
    windows falls below ``tolerance``. The returned value is simulation time
    in seconds, whether convergence or ``maximum_seconds`` ended the burn-in.
    """

    if window_seconds <= 0.0 or maximum_seconds <= 0.0:
        raise ValueError("burn-in durations must be positive")
    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative")

    window = max(1, int(window_seconds / simulator.cfg.dt))
    counts: list[int] = []
    while simulator.t < maximum_seconds:
        simulator.step()
        counts.append(simulator.n)
        if len(counts) >= 2 * window:
            previous = float(np.mean(counts[-2 * window : -window]))
            current = float(np.mean(counts[-window:]))
            if (
                current > 0.0
                and abs(current - previous) / current < tolerance
            ):
                break
    return float(simulator.t)


__all__ = [
    "SimConfig",
    "ThetaTr",
    "TrafficSnapshot",
    "TrafficSimulator",
    "burn_in_traffic",
]
