"""Contact candidates of the learned-contact IEKF (CoCo): which points of the robot may touch the ground.

A candidate is a point fixed on a body of the robot: the body name and the position of the point in the body frame
(the frame of the MuJoCo body, which is also the one of the Isaac Lab USD generated from the same XML). The four
feet (the centres of the spherical feet, whose rolling the IEKF compensates) are always the first four candidates;
the "extra" candidates come after them.

The default extra candidates are the four calf midpoints, halfway between the knee (calf body origin) and the foot.
``select_candidates`` chooses them instead from the contacts observed in simulation
(``learning/contact/find_contact_candidates.py``): the points where the robot touches the ground most often.

The candidate set is part of a CoCo checkpoint (the network has outputs per candidate), saved in its metadata under
``contact_candidates``, so the estimator always runs a model with the candidates it was trained with. A set is also
written to a JSON file by the selection, and read by ``train_contact_tcn.py --contact_candidates``.

This module has no JAX dependency: the selection runs on numpy arrays.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

FILE_TYPE = "ContactCandidates"


@dataclass(frozen=True)
class ContactCandidate:
    """A point fixed on a body: ``offset`` is its position in the body frame [m]."""

    body: str
    offset: tuple[float, float, float]
    name: str = ""
    # Statistics of the selection (empty for the default candidates).
    info: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        offset = tuple(float(value) for value in np.asarray(self.offset, dtype=np.float64).reshape(3))
        object.__setattr__(self, "offset", offset)
        if not self.name:
            object.__setattr__(self, "name", f"{self.body}[{offset[0]:+.3f},{offset[1]:+.3f},{offset[2]:+.3f}]")

    def to_json(self) -> dict[str, Any]:
        value = asdict(self)
        value["offset"] = list(self.offset)
        value["info"] = dict(self.info)
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> "ContactCandidate":
        return cls(body=value["body"], offset=value["offset"], name=value.get("name", ""), info=value.get("info", {}))


def candidates_to_json(candidates: Sequence[ContactCandidate]) -> list[dict[str, Any]]:
    return [candidate.to_json() for candidate in candidates]


def candidates_from_json(values: Iterable[Mapping[str, Any]]) -> tuple[ContactCandidate, ...]:
    return tuple(ContactCandidate.from_json(value) for value in values)


def save_candidates(path: str | Path, candidates: Sequence[ContactCandidate], metadata: Mapping[str, Any] | None = None) -> None:
    """Write the extra candidates (the feet are implicit) and the selection settings to a JSON file."""
    payload = {"type": FILE_TYPE, **dict(metadata or {}), "candidates": candidates_to_json(candidates)}
    Path(path).write_text(json.dumps(payload, indent=2))


def load_candidates(path: str | Path) -> tuple[ContactCandidate, ...]:
    """The extra candidates of a file written by ``save_candidates``."""
    payload = json.loads(Path(path).read_text())
    if payload.get("type") != FILE_TYPE:
        raise ValueError(f"{path}: expected type {FILE_TYPE!r}, got {payload.get('type')!r}")
    return candidates_from_json(payload["candidates"])


def default_extra_candidates(model: Any, foot_names: Sequence[str]) -> tuple[ContactCandidate, ...]:
    """The four calf midpoints of a MuJoCo ``model``: halfway between each calf body origin (the knee) and its foot,
    which must be a child of the calf without joints (as in the Go2 model)."""
    import mujoco

    candidates = []
    for foot in foot_names:
        foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, foot)
        if foot_id < 0:
            raise ValueError(f"No body {foot!r} in the MuJoCo model")
        if int(model.body_jntnum[foot_id]) != 0:
            raise ValueError(f"{foot!r} has joints: the calf midpoint is not a fixed point of the calf")
        calf_id = int(model.body_parentid[foot_id])
        calf = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, calf_id)
        # The foot origin in the calf frame is body_pos of the foot; the midpoint is half of it.
        candidates.append(
            ContactCandidate(body=calf, offset=0.5 * np.asarray(model.body_pos[foot_id]), name=f"{foot.split('_')[0]}_calf_midpoint")
        )
    return tuple(candidates)


# Selection --------------------------------------------------------------------------------------------------------
def _sparse_identity(size: int):
    from scipy.sparse import identity

    return identity(size, format="csr", dtype=np.float64)


@dataclass(frozen=True)
class ContactObservations:
    """Contacts observed in simulation: ``bodies[k]`` touched the ground at ``points[k]`` (in its body frame), for
    ``weights[k]`` seconds (one physics step per observation, per env). ``total_time`` is the env-time of the
    rollout (envs x duration), so ``weight / total_time`` is a probability of contact."""

    bodies: np.ndarray  # [K] str
    points: np.ndarray  # [K, 3]
    weights: np.ndarray  # [K]
    total_time: float


def select_candidates(
    observations: ContactObservations,
    max_candidates: int,
    min_distance: float = 0.05,
    min_probability: float = 1e-3,
    excluded_bodies: Sequence[str] = (),
    excluded_points: Mapping[str, Sequence[Sequence[float]]] | None = None,
) -> tuple[ContactCandidate, ...]:
    """The (at most) ``max_candidates`` points where the robot is most often in contact, at least ``min_distance``
    apart on the same body, each in contact with probability at least ``min_probability``.

    Greedy: the observation with the most contact time within ``min_distance`` on its body gives the next candidate,
    at the weighted mean of those observations; the observations within ``min_distance`` of it are then removed and
    the next one is chosen, until enough candidates or no observation is probable enough. The probability of a
    candidate is the contact time it gathered over the env-time of the rollout.

    ``excluded_bodies`` (the feet, always candidates) are ignored. ``excluded_points`` maps a body to points in its
    frame that are candidates already (the foot centres on the calves): observations within ``min_distance`` of them
    are removed first, so no extra candidate duplicates a foot.
    """
    if max_candidates < 0:
        raise ValueError(f"max_candidates must be non-negative, got {max_candidates}")
    if observations.total_time <= 0.0:
        raise ValueError("The observations have no duration")
    bodies = np.asarray(observations.bodies).astype(str)
    points = np.asarray(observations.points, dtype=np.float64).reshape(-1, 3)
    weights = np.asarray(observations.weights, dtype=np.float64).reshape(-1)
    keep = np.isfinite(points).all(axis=1) & (weights > 0.0) & ~np.isin(bodies, list(excluded_bodies))
    for body, excluded in (excluded_points or {}).items():
        for point in np.asarray(excluded, dtype=np.float64).reshape(-1, 3):
            keep &= ~((bodies == body) & (np.linalg.norm(points - point, axis=1) < min_distance))
    bodies, points, weights = bodies[keep], points[keep], weights[keep]

    # Observations are merged on a grid much finer than min_distance: the greedy search is quadratic in their number.
    cell = min_distance / 10.0
    groups: dict[tuple[str, int, int, int], list[int]] = {}
    for index, key in enumerate(zip(bodies, *np.floor(points / cell).astype(np.int64).T)):
        groups.setdefault(key, []).append(index)
    voxel_body = np.array([key[0] for key in groups], dtype=str)
    voxel_weight = np.array([weights[members].sum() for members in groups.values()])
    voxel_point = np.array([np.average(points[members], axis=0, weights=weights[members]) for members in groups.values()])
    voxel_point = voxel_point.reshape(-1, 3)

    # Voxels within min_distance of each other on the same body, one sparse matrix per body (a large body such as
    # the trunk has thousands of voxels).
    from scipy.spatial import cKDTree

    body_voxels = {body: np.flatnonzero(voxel_body == body) for body in np.unique(voxel_body)}
    near = {}
    for body, index in body_voxels.items():
        tree = cKDTree(voxel_point[index])
        pairs = tree.sparse_distance_matrix(tree, min_distance * (1.0 - 1e-9), output_type="coo_matrix").tocsr()
        # The diagonal (distance 0) is not stored by sparse_distance_matrix: add it.
        near[body] = (pairs != 0).astype(np.float64) + _sparse_identity(len(index))

    selected: list[ContactCandidate] = []
    alive = np.ones(len(voxel_weight), dtype=bool)
    while len(selected) < max_candidates and alive.any():
        # The voxel with the most remaining contact time within min_distance, over all the bodies.
        best_density, best_body, best_local = -np.inf, None, -1
        for body, index in body_voxels.items():
            alive_weight = np.where(alive[index], voxel_weight[index], 0.0)
            density = np.where(alive[index], near[body] @ alive_weight, -np.inf)
            local = int(np.argmax(density))
            if density[local] > best_density:
                best_density, best_body, best_local = density[local], body, local
        index = body_voxels[best_body]
        members = index[(near[best_body][best_local].toarray()[0] > 0.0) & alive[index]]
        point = np.average(voxel_point[members], axis=0, weights=voxel_weight[members])
        # Everything within min_distance of the chosen point is explained by it.
        claimed = index[alive[index] & (np.linalg.norm(voxel_point[index] - point, axis=1) < min_distance)]
        probability = float(voxel_weight[claimed].sum() / observations.total_time)
        if probability < min_probability:
            break
        spread = np.sqrt(np.average(np.sum((voxel_point[claimed] - point) ** 2, axis=1), weights=voxel_weight[claimed]))
        selected.append(
            ContactCandidate(
                body=str(best_body),
                offset=point,
                info={"contact_probability": probability, "spread_m": float(spread)},
            )
        )
        alive[claimed] = False
    # A stable order: by body, then by position, so the same contacts give the same candidate slots.
    return tuple(sorted(selected, key=lambda candidate: (candidate.body, candidate.offset)))
