"""Choose the contact candidates of CoCo from the contacts observed in simulation.

``find_contact_candidates.py`` runs a policy in Isaac Lab and saves where every body of the robot touches the ground,
in the frame of that body (``contact_points.npz``), then selects the candidates with ``select_and_save``. This module
repeats the selection on saved points, e.g. with another number of candidates, without running Isaac Lab again:

    python -m iekf_jax.learning.contact.select_contact_candidates \
        --points logs/coco/contact_points.npz --max_candidates 6 --output logs/coco/contact_candidates_6.json

The four feet are always candidates (the IEKF measures the centre of the spherical feet): contacts of the foot bodies
and contacts within ``--min_distance`` of a foot centre are left out. The other candidates are the points where the
robot is most often in contact, at least ``--min_distance`` apart on the same body (``contact_candidates.select_candidates``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from iekf_jax.contact_candidates import ContactCandidate, ContactObservations, save_candidates, select_candidates
from iekf_jax.types import DEFAULT_FOOT_BODY_NAMES

DEFAULT_MAX_CANDIDATES = 8
DEFAULT_MIN_DISTANCE = 0.05
DEFAULT_MIN_PROBABILITY = 1e-3


def save_observations(path: str | Path, observations: ContactObservations, metadata: Mapping[str, Any]) -> None:
    np.savez_compressed(
        path,
        bodies=np.asarray(observations.bodies).astype(str),
        points=np.asarray(observations.points, dtype=np.float32),
        weights=np.asarray(observations.weights, dtype=np.float32),
        total_time=np.asarray(observations.total_time),
        metadata=np.asarray(json.dumps(dict(metadata))),
    )


def load_observations(path: str | Path) -> tuple[ContactObservations, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as file:
        observations = ContactObservations(
            bodies=file["bodies"].astype(str),
            points=file["points"].astype(np.float64),
            weights=file["weights"].astype(np.float64),
            total_time=float(file["total_time"]),
        )
        return observations, json.loads(str(file["metadata"]))


def foot_centres_on_parents(model_path: str | Path, foot_names: Sequence[str] = DEFAULT_FOOT_BODY_NAMES) -> dict[str, list]:
    """The foot centres in the frame of their parent body (the calves), for the feet fixed to it: the extra
    candidates must not duplicate them."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(model_path))
    points: dict[str, list] = {}
    for foot in foot_names:
        foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, foot)
        if foot_id < 0 or int(model.body_jntnum[foot_id]) != 0:
            continue
        parent = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.body_parentid[foot_id]))
        points.setdefault(parent, []).append(np.asarray(model.body_pos[foot_id]).tolist())
    return points


def contact_summary(observations: ContactObservations) -> list[tuple[str, float]]:
    """Probability of contact of every body (contact time over the env-time), most frequent first."""
    bodies = np.asarray(observations.bodies).astype(str)
    weights = np.asarray(observations.weights, dtype=np.float64)
    summary = [(body, float(weights[bodies == body].sum() / observations.total_time)) for body in np.unique(bodies)]
    return sorted(summary, key=lambda item: -item[1])


def select_and_save(
    observations: ContactObservations,
    output: str | Path,
    model_path: str | Path,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    min_distance: float = DEFAULT_MIN_DISTANCE,
    min_probability: float = DEFAULT_MIN_PROBABILITY,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[ContactCandidate, ...]:
    """Select the extra candidates, print them and write them to ``output`` (JSON, for train_contact_tcn.py
    --contact_candidates)."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(model_path))
    unknown = sorted(
        body for body in set(np.asarray(observations.bodies).astype(str))
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body) < 0
    )
    if unknown:
        raise ValueError(f"Bodies {unknown} touch the ground in simulation but are not in {model_path}")
    candidates = select_candidates(
        observations,
        max_candidates,
        min_distance=min_distance,
        min_probability=min_probability,
        excluded_bodies=DEFAULT_FOOT_BODY_NAMES,
        excluded_points=foot_centres_on_parents(model_path),
    )

    print(f"[INFO] Contact probability per body ({observations.total_time:.0f} env-seconds):")
    for body, probability in contact_summary(observations):
        print(f"    {body:16s} {probability:8.4f}")
    print(f"[INFO] {len(candidates)} extra candidates after the 4 feet (at most {max_candidates}, "
          f"{100 * min_distance:.0f} cm apart, probability >= {min_probability:g}):")
    for candidate in candidates:
        x, y, z = candidate.offset
        print(f"    {candidate.body:16s} ({x:+.3f}, {y:+.3f}, {z:+.3f}) m  probability "
              f"{candidate.info['contact_probability']:.4f}  spread {100 * candidate.info['spread_m']:.1f} cm")

    save_candidates(
        output,
        candidates,
        {
            **dict(metadata or {}),
            "robot_model": str(model_path),
            "max_candidates": max_candidates,
            "min_distance": min_distance,
            "min_probability": min_probability,
            "total_time": observations.total_time,
            "body_contact_probability": dict(contact_summary(observations)),
        },
    )
    print(f"[INFO] Saved {output}")
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Select the CoCo contact candidates from saved contact points.")
    parser.add_argument("--points", required=True, help="contact_points.npz of find_contact_candidates.py.")
    parser.add_argument("--output", default=None, help="JSON output. Defaults to contact_candidates.json next to --points.")
    parser.add_argument("--max_candidates", type=int, default=DEFAULT_MAX_CANDIDATES, help="Extra candidates after the feet, at most.")
    parser.add_argument("--min_distance", type=float, default=DEFAULT_MIN_DISTANCE, help="Minimum distance between candidates of a body [m].")
    parser.add_argument("--min_probability", type=float, default=DEFAULT_MIN_PROBABILITY, help="Minimum probability of contact of a candidate.")
    parser.add_argument("--mjx_model_path", default=None, help="MuJoCo XML of the robot (default: the one the points were collected with).")
    args = parser.parse_args()

    observations, metadata = load_observations(args.points)
    model_path = args.mjx_model_path or metadata["robot_model"]
    output = args.output or str(Path(args.points).with_name("contact_candidates.json"))
    select_and_save(
        observations, output, model_path, args.max_candidates, args.min_distance, args.min_probability,
        {key: value for key, value in metadata.items() if key != "robot_model"} | {"points": str(args.points)},
    )


if __name__ == "__main__":
    main()
