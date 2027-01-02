# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RoboCasa tool schemas and handlers backed by the run's ``EnvState``.

The state trace (``states.json`` manifest + per-step artifact files under
``<step:02d>/``) is owned by :class:`rpent.session.EnvState`. Tool handlers
that need to read it take a ``state: EnvState`` keyword argument (bound by the
toolkit via :func:`functools.partial`); state-advancing primitive tools capture
state automatically through :meth:`RoboCasaToolkit.get_env_state`.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Annotated, Literal
from zipfile import BadZipFile

import numpy as np
from pydantic import Field

from robots.robocasa.memory import RoboCasaMemoryManager
from robots.robocasa.pose_proposal import (
    PHYSICAL_INTERACTION_CLASSES,
    InteractionType,
    build_occupancy_and_candidates,
    render_red_dot_png,
    target_seed,
)
from robots.robocasa.primitives import RoboCasaPrimitives
from rpent.memory import MemoryManager
from rpent.session import EnvState, StepRecord
from rpent.spatial.orientation import to_wxyz, yaw_from_quat_wxyz
from rpent.tools import ToolResult
from rpent.tools.base import tool
from rpent.tools.observation import MAX_IMAGE_BYTES, CameraMetadata, recorded_image
from rpent.tools.world_coordinates import validate_world_map
from rpent.utils.image import png_shape

# ---- state persistence (dump_state writes through the run's EnvState) ----

# Offline geometry uses the two world maps immediately before each VLA call.
_NON_VLA_HEAVY_ARTIFACTS = (
    "agentview_depth.npz",
    "wrist_depth.npz",
    "wrist_world.npz",
    "agentview_world_high.npz",
)
_VLA_PRESERVED_WORLD_ARTIFACTS = (
    "agentview_world.npz",
    "navview_world.npz",
)
_VLA_ACTIONS = {"rldx_skill", "rldx_arm"}

# Artifact base names exposed to the agent for each camera (high-res first).
_CAMERA_IMAGE_ARTIFACTS = {
    "agentview": ("agentview_high.png", "agentview.png"),
    "navview": ("navview.png",),
    "wrist": ("wrist_high.png", "wrist.png"),
}

# Camera -> (low-res world map artifact, high-res world map artifact or None)
_CAMERA_WORLD_ARTIFACTS = {
    "agentview": ("agentview_world.npz", "agentview_world_high.npz"),
    "navview": ("navview_world.npz", None),
    "wrist": ("wrist_world.npz", None),
}


def dump_state(
    primitives: RoboCasaPrimitives,
    env_state: EnvState,
    log: dict | None = None,
    timeline: dict[str, str | list[int] | None] | None = None,
) -> StepRecord:
    """Record one RoboCasa observation through its owned state record.

    Appends a new :class:`StepRecord` (proprio + task + success + vla_desync)
    via :meth:`EnvState.record_step`, saves the rendered RGB / depth / world
    artifacts for that step, and prunes heavy npy artifacts that fell out of
    the ``_keep_heavy`` window.
    """
    state_dict = primitives.current_state_dict()
    log = log or {}
    with env_state.record_step(
        state=state_dict["state"],
        terminated=state_dict["robocasa_terminated"],
        truncated=False,
        command=log.get("command"),
        result=log.get("result"),
        elapsed_s=log.get("elapsed_s"),
        extras={
            "task_language": state_dict["task_language"],
            "success": state_dict["success"],
            "task_progress": state_dict["task_progress"],
            "vla_desync": primitives._vla_desync,
            **({"timeline": timeline} if timeline is not None else {}),
        },
    ) as step_idx:
        _save_observation_artifacts(primitives, env_state, step_idx)
        keep_last = primitives._keep_heavy
        old = step_idx - keep_last
        if old >= 0:
            names = _NON_VLA_HEAVY_ARTIFACTS
            following = env_state.get(old + 1).command if old + 1 <= step_idx else None
            if (following or {}).get("action") not in _VLA_ACTIONS:
                names += _VLA_PRESERVED_WORLD_ARTIFACTS
            env_state.prune_artifacts(names, step=step_idx, keep_last=keep_last)
    return env_state.get(step_idx)


def _save_observation_artifacts(
    primitives: RoboCasaPrimitives,
    env_state: EnvState,
    step_idx: int,
) -> None:
    """Render and save all per-step observation artifacts for ``step_idx``."""
    env = primitives.env
    hi_res = primitives.hi_res

    # ---- agentview + wrist: rgb, depth, world map, camera meta ----
    for cam, image_name, depth_name, world_name, meta_name in (
        (
            "agentview",
            "agentview.png",
            "agentview_depth.npz",
            "agentview_world.npz",
            "agentview_metadata.json",
        ),
        (
            "wrist",
            "wrist.png",
            "wrist_depth.npz",
            "wrist_world.npz",
            "wrist_metadata.json",
        ),
    ):
        rgb, depth = env.render_camera(cam, depth=True)
        env_state.save(image_name, rgb, step=step_idx)
        env_state.save(depth_name, depth.astype(np.float32), step=step_idx)
        env_state.save(world_name, env.world_map(cam).astype(np.float32), step=step_idx)
        env_state.save(meta_name, env.get_camera_meta(cam), step=step_idx)

    # ---- hi-res agentview (SAM grounding / fine localize) ----
    if hi_res:
        hrgb, _ = env.render_camera("agentview", hi_res, hi_res, depth=True)
        env_state.save("agentview_high.png", hrgb, step=step_idx)
        env_state.save(
            "agentview_world_high.npz",
            env.world_map("agentview", hi_res, hi_res).astype(np.float16),
            step=step_idx,
        )

    # ---- navview: base-mounted forward-down floor camera (follows the base) ----
    nrgb, _ = env.render_camera("navview", depth=True)
    nworld = env.world_map("navview").astype(np.float32)
    env_state.save("navview.png", nrgb, step=step_idx)
    env_state.save("navview_world.npz", nworld, step=step_idx)
    floor = (nworld[:, :, 2] < 0.12) & (nworld[:, :, 2] > -0.2)
    overlay = nrgb.copy()
    overlay[floor] = [0, 255, 0]
    env_state.save("navview_floor.png", overlay, step=step_idx)


# ---- tool handlers (perception tools read the recorded EnvState) ----


def _attach_memory_images(
    memory: MemoryManager | None,
    interaction_type: InteractionType,
    images: list[tuple[bytes, CameraMetadata]],
) -> list[str]:
    """Authorize both local images before recording either as read."""
    if not isinstance(memory, RoboCasaMemoryManager) or memory.selection.profile != "local":
        return []
    names = [f"global/{interaction_type}_{kind}.png" for kind in ("workspace", "views")]
    if not all(name in memory.selection.selected for name in names):
        return []

    # Return the authorized snapshot bytes, never a second read from disk.
    pair = []
    for name in names:
        path = memory.root / name
        resolved = memory.authorize_read(path)
        if resolved != path:
            raise PermissionError(f"Memory image path changed: {name}")
        raw = memory.binary_contents[name]
        shape = png_shape(raw)
        if shape is None or len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(f"Expected a PNG up to {MAX_IMAGE_BYTES} bytes: {name}")
        metadata = CameraMetadata(
            camera=None,
            step=None,
            image_shape=shape,
            artifact=resolved.name,
            description=f"Empirical memory ({interaction_type}): {resolved.name}",
        )
        pair.append((resolved, raw, metadata))

    for resolved, raw, metadata in pair:
        memory.record_read(resolved, raw)
        images.append((raw, metadata))
    return names


@tool(readonly=True, exclude=("state", "memory"))
def propose_vla_pose(
    point_yx: Annotated[
        list[Annotated[int, Field(strict=True, ge=0, le=1000)]],
        Field(min_length=2, max_length=2),
    ],
    interaction_type: InteractionType,
    *,
    state: EnvState,
    memory: MemoryManager | None = None,
) -> ToolResult:
    """Check a target and compare base poses without moving. ID 0 stays put.

    Inspect the red dot and the 4 m map. For a move use navigate_to(xy=world_xy,
    tol=0.10) and align to world_yaw_rad. Target +ty is left. Relative offsets
    use forward, right (+lateral), and CCW turn, not velocity commands.

    Args:
        point_yx: Latest agentview target [y down, x right], each 0..1000.
        interaction_type: Physical interaction for matching empirical memory.
    """
    if interaction_type not in PHYSICAL_INTERACTION_CLASSES:
        return ToolResult(data={"error": f"Unknown interaction type: {interaction_type}"})
    records = state.records()
    if not records:
        return ToolResult(data={"error": "No recorded agentview available yet."})
    latest = records[-1]
    step = latest.step_idx

    # Use one observation for both the red dot and the aligned depth patch.
    try:
        red, shape = render_red_dot_png(state.load_bytes("agentview.png", step=step), point_yx)
        agent = state.load("agentview_world.npz", step=step)
        validate_world_map(state, latest, "agentview.png", agent)
        seed = target_seed(agent, point_yx)
        nav = None
        if "navview_world.npz" in latest.artifacts:
            nav = state.load("navview_world.npz", step=step)
        base = np.asarray(latest.state["robot0_base_pos"][:2], dtype=float)
        yaw = yaw_from_quat_wxyz(to_wxyz(latest.state["robot0_base_quat"], "xyzw"))
    except (OSError, ValueError) as exc:
        return ToolResult(data={"step": step, "error": str(exc)})
    if yaw is None or not np.isfinite(base).all():
        return ToolResult(data={"step": step, "error": "Invalid horizontal base pose."})

    # Include the reset observation but never import a previous episode's map.
    start = next(
        (i for i in reversed(range(len(records))) if (records[i].command or {}).get("action") == "reset"),
        0,
    )
    records = records[start:]
    history_nav_worlds = []
    visited_base_xy = []
    failed = []
    for index, rec in enumerate(records):
        try:
            rec_base_xy = np.asarray(rec.state["robot0_base_pos"][:2], dtype=float)
        except (KeyError, TypeError, ValueError):
            continue
        if rec_base_xy.shape != (2,) or not np.isfinite(rec_base_xy).all():
            continue
        visited_base_xy.append(rec_base_xy)
        if rec.step_idx >= step:
            continue

        # A pruned or unreadable frame still contributes its recorded footprint.
        if "navview_world.npz" in rec.artifacts:
            try:
                world = state.load("navview_world.npz", step=rec.step_idx)
            except (OSError, EOFError, KeyError, ValueError, BadZipFile, zlib.error):
                pass
            else:
                if world.ndim == 3 and world.shape[2] == 3 and world.dtype.kind in "fiu":
                    history_nav_worlds.append((world, rec_base_xy))

        # Each VLA action belongs to the post-step record. Mark its starting position.
        after = records[index + 1]
        if (after.command or {}).get("action") not in _VLA_ACTIONS:
            continue
        result = after.result or {}
        unchanged = rec.extras.get("task_progress") == after.extras.get("task_progress")
        no_contact = not (
            result.get("grasp_contact")
            or result.get("grasp_detected")
            or result.get("grasped")
        )
        if no_contact and unchanged and not after.extras.get("success"):
            failed.append(rec_base_xy.tolist())

    candidates, topdown, map_shape = build_occupancy_and_candidates(
        agent_world=agent,
        nav_world=nav,
        seed_xyz=seed,
        base_xy=base,
        base_yaw=yaw,
        failed_vla_xy=failed,
        history_nav_worlds=history_nav_worlds,
        visited_base_xy=visited_base_xy,
    )
    images = [
        (red, CameraMetadata("agentview", step, shape, description="Red-dot target check (agentview)")),
        (
            topdown,
            CameraMetadata(
                None, step, map_shape, description="Top-down 4m occupancy & pose candidates (SEED-centered)"
            ),
        ),
    ]
    attached = _attach_memory_images(memory, interaction_type, images)
    current = candidates[0]
    return ToolResult.from_images(
        {
            "step": step,
            "seed_world_xyz": seed.tolist(),
            "current_base": {"world_xy": base.tolist(), "world_yaw_rad": yaw},
            "target_base": {
                "tx": current["expected_target_base_tx"],
                "ty": current["expected_target_base_ty"],
                "tz": float(seed[2]),
            },
            "candidates": candidates,
            "attached_memory_images": attached,
        },
        images,
    )


@tool(readonly=True, exclude=("state",))
def view_env_state(step: int | None = None, *, state: EnvState) -> ToolResult:
    """Read step NN from states.json + the matching state images in the output dir. If step is null, returns the latest entry. Each entry contains the env state, robocasa_terminated flag, task_progress, vla_desync status, and log. Embeds available PNGs as multimodal image content blocks. Use calibration-frame agentview images for pixel back-projection; use navview for base navigation and floor walkability; use wrist for close-range details near the gripper.

    Args:
        step: Step number; 0 = initial. Null = latest.
    """
    images = []
    try:
        record = state.get(step if step is not None else -1)
    except Exception as exc:
        return ToolResult(data={"error": f"state step not available: {exc}"})

    nn = record.step_idx
    extras = record.extras
    out: dict = {
        "step": nn,
        "task_progress": extras.get("task_progress", {}),
        "task_language": extras.get("task_language", ""),
        "state": record.state,
        "robocasa_terminated": record.terminated,
        "vla_desync": extras.get("vla_desync", False),
        "success": extras.get("success", False),
        "log": {
            "command": record.command,
            "result": record.result,
            "elapsed_s": record.elapsed_s,
        },
        "images": [],
    }

    for camera, candidates in _CAMERA_IMAGE_ARTIFACTS.items():
        for name in candidates:
            if name not in record.artifacts:
                continue
            try:
                raw = state.load_bytes(name, step=nn)
            except FileNotFoundError:
                continue
            role = "nav_view" if camera == "navview" else "calibration_frame"
            low, high = _CAMERA_WORLD_ARTIFACTS[camera]
            world = high if name.endswith("_high.png") else low
            images.append(
                recorded_image(raw, record, camera, name, world=world, role=role)
            )
            out["images"].append({"role": role, "camera": camera, "artifact": name})
            break

    return ToolResult.from_images(out, images)


@tool(readonly=True, exclude=("state",))
def back_project_batch(
    pixels: Annotated[
        list[Annotated[list[int], Field(min_length=2, max_length=2)]],
        Field(min_length=1, max_length=50),
    ],
    step: int | None = None,
    camera: Literal["agentview", "navview", "wrist"] = "agentview",
    resolution: Literal["high", "low"] = "low",
    *,
    state: EnvState,
) -> ToolResult:
    """Back-project MULTIPLE pixels to world XYZ points in a single call. Loads the world map once and queries all pixels — replaces N separate back_project calls. Returns each pixel's world_xyz plus a summary with median_xyz across valid pixels.

    USE THIS for robust object localization: sample 3-8 pixels on the target object and read summary.median_xyz. Maximum 50 pixels per call.

    Args:
        pixels: List of [row, col] pixel coordinates (max 50)
        step: Depth / world-map step to use (default latest).
        camera: Camera to back-project from (default agentview).
        resolution: Coordinate system for pixels (default low). Use 'low' for the standard 256x256 world map.
    """
    camera = camera or "agentview"
    resolution = resolution or "low"
    if camera not in _CAMERA_WORLD_ARTIFACTS:
        return ToolResult(
            data={"error": f"bad camera '{camera}' (use agentview, navview, or wrist)"}
        )
    low_name, hi_name = _CAMERA_WORLD_ARTIFACTS[camera]
    source_artifact = hi_name if resolution == "high" else low_name
    if source_artifact is None:
        return ToolResult(
            data={"error": f"{camera} has no {resolution}-resolution world map"}
        )

    try:
        record = state.get(step if step is not None else -1)
    except Exception as exc:
        return ToolResult(data={"error": f"state step not available: {exc}"})
    nn = record.step_idx
    if source_artifact not in record.artifacts:
        return ToolResult(
            data={
                "error": (
                    f"{camera} {resolution}-resolution world map not recorded for step {nn}"
                )
            }
        )

    try:
        world_map = state.load(source_artifact, step=nn)
        image = f"{camera}_high.png" if resolution == "high" else f"{camera}.png"
        validate_world_map(state, record, image, world_map)
    except ValueError as exc:
        return ToolResult(data={"error": str(exc)})
    except Exception as exc:
        return ToolResult(
            data={"error": f"{source_artifact} not found for step {nn}: {exc}"}
        )

    results = []
    valid_xyzs = []
    for pixel in pixels:
        if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
            results.append(
                {
                    "pixel": pixel,
                    "world_xyz": None,
                    "valid": False,
                    "error": "pixel must be [row, col]",
                }
            )
            continue
        row, col = int(pixel[0]), int(pixel[1])
        h, w = world_map.shape[:2]
        if row < 0 or row >= h or col < 0 or col >= w:
            results.append(
                {
                    "pixel": pixel,
                    "world_xyz": None,
                    "valid": False,
                    "error": f"pixel ({row},{col}) out of bounds ({h}x{w})",
                }
            )
            continue
        xyz = world_map[row, col, :3]
        if not np.isfinite(xyz).all() or abs(float(xyz.sum())) <= 1e-6:
            results.append(
                {
                    "pixel": pixel,
                    "world_xyz": None,
                    "valid": False,
                    "error": "invalid world xyz at pixel",
                }
            )
            continue
        results.append(
            {
                "pixel": [row, col],
                "world_xyz": [
                    round(float(xyz[0]), 4),
                    round(float(xyz[1]), 4),
                    round(float(xyz[2]), 4),
                ],
                "valid": True,
                "error": None,
            }
        )
        valid_xyzs.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])

    summary: dict = {
        "valid_count": len(valid_xyzs),
        "total_count": len(pixels),
    }
    if valid_xyzs:
        median = np.median(valid_xyzs, axis=0)
        summary["median_xyz"] = [
            round(float(median[0]), 4),
            round(float(median[1]), 4),
            round(float(median[2]), 4),
        ]

    return ToolResult(
        data={
            "results": results,
            "summary": summary,
            "step": nn,
            "camera": camera,
            "resolution": resolution,
        }
    )


@tool(readonly=True, exclude=("state",))
def query_world_map(
    z_min: float = 0.85,
    z_max: float = 0.95,
    x_range: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None,
    y_range: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None,
    camera: Literal["agentview", "navview", "wrist"] = "agentview",
    resolution: Literal["high", "low"] = "low",
    min_cluster_size: int = 10,
    *,
    state: EnvState,
) -> ToolResult:
    """Query the world map by Z-range / XY region to find objects at specific heights. Loads the world map once, filters pixels by z_min <= z <= z_max, optionally restricts to x_range / y_range, then clusters contiguous pixels into objects.

    TYPICAL USES:
    - z_min=0.85, z_max=0.95 -> countertop-height objects
    - z_min=0.0, z_max=0.12, camera='navview' -> walkable floor
    - z_min=0.85, z_max=0.95, x_range=[0,2], y_range=[-3,-1] -> counter objects in a specific quadrant

    Args:
        z_min: Minimum Z in meters (default 0.85 for counter height).
        z_max: Maximum Z in meters (default 0.95 for counter height).
        x_range: Optional X range [min, max] in meters; null = no filter.
        y_range: Optional Y range [min, max] in meters; null = no filter.
        camera: Camera world map to query (default agentview).
        resolution: World map resolution (default low).
        min_cluster_size: Minimum pixels per cluster to report (default 10).
    """
    if camera not in _CAMERA_WORLD_ARTIFACTS:
        return ToolResult(
            data={"error": f"bad camera '{camera}' (use agentview, navview, or wrist)"}
        )
    low_name, hi_name = _CAMERA_WORLD_ARTIFACTS[camera]
    source_artifact = hi_name if resolution == "high" else low_name
    if source_artifact is None:
        return ToolResult(
            data={"error": f"{camera} has no {resolution}-resolution world map"}
        )

    try:
        record = state.get(-1)
    except Exception:
        return ToolResult(data={"error": "no state trace available"})
    nn = record.step_idx
    if source_artifact not in record.artifacts:
        return ToolResult(
            data={
                "error": (
                    f"{camera} {resolution}-resolution world map not found for step {nn}"
                )
            }
        )
    try:
        world_map = state.load(source_artifact, step=nn)
        image = f"{camera}_high.png" if resolution == "high" else f"{camera}.png"
        validate_world_map(state, record, image, world_map)
    except ValueError as exc:
        return ToolResult(data={"error": str(exc)})
    except Exception:
        return ToolResult(
            data={
                "error": (
                    f"{camera} {resolution}-resolution world map not found for step {nn}"
                )
            }
        )

    z = world_map[:, :, 2]
    mask = (z >= z_min) & (z <= z_max) & np.isfinite(z)
    if x_range:
        x = world_map[:, :, 0]
        mask &= (x >= x_range[0]) & (x <= x_range[1])
    if y_range:
        y = world_map[:, :, 1]
        mask &= (y >= y_range[0]) & (y <= y_range[1])

    ys, xs = np.where(mask)
    total_pixels = len(ys)
    if total_pixels < min_cluster_size:
        return ToolResult(
            data={
                "clusters": [],
                "summary": {"total_clusters": 0, "total_pixels_matched": 0},
            }
        )

    h, w = world_map.shape[:2]
    grid_cells = max(8, min(32, h // 32))
    cell_h = max(1, h // grid_cells)
    cell_w = max(1, w // grid_cells)
    cells: dict[tuple[int, int], dict] = {}
    for i in range(0, len(ys), 5):
        y, x = int(ys[i]), int(xs[i])
        gy, gx = y // cell_h, x // cell_w
        key = (gy, gx)
        if key not in cells:
            cells[key] = {"pixels": [], "world_pts": []}
        cells[key]["pixels"].append((y, x))
        cells[key]["world_pts"].append(world_map[y, x, :3])

    clusters = []
    for data in cells.values():
        if len(data["pixels"]) < min_cluster_size:
            continue
        pts = np.array(data["world_pts"])
        center = np.median(pts, axis=0)
        bbox_min = pts.min(axis=0)
        bbox_max = pts.max(axis=0)
        center_idx = len(data["pixels"]) // 2
        clusters.append(
            {
                "center_xyz": [
                    round(float(center[0]), 4),
                    round(float(center[1]), 4),
                    round(float(center[2]), 4),
                ],
                "pixel_count": len(data["pixels"]),
                "bbox_xyz": {
                    "min": [
                        round(float(bbox_min[0]), 4),
                        round(float(bbox_min[1]), 4),
                        round(float(bbox_min[2]), 4),
                    ],
                    "max": [
                        round(float(bbox_max[0]), 4),
                        round(float(bbox_max[1]), 4),
                        round(float(bbox_max[2]), 4),
                    ],
                },
                "sample_pixels": [list(data["pixels"][center_idx])],
            }
        )

    clusters.sort(key=lambda c: -c["pixel_count"])
    return ToolResult(
        data={
            "clusters": clusters[:20],
            "summary": {
                "total_clusters": len(clusters[:20]),
                "total_pixels_matched": total_pixels,
            },
        }
    )


@tool(readonly=True)
def finish(status: Literal["success", "failure", "stuck"], summary: str) -> ToolResult:
    """Declare the task finished. Call when robocasa_terminated becomes True (success detected), or when genuinely stuck after honest exploration. Provide a 1-3 sentence summary of what worked and what failed.

    Args:
        status: Task outcome classification.
        summary: 1-3 sentence summary of what worked / what failed.
    """
    return ToolResult(data={"_finish": True, "status": status, "summary": summary})


# ---- recipe export ----

_PRIMITIVE_ACTIONS = frozenset(
    {
        "move_to",
        "move_delta",
        "rotate_pitch",
        "set_gripper",
        "release",
        "scripted_grasp",
        "execute_action",
        "rldx_skill",
        "rldx_arm",
        "navigate_to",
        "move_base",
        "reset",
    }
)


def write_recipe_from_states(
    state: EnvState, recipe_tag: str, *, output_dir: Path | str | None = None
) -> str:
    """Export primitive commands, restricted to the winning attempt in exploration."""
    records = state.records()
    if output_dir is not None:
        if not records or not records[-1].extras.get("success", False):
            return ""
        last_reset = max(
            (
                record.step_idx
                for record in records
                if (record.command or {}).get("action") == "reset"
                and not (isinstance(record.result, dict) and record.result.get("error"))
            ),
            default=-1,
        )
        records = [record for record in records if record.step_idx > last_reset]
    commands = []
    for record in records:
        command = record.command
        if not isinstance(command, dict):
            continue
        if command.get("action") not in _PRIMITIVE_ACTIONS:
            continue
        result = record.result
        if isinstance(result, dict) and result.get("error"):
            continue
        commands.append(command)
    recipe_name = f"{recipe_tag}_recipe.jsonl"
    destination = EnvState(Path(output_dir)) if output_dir is not None else state
    destination.save(recipe_name, commands, step=None)
    return recipe_name
