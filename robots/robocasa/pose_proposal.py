# Copyright 2027 The RPent Authors.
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

"""Project a RoboCasa interaction point and draw local VLA staging options."""

from __future__ import annotations

import math
from collections.abc import Sequence
from io import BytesIO
from typing import Literal, get_args

import numpy as np
from PIL import Image, ImageDraw, ImageFont

InteractionType = Literal[
    "prismatic_pull_push",
    "revolute_vertical_pull_push",
    "revolute_horizontal_push_pull",
    "open_surface_pick",
    "cavity_insert_place",
    "open_surface_place",
]
PHYSICAL_INTERACTION_CLASSES = get_args(InteractionType)
GRID_EXTENT_M = 4.0
GRID_RES_M = 0.05
BASE_RADIUS_M = 0.25
MAX_MOVE_CANDIDATES = 8
_SIZE = round(GRID_EXTENT_M / GRID_RES_M)
_UNKNOWN, _FREE, _OBSTACLE = range(3)


def _pixel_yx(point_yx: list[int], height: int, width: int) -> tuple[int, int]:
    y, x = point_yx
    return round(y * (height - 1) / 1000), round(x * (width - 1) / 1000)


def render_red_dot_png(
    rgb_bytes: bytes, point_yx: list[int]
) -> tuple[bytes, tuple[int, int]]:
    """Mark the requested pixel and return PNG bytes and (height, width)."""
    if not isinstance(point_yx, list) or len(point_yx) != 2 or any(
        type(v) is not int or not 0 <= v <= 1000 for v in point_yx
    ):
        raise ValueError("Expected point_yx=[y, x] with two integers in 0..1000")
    image = Image.open(BytesIO(rgb_bytes)).convert("RGB")
    row, col = _pixel_yx(point_yx, image.height, image.width)
    draw = ImageDraw.Draw(image)
    radius = max(7, min(image.size) // 36)
    for color, width in (("white", 4), ("red", 2)):
        draw.circle((col, row), radius, outline=color, width=width)
        length = 2 * radius
        draw.line((col - length, row, col + length, row), color, width)
        draw.line((col, row - length, col, row + length), color, width)
    draw.circle((col, row), 2, fill="red")
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue(), (image.height, image.width)


def target_seed(agent_world: np.ndarray, point_yx: list[int]) -> np.ndarray:
    """Return median XYZ from finite points within three pixels of the target."""
    row, col = _pixel_yx(point_yx, *agent_world.shape[:2])
    # Clip the H x W x 3 patch at the image edges and retain N complete triples.
    patch = agent_world[max(0, row - 3) : row + 4, max(0, col - 3) : col + 4]
    points = patch[np.isfinite(patch).all(axis=2)]
    if not len(points):
        raise ValueError("No finite depth here. Pick a point on a solid opaque surface.")
    return np.median(points, axis=0).astype(float)


def _build_occupancy_grid(
    agent_world: np.ndarray,
    nav_world: np.ndarray | None,
    seed_xy: np.ndarray,
    base_xy: np.ndarray,
    history_nav_worlds: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    visited_base_xy: Sequence[np.ndarray | list[float]] = (),
) -> np.ndarray:
    """Fuse footprints and camera frames into a grid indexed by world Y, X."""
    grid = np.full((_SIZE, _SIZE), _UNKNOWN, dtype=np.uint8)
    origin = seed_xy - GRID_EXTENT_M / 2
    # A visited footprint is floor evidence unless a camera sees an obstacle.
    axis = (np.arange(_SIZE) + 0.5) * GRID_RES_M
    xs = origin[0] + axis
    ys = origin[1] + axis[:, None]

    def footprint(xy: np.ndarray | list[float]) -> np.ndarray:
        return (xs - xy[0]) ** 2 + (ys - xy[1]) ** 2 <= BASE_RADIUS_M**2

    for xy in visited_base_xy:
        grid[footprint(xy)] = _FREE

    # Each cloud must use the base position at capture time for self-filtering.
    for world, frame_base in (*history_nav_worlds, (nav_world, base_xy), (agent_world, base_xy)):
        if world is None:
            continue
        # H x W x 3 -> N x 3 finite points within the observed height bands.
        z = world[:, :, 2]
        points = world[np.isfinite(world).all(axis=2) & (z > -0.2) & (z <= 1.5)]
        dx, dy = (points[:, :2] - frame_base).T
        points = points[(points[:, 2] < 0.12) | (dx * dx + dy * dy > BASE_RADIUS_M**2)]
        cells = (points[:, :2] - origin) / GRID_RES_M
        inside = ((cells >= 0) & (cells < _SIZE)).all(axis=1)
        x, y = cells[inside].astype(int).T
        # Maximum handles repeated cell indices and gives obstacles precedence.
        np.maximum.at(grid, (y, x), np.where(points[inside, 2] >= 0.12, _OBSTACLE, _FREE))

    # The current body occupies this disk even if older views disagree.
    grid[footprint(base_xy)] = _FREE
    return grid


def _sample_candidates(
    grid: np.ndarray, seed_xy: np.ndarray, base_xy: np.ndarray, base_yaw: float
) -> list[dict]:
    # A moving base needs known floor over the entire five-cell disk.
    r = round(BASE_RADIUS_M / GRID_RES_M)
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(grid == _FREE, r), (2 * r + 1, 2 * r + 1)
    )
    safe = windows[:, :, x * x + y * y <= r * r].all(axis=2)

    # Rank all safe cell centers in the interaction annulus by travel distance.
    origin = seed_xy - GRID_EXTENT_M / 2
    moves = origin + (np.argwhere(safe)[:, ::-1] + 0.5) * GRID_RES_M
    radii = np.linalg.norm(moves - seed_xy, axis=1)
    moves = moves[(radii >= 0.45) & (radii <= 1.25)]
    order = np.argsort(np.linalg.norm(moves - base_xy, axis=1), kind="stable")

    # Keep ID 0 even in a blind spot. Check each segment against obstacle squares.
    half = GRID_RES_M / 2
    centers = origin + (np.argwhere(grid == _OBSTACLE)[:, ::-1] + 0.5) * GRID_RES_M
    offsets = centers - base_xy
    poses = [(base_xy, base_yaw)]
    for xy in moves[order]:
        if any(math.dist(xy, other) < BASE_RADIUS_M for other, _ in poses):
            continue
        # Separating axes are world X, Y and the segment normal.
        delta = xy - base_xy
        overlap = (np.abs(offsets - delta / 2) <= np.abs(delta) / 2 + half).all(axis=1)
        normal = np.array([-delta[1], delta[0]])
        if np.any(np.abs(offsets[overlap] @ normal) <= half * np.abs(normal).sum()):
            continue
        dx, dy = seed_xy - xy
        poses.append((xy, math.atan2(dy, dx)))
        if len(poses) == MAX_MOVE_CANDIDATES + 1:
            break

    # Target coordinates use +left, whereas move_base uses +right.
    candidates = []
    c, s = math.cos(base_yaw), math.sin(base_yaw)
    for index, (xy, yaw) in enumerate(poses):
        dx, dy = xy - base_xy
        tx, ty = seed_xy - xy
        candidates.append(
            {
                "id": index,
                "is_current": index == 0,
                "world_xy": xy.tolist(),
                "world_yaw_rad": yaw,
                "expected_target_base_tx": float(math.cos(yaw) * tx + math.sin(yaw) * ty),
                "expected_target_base_ty": float(-math.sin(yaw) * tx + math.cos(yaw) * ty),
                "delta_from_current_base_m": {
                    "forward_m": float(c * dx + s * dy),
                    "right_m": float(s * dx - c * dy),
                    "turn_rad": math.remainder(yaw - base_yaw, math.tau),
                },
            }
        )
    return candidates


def _render_topdown_png(
    grid: np.ndarray, seed_xy: np.ndarray, candidates: list[dict], failed_vla_xy: list[list[float]]
) -> tuple[bytes, tuple[int, int]]:
    # World +X is right and +Y is up. Keep the legend outside the map.
    size = 640
    scale = size / GRID_EXTENT_M
    colors = np.array([[74, 82, 94], [241, 245, 249], [9, 13, 20]], dtype=np.uint8)
    image = Image.new("RGB", (size, size + 84), "#ffffff")
    tiles = Image.fromarray(colors[grid[::-1]])
    image.paste(tiles.resize((size, size), Image.Resampling.NEAREST))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=17)

    def pixel(xy: list[float] | np.ndarray) -> tuple[int, int]:
        dx, dy = (xy - seed_xy) * scale
        return round(size / 2 + dx), round(size / 2 - dy)

    for xy in failed_vla_xy:
        x, y = pixel(xy)
        for sign in (-1, 1):
            draw.line((x - 14, y - sign * 14, x + 14, y + sign * 14), "#ff9428", 5)
    draw.circle(pixel(seed_xy), 8, "#e82042", "white", 2)
    draw.text((332, 320), "SEED", "white", font, anchor="lm", stroke_width=2, stroke_fill="black")

    # Show heading even when the current base is beyond the map edge.
    for pose in candidates:
        x, y = pixel(pose["world_xy"])
        label = str(pose["id"])
        if pose["is_current"] and max(abs(x - 320), abs(y - 320)) > 305:
            ratio = 305 / max(abs(x - 320), abs(y - 320))
            x, y = round(320 + ratio * (x - 320)), round(320 + ratio * (y - 320))
            label = "0*"
        color = "#0766bc" if pose["is_current"] else "#008260"
        yaw = pose["world_yaw_rad"]
        u, v = math.cos(yaw), -math.sin(yaw)
        draw.line((x, y, x + 25 * u, y + 25 * v), color, 4)
        draw.polygon(
            [
                (x + 31 * u, y + 31 * v),
                (x + 21 * u - 6 * v, y + 21 * v + 6 * u),
                (x + 21 * u + 6 * v, y + 21 * v - 6 * u),
            ],
            color,
        )
        draw.circle((x, y), 13, color, "white", 2)
        draw.text((x, y), label, "white", font, anchor="mm")

    for i, name in enumerate(("Unknown", "Free", "Obstacle")):
        x = 16 + i * 125
        draw.rectangle((x, 655, x + 17, 672), tuple(colors[i]), outline="#64748b")
        draw.text((x + 24, 654), name, "black", font)
    draw.line((415, 664, 495, 664), "black", 4)
    draw.text((505, 654), "0.5 m    +Y up", "black", font)
    draw.text((16, 690), "0  BASE  (* at edge)", "#0766bc", font)
    draw.text((212, 690), "1-8  Move + heading", "#008260", font)
    draw.text((425, 690), "X  Failed VLA", "#bb5400", font)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue(), (image.height, image.width)


def build_occupancy_and_candidates(
    *,
    agent_world: np.ndarray,
    nav_world: np.ndarray | None,
    seed_xyz: np.ndarray,
    base_xy: np.ndarray,
    base_yaw: float,
    failed_vla_xy: list[list[float]],
    history_nav_worlds: Sequence[tuple[np.ndarray, np.ndarray]] = (),
    visited_base_xy: Sequence[np.ndarray | list[float]] = (),
) -> tuple[list[dict], bytes, tuple[int, int]]:
    """Return ranked base poses, a PNG map, and its (height, width)."""
    seed_xy = np.asarray(seed_xyz[:2], dtype=float)
    base_xy = np.asarray(base_xy, dtype=float)
    grid = _build_occupancy_grid(
        agent_world, nav_world, seed_xy, base_xy, history_nav_worlds, visited_base_xy
    )
    candidates = _sample_candidates(grid, seed_xy, base_xy, base_yaw)
    png, shape = _render_topdown_png(grid, seed_xy, candidates, failed_vla_xy)
    return candidates, png, shape
