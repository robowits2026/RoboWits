"""GapRetrieve environment for RoboWits.

Task: Retrieve a lemon from a narrow gap and place it on a target area.
"""

from __future__ import annotations

import genesis as gs
import torch

from gs_gym.common.utils import get_asset_path
from gs_gym.envs.registry import register_task
from gs_gym.envs.robowits.robowits import PlacementGroups, RoboWitsEnv


@register_task("robowits/03-gap-retrieve-v0")
class GapRetrieveEnv(RoboWitsEnv):
    """Retrieve a lemon from a narrow gap and place it on a target area.

    The lemon is located in a narrow channel formed by two boundary blocks.
    The gap is too narrow for the gripper to enter directly. The robot must
    first move one boundary block to widen the gap, then retrieve the lemon.

    Success criteria:
    - Lemon is on the table surface (z within tolerance of TABLE_Z)
    - Lemon's 2D footprint overlaps target area by at least 80%
    - Objects remain within table bounds
    """

    @property
    def task_description(self) -> str:
        """Return a description of the current task."""
        return "Place the lemon on the green target area."

    TABLE_Z = 0.76
    LEMON_SIZE = (0.05, 0.03, 0.03)  # Approximate

    def __init__(
        self,
        config_name: str = "robowits_default",
        n_envs: int = 1,
        show_viewer: bool = False,
        max_episode_steps: int = 200,
        control_mode: str = "EE_ABS",
        **kwargs,
    ):
        super().__init__(
            config_name=config_name,
            n_envs=n_envs,
            show_viewer=show_viewer,
            max_episode_steps=max_episode_steps,
            control_mode=control_mode,
            **kwargs,
        )

    @property
    def placement_groups(self) -> PlacementGroups:
        """Lemon and boundary blocks grouped together, target independent."""
        return (("lemon", "left boundary block", "right boundary block"), "target area")

    def _add_custom_entities(self) -> None:
        """Add lemon, boundary blocks, and target area."""
        coacd_options = gs.options.CoacdOptions(
            threshold=0.01, preprocess_resolution=80, max_convex_hull=20, decimate=True
        )

        # Left boundary block
        left_block = self._scene.scene.add_entity(
            gs.morphs.Box(
                pos=(0.40, -0.031 - 0.025, 0.785 + 0.075),
                euler=(0.0, 0.0, 0.0),
                size=(0.14, 0.05, 0.2),
                fixed=False,
                collision=True,
            ),
            material=gs.materials.Rigid(rho=500.0, friction=1.0),
            surface=gs.surfaces.Rough(color=(0.6, 0.6, 0.6), double_sided=False),
        )
        self._entities["left boundary block"] = {
            "entity": left_block,
        }

        # Right boundary block
        right_block = self._scene.scene.add_entity(
            gs.morphs.Box(
                pos=(0.40, 0.031 + 0.025, 0.785 + 0.075),
                euler=(0.0, 0.0, 0.0),
                size=(0.14, 0.05, 0.2),
                fixed=False,
                collision=True,
            ),
            material=gs.materials.Rigid(rho=500.0, friction=1.0),
            surface=gs.surfaces.Rough(color=(0.6, 0.6, 0.6), double_sided=False),
        )
        self._entities["right boundary block"] = {
            "entity": right_block,
        }

        # Target area
        target = self._scene.scene.add_entity(
            gs.morphs.Box(
                pos=(0.60, 0.00, 0.7605),
                euler=(0.0, 0.0, 0.0),
                size=(0.12, 0.10, 0.001),
                fixed=True,
                collision=False,
            ),
            material=gs.materials.Rigid(rho=100.0, friction=0.5),
            surface=gs.surfaces.Default(
                color=(0.1, 0.8, 0.1), roughness=0.9, ior=1.4, double_sided=True, vis_mode="visual"
            ),
        )
        self._entities["target area"] = {
            "entity": target,
        }

        # Lemon (mesh)
        lemon = self._scene.scene.add_entity(
            gs.morphs.Mesh(
                coacd_options=coacd_options,
                file=get_asset_path(
                    "blender_kit/c45b108b-2163-469c-8ed4-dcb82260d83f/obj.glb",
                    pattern_is_dir=False,
                ),
                scale=0.6,
                pos=(0.40, 0.0, 0.76064 + 0.019),
                euler=(0.0, 0.0, 0.0),
                fixed=False,
                collision=True,
                parse_glb_with_zup=True,
            ),
            material=gs.materials.Rigid(rho=1200.0, friction=0.8),
            surface=gs.surfaces.Rough(double_sided=True),
        )
        self._entities["lemon"] = {
            "entity": lemon,
        }

    def _check_success(self) -> torch.Tensor:
        """Check if task is successful: lemon on target with 80% overlap."""
        objs_info = self.collect_objs_info()

        TABLE_X_MIN, TABLE_X_MAX = 0.21, 1.00
        TABLE_Y_MIN, TABLE_Y_MAX = -0.69, 0.69
        TABLE_Z = 0.76
        Z_TOL = 0.02

        key_name = "lemon"
        target_name = "target area"

        if key_name not in objs_info or target_name not in objs_info:
            return torch.tensor([False], dtype=torch.bool, device=self._device)
        key = objs_info[key_name]
        target = objs_info[target_name]

        def get_hull2d(obj):
            hull = obj.get("convex_hull_2d", None)
            if hull is not None and len(hull) >= 3:
                pts = [(float(p[0]), float(p[1])) for p in hull]
                return pts
            b = obj.get("bounds", None)
            if b is None:
                return None
            (xmin, ymin, _), (xmax, ymax, _) = b
            return [
                (float(xmin), float(ymin)),
                (float(xmax), float(ymin)),
                (float(xmax), float(ymax)),
                (float(xmin), float(ymax)),
            ]

        def polygon_area(poly):
            if not poly or len(poly) < 3:
                return 0.0
            area = 0.0
            for i in range(len(poly)):
                x1, y1 = poly[i]
                x2, y2 = poly[(i + 1) % len(poly)]
                area += x1 * y2 - x2 * y1
            return abs(area) * 0.5

        def ensure_ccw(poly):
            signed = 0.0
            for i in range(len(poly)):
                x1, y1 = poly[i]
                x2, y2 = poly[(i + 1) % len(poly)]
                signed += x1 * y2 - x2 * y1
            if signed < 0:
                return list(reversed(poly))
            return poly

        def point_in_table_xy(p):
            x, y = p
            return (TABLE_X_MIN - 1e-4) <= x <= (TABLE_X_MAX + 1e-4) and (TABLE_Y_MIN - 1e-4) <= y <= (
                TABLE_Y_MAX + 1e-4
            )

        def hull_inside_table(poly):
            if not poly:
                return False
            return all(point_in_table_xy(p) for p in poly)

        def cross(ax, ay, bx, by):
            return ax * by - ay * bx

        def line_intersection(p, r, q, svec):
            rxs = cross(r[0], r[1], svec[0], svec[1])
            if abs(rxs) < 1e-12:
                return None
            qp = (q[0] - p[0], q[1] - p[1])
            t = cross(qp[0], qp[1], svec[0], svec[1]) / rxs
            return (p[0] + t * r[0], p[1] + t * r[1])

        def is_inside(p, a, b):
            return cross(b[0] - a[0], b[1] - a[1], p[0] - a[0], p[1] - a[1]) >= -1e-9

        def sutherland_hodgman(subject, clip):
            if not subject or not clip:
                return []
            output = subject[:]
            for i in range(len(clip)):
                cp1 = clip[i]
                cp2 = clip[(i + 1) % len(clip)]
                input_list = output
                output = []
                if not input_list:
                    break
                s = input_list[-1]
                for e in input_list:
                    if is_inside(e, cp1, cp2):
                        if not is_inside(s, cp1, cp2):
                            inter = line_intersection(
                                s, (e[0] - s[0], e[1] - s[1]), cp1, (cp2[0] - cp1[0], cp2[1] - cp1[1])
                            )
                            if inter is not None:
                                output.append(inter)
                        output.append(e)
                    elif is_inside(s, cp1, cp2):
                        inter = line_intersection(
                            s, (e[0] - s[0], e[1] - s[1]), cp1, (cp2[0] - cp1[0], cp2[1] - cp1[1])
                        )
                        if inter is not None:
                            output.append(inter)
                    s = e
            return output

        key_hull = get_hull2d(key)
        target_hull = get_hull2d(target)
        if key_hull is None or target_hull is None or len(key_hull) < 3 or len(target_hull) < 3:
            return torch.tensor([False], dtype=torch.bool, device=self._device)
        key_hull = ensure_ccw(key_hull)
        target_hull = ensure_ccw(target_hull)

        key_bounds = key.get("bounds", None)
        if key_bounds is None:
            kpos = key.get("pos", None)
            if kpos is None:
                return torch.tensor([False], dtype=torch.bool, device=self._device)
            on_table = (kpos[2] - TABLE_Z) <= 0.03
        else:
            z_min = float(key_bounds[0][2])
            on_table = abs(z_min - TABLE_Z) <= Z_TOL

        key_on_table_xy = hull_inside_table(key_hull)
        target_on_table_xy = hull_inside_table(target_hull)
        if not (key_on_table_xy and target_on_table_xy):
            return torch.tensor([False], dtype=torch.bool, device=self._device)

        key_area = polygon_area(key_hull)
        if key_area <= 1e-8:
            return torch.tensor([False], dtype=torch.bool, device=self._device)
        inter_poly = sutherland_hodgman(key_hull, target_hull)
        overlap_area = polygon_area(inter_poly) if len(inter_poly) >= 3 else 0.0
        overlap_fraction = overlap_area / key_area

        return torch.tensor([on_table and overlap_fraction >= 0.8], dtype=torch.bool, device=self._device)

    def get_reward(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute reward: sparse success signal."""
        success = self._check_success()
        reward = success.float()
        return reward, {"success": reward}
