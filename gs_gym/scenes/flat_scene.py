import genesis as gs
import torch

# Table footprint: TABLE_POS=(0.597, 0, 0.38), TABLE_SIZE=(0.85, 1.5, 0.76)
_WORK_AREA_BOUND = ((0.172, 1.022), (-0.75, 0.75), 0.73)  # ((x_min, x_max), (y_min, y_max), z_surface)

_BOUND_MARGIN = 0.05
_SOLVER_LOWER = (
    _WORK_AREA_BOUND[0][0] - _BOUND_MARGIN,
    _WORK_AREA_BOUND[1][0] - _BOUND_MARGIN,
    _WORK_AREA_BOUND[2] - _BOUND_MARGIN,
)
_SOLVER_UPPER = (
    _WORK_AREA_BOUND[0][1] + _BOUND_MARGIN,
    _WORK_AREA_BOUND[1][1] + _BOUND_MARGIN,
    _WORK_AREA_BOUND[2] + 1.5,
)


class FlatScene:
    """Flat scene implementation for Genesis environments."""

    def __init__(
        self,
        n_envs: int,
        args,  # SceneArgs
        show_viewer: bool = False,
        img_resolution: tuple[int, int] | None = None,
        enable_collision: bool = False,
        add_ground_plane: bool = False,
    ) -> None:
        self._n_envs = n_envs

        # Create Genesis scene
        # Use substeps from args (default 2; Metaworld uses 5 to match frame_skip=5)
        substeps = getattr(args, "substeps", 1)
        self._scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=args.dt,
                gravity=args.gravity,
                substeps=substeps,
            ),
            rigid_options=gs.options.RigidOptions(
                enable_collision=enable_collision,
            ),
            sph_options=gs.options.SPHOptions(
                particle_size=0.015,
                lower_bound=_SOLVER_LOWER,
                upper_bound=_SOLVER_UPPER,
            ),
            mpm_options=gs.options.MPMOptions(
                grid_density=64,
                particle_size=0.01,
                lower_bound=_SOLVER_LOWER,
                upper_bound=_SOLVER_UPPER,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(3, -1, 1.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=30,
                max_FPS=60,
            ),
            show_viewer=show_viewer,
        )

        # Add ground plane if requested
        self._plane = None
        if add_ground_plane:
            self._plane = self._scene.add_entity(gs.morphs.Plane())

    def build(self) -> None:
        """Build the scene."""
        # Use constants for env_spacing and n_envs_per_row as specified
        env_spacing = (1.0, 1.0)  # Constant spacing between environments
        n_envs_per_row = None  # Let Genesis determine optimal layout

        self._scene.build(
            n_envs=self._n_envs,
            env_spacing=env_spacing,
            n_envs_per_row=n_envs_per_row,
        )

    def reset(self, envs_idx: torch.Tensor) -> None:
        """Reset the scene for the given environments."""
        self._scene.reset(envs_idx=envs_idx)

    @property
    def scene(self):
        """The underlying Genesis scene object."""
        return self._scene

    @property
    def n_envs(self) -> int:
        """Number of environments in this scene."""
        return self._n_envs
