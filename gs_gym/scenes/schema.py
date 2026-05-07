from typing import Literal

from pydantic import BaseModel

from gs_gym.schemas.base_types import genesis_pydantic_config


class SceneArgs(BaseModel):
    model_config = genesis_pydantic_config(frozen=True)

    # Scene type
    type: Literal["flat"] = "flat"

    # Scene dimensions
    size: tuple[float, float, float] = (1.0, 1.0, 0.1)
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Physics parameters
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    dt: float = 0.02
    substeps: int = 2  # Number of physics substeps per action step (like Metaworld frame_skip)

    # Visualization
    show_viewer: bool = False
    show_fps: bool = False

    # Ground plane properties
    ground_friction: float = 1.0
    ground_restitution: float = 0.0
