from typing import Literal

from pydantic import BaseModel

from gs_gym.robots.schema import ManipulatorRobotArgs
from gs_gym.scenes.schema import SceneArgs
from gs_gym.schemas.base_types import genesis_pydantic_config


class GenesisInitArgs(BaseModel):
    model_config = genesis_pydantic_config(frozen=True)
    seed: int = 42
    precision: Literal["float32", "float64"] = "float32"
    logging_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    backend: str | None = None


class CameraAttachmentArgs(BaseModel):
    """Camera attachment configuration for end-effector mounted cameras."""

    model_config = genesis_pydantic_config(frozen=True)

    link_name: str = "hand"  # Link to attach camera to
    pos_offset: tuple[float, float, float] = (0.0, 0.0, 0.05)
    euler_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


class CameraArgs(BaseModel):
    """Camera sensor configuration."""

    model_config = genesis_pydantic_config(frozen=True)

    name: str  # Camera identifier (e.g., "agentview_image")
    res: tuple[int, int] = (256, 256)
    pos: tuple[float, float, float] = (0.8, 0.0, 0.6)
    lookat: tuple[float, float, float] = (0.3, 0.0, 0.2)
    fov: float = 60.0
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    attachment: CameraAttachmentArgs | None = None  # None = static camera


class EnvArgs(BaseModel):
    model_config = genesis_pydantic_config(frozen=True, arbitrary_types_allowed=True)

    # Genesis initialization
    gs_init_args: GenesisInitArgs = GenesisInitArgs()

    # Scene configuration
    scene_args: SceneArgs

    # Robot configuration
    robot_args: ManipulatorRobotArgs

    # Objects (empty for goal reaching)
    objects_args: list = []

    # Camera configuration
    camera_args: dict[str, CameraArgs] | None = None

    # Reward configuration
    reward_args: dict[str, float] = {
        "rew_actions": 0.01,
        "rew_keypoints": 1.0,
    }

    # Observation type
    obs_type: str = "pixels_agent_pos"

    # Image resolution (default for cameras)
    img_resolution: tuple[int, int] = (256, 256)
