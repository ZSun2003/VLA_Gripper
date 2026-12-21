import numpy as np
from stable_baselines3.common.vec_env import VecNormalize

class BookVecNormalize(VecNormalize):
    def __init__(self, venv, *args, **kwargs):
        super().__init__(venv, *args, **kwargs)
        names = self.venv.get_attr("contract")[0]["observation_names"]
        self.raw_observation_indices = [index for index, name in enumerate(names) if name == "lidar_thickness_m"]

    def normalize_obs(self, obs):
        obs = np.asarray(obs)
        normalized = super().normalize_obs(obs)
        if self.raw_observation_indices:
            normalized[..., self.raw_observation_indices] = obs[..., self.raw_observation_indices]
        return normalized
