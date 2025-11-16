# core/rl/callbacks.py
import os
import logging
from typing import Optional
import matplotlib.pyplot as plt
import pickle

# from PIL import Image as PILImage
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import TensorBoardOutputFormat

from core.common.types import RewardComponents
from core.utils import setup_logging
from core.env.rendering import Renderer

setup_logging()
logger = logging.getLogger(__name__)  # Standard logger


class CustomMetricsCallback(BaseCallback):
    def __init__(
        self,
        snapshot_freq_episodes: int = 50,
        verbose: int = 0,
        renderer: Optional[Renderer] = None,
        out_dir: str = "logs",
        save_figs: bool = False,
        save_traj: bool = True,
    ):
        super().__init__(verbose)
        self.snapshot_freq_episodes = snapshot_freq_episodes
        self.episode_count = 0
        self.renderer = renderer
        self.out_dir = out_dir
        self.save_figs = save_figs
        self.save_traj = save_traj

    def _on_step(self) -> bool:
        for i, done in enumerate(self.locals["dones"]):
            if done:
                self.episode_count += 1
                info = self.locals["infos"][i]  # Info from the env that just finished

                self.logger.record(
                    "episode_metrics/step_total", info.get("ep_step_total")
                )
                self.logger.record(
                    "episode_metrics/fuel_total_kg", info.get("ep_fuel_total_kg")
                )
                self.logger.record(
                    "episode_metrics/time_total_hours", info.get("ep_time_total_hours")
                )
                self.logger.record(
                    "episode_metrics/distance_total_km",
                    info.get("ep_distance_total_km"),
                )
                self.logger.record(
                    "episode_metrics/ep_reward_total", info.get("ep_reward_total")
                )
                self.logger.record(
                    "episode_metrics/ep_mean_speed_mps", info.get("ep_mean_speed_mps")
                )

                acc_rc = info.get("ep_reward_comp_total")
                if isinstance(acc_rc, RewardComponents):
                    self.logger.record("reward_components_ep/fuel_total", acc_rc.fuel)
                    self.logger.record("reward_components_ep/time_total", acc_rc.time)
                    self.logger.record("reward_components_ep/step_total", acc_rc.step)
                    self.logger.record(
                        "reward_components_ep/overdue_total", acc_rc.overdue
                    )
                    self.logger.record(
                        "reward_components_ep/destination_total", acc_rc.destination
                    )
                    self.logger.record(
                        "reward_components_ep/collision_total", acc_rc.collision
                    )

                # Log route snapshot
                if (
                    (self.renderer is not None)
                    and (self.snapshot_freq_episodes > 0)
                    and (self.episode_count % self.snapshot_freq_episodes == 0)
                ):
                    traj = info.get("trajectory", None)
                    if traj is None:
                        logger.warning("No trajectory found in info; skipping snapshot")
                    else:
                        plt.ioff()

                        # 1) render into the renderer’s figure
                        self.renderer.render_frame(traj)
                        fig = self.renderer.fig

                        # 2) save to disk
                        if self.save_figs:
                            try:
                                fname = os.path.join(
                                    self.out_dir,
                                    f"trajectory_env{i}_ep{self.episode_count:04d}.png",
                                )
                                os.makedirs(self.out_dir, exist_ok=True)
                                logger.debug(f"Saving trajectory snapshot to {fname}")
                                fig.savefig(fname, dpi=150)
                                if self.verbose > 0:
                                    print(f"Saved trajectory snapshot → {fname}")
                            except Exception as e:
                                logger.warning(
                                    f"Could not save trajectory snapshot: {e}"
                                )

                        # 3) log into TensorBoard
                        try:
                            tb_writer = None
                            for fmt in self.logger.output_formats:
                                if isinstance(fmt, TensorBoardOutputFormat):
                                    tb_writer = fmt.writer
                                    break
                            if tb_writer is None:
                                logger.warning(
                                    "No TensorBoardOutputFormat found; skipping TB log"
                                )
                            else:
                                logger.debug(
                                    f"Logging trajectory to TensorBoard at step {self.episode_count}"
                                )
                                tb_writer.add_figure(
                                    f"trajectory/env{i}", fig, self.episode_count
                                )

                        except Exception as e:
                            logger.warning(f"Could not write to TB: {e}")

                        try:
                            # 4) close the figure
                            plt.close(fig)
                            self.renderer.close()
                        except Exception as e:
                            logger.warning(f"Could not close figure: {e}")

                        if self.save_traj:
                            try:
                                # 5) save the trajectory as a pickled object
                                traj_fname = os.path.join(
                                    self.out_dir,
                                    f"trajectory_env{i}_ep{self.episode_count:04d}.pkl",
                                )
                                with open(traj_fname, "wb") as f:
                                    pickle.dump(traj, f)
                                logger.debug(f"Saved trajectory to {traj_fname}")
                            except Exception as e:
                                logger.warning(f"Could not save trajectory pickle: {e}")
                                print(f"Could not save trajectory pickle: {e}")
                                continue

        return True
