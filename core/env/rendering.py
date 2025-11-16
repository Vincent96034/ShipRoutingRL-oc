# core/rl/rendering.py
from __future__ import annotations

import math
import logging
from typing import Protocol, List

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.collections import LineCollection


try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    _CARTOPY_AVAILABLE = True
except ModuleNotFoundError:
    _CARTOPY_AVAILABLE = False

from core.common.types import Step
from core.env_config import EnvConfig
from core.utils import setup_logging


setup_logging()
logger = logging.getLogger(__name__)

if not _CARTOPY_AVAILABLE:
    logger.warning(
        "Cartopy not available. Coastlines and land features will not be rendered."
    )


class Renderer(Protocol):
    """Protocol for rendering environments."""

    is_setup: bool

    def __init__(self, **kwargs): ...
    def setup(self): ...
    def render_frame(self, trajectory: List[Step]): ...
    def close(self): ...


class EmptyRenderer(Renderer):
    """A no-op renderer that does nothing."""

    def __init__(self, **kwargs):
        """
        Initialize the EmptyRenderer.

        Args:
            config (EnvConfig): Environment configuration
            **kwargs: Additional renderer options
        """
        self.is_setup = True

    def setup(self):
        """No setup required for EmptyRenderer."""
        pass

    def render_frame(self, trajectory: List[Step]):
        """No rendering for EmptyRenderer."""
        pass

    def close(self):
        """No cleanup required for EmptyRenderer."""
        pass


class SimpleMapRenderer:
    """Renderer for visualizing ship routing in the North Sea."""

    is_setup: bool = False

    def __init__(self, config: EnvConfig, ion: bool = True, **kwargs):
        """
        Initialize the renderer with environment configuration.

        Args:
            config (EnvConfig): Environment configuration
            **kwargs: Additional renderer options
        """
        self.config = config
        self.ion = ion
        self.fig = None
        self.ax = None
        self.info_text = None
        self.path_line = None
        self.current_pos = None
        self.arrow = None

        # Default options with potential overrides
        self.options = {
            "figsize": (12, 10),
            "margin_degrees_lat": 0.1,
            "margin_degrees_lon": 0.1,
            "dpi": 100,
            "animation_interval": 1000 / self.config.metadata.get("render_fps", 4)
            if hasattr(self.config, "metadata")
            else 250,
            "map_style": "natural_earth",
            "path_color": "blue",
            "path_width": 2,
            "current_pos_color": "red",
            "current_pos_size": 100,
            "arrow_color": "green",
            "arrow_length": 0.5,
            "info_fontsize": 10,
        }
        # Update with any provided kwargs
        self.options.update(kwargs)

        # Map boundaries (with margin)
        self.lat_min = self.config.state.min_lat - self.options["margin_degrees_lat"]
        self.lat_max = self.config.state.max_lat + self.options["margin_degrees_lat"]
        self.lon_min = self.config.state.min_lon - self.options["margin_degrees_lon"]
        self.lon_max = self.config.state.max_lon + self.options["margin_degrees_lon"]

        logger.debug(
            f"MapRenderer initialized with boundaries: lat [{self.lat_min}, {self.lat_max}], lon [{self.lon_min}, {self.lon_max}]"
        )

    def setup(self):
        """Set up the rendering environment if not already set up."""
        if self.is_setup:
            return
        if self.ion:
            plt.ion()

        logger.debug("Setting up MapRenderer...")
        self.fig = plt.figure(figsize=self.options["figsize"], dpi=self.options["dpi"])

        # Use PlateCarree projection which is suitable for marine navigation
        self.ax = plt.axes(projection=ccrs.PlateCarree())

        # Set map boundaries
        self.ax.set_extent(
            [self.lon_min, self.lon_max, self.lat_min, self.lat_max],
            crs=ccrs.PlateCarree(),
        )

        # Add map features
        self.ax.add_feature(cfeature.LAND, facecolor="lightgray")
        self.ax.add_feature(cfeature.OCEAN, facecolor="lightblue")
        self.ax.add_feature(cfeature.COASTLINE, edgecolor="gray")
        self.ax.add_feature(cfeature.BORDERS, linestyle=":")

        # Add gridlines
        gl = self.ax.gridlines(
            draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle=":"
        )
        gl.top_labels = False
        gl.right_labels = False

        # Draw start and end points
        start_coords = self.config.state.start_coords_deg
        end_coords = self.config.state.end_coords_deg

        self.ax.plot(
            start_coords.lon,
            start_coords.lat,
            "go",
            markersize=10,
            transform=ccrs.PlateCarree(),
            label="Start",
        )
        self.ax.plot(
            end_coords.lon,
            end_coords.lat,
            "mo",
            markersize=10,
            transform=ccrs.PlateCarree(),
            label="Destination",
        )

        # Draw destination threshold circle
        threshold_circle = plt.Circle(
            (end_coords.lon, end_coords.lat),
            self.config.state.destination_threshold_km
            / 111,  # Convert km to approx degrees
            color="m",
            fill=False,
            alpha=0.5,
            transform=ccrs.PlateCarree(),
        )
        self.ax.add_patch(threshold_circle)

        # Initialize empty path line
        (self.path_line,) = self.ax.plot(
            [],
            [],
            "b-",
            linewidth=self.options["path_width"],
            transform=ccrs.PlateCarree(),
            label="Path",
        )

        # Initialize current position marker
        self.current_pos = self.ax.scatter(
            [],
            [],
            s=self.options["current_pos_size"],
            color=self.options["current_pos_color"],
            transform=ccrs.PlateCarree(),
            label="Current",
        )

        # Initialize direction arrow (will be updated in render_frame)
        self.arrow = None

        # Add information text area
        self.info_text = self.fig.text(
            0.05, 0.05, "", fontsize=self.options["info_fontsize"]
        )

        # Add legend
        legend_elements = [
            mlines.Line2D([], [], color="blue", marker=None, label="Path"),
            mlines.Line2D(
                [], [], color="green", marker="o", linestyle="None", label="Start"
            ),
            mlines.Line2D(
                [],
                [],
                color="magenta",
                marker="o",
                linestyle="None",
                label="Destination",
            ),
            mlines.Line2D(
                [],
                [],
                color="red",
                marker="o",
                linestyle="None",
                label="Current Position",
            ),
        ]
        self.ax.legend(handles=legend_elements, loc="upper left")

        # Set title
        self.ax.set_title("Ship Routing Simulation in North Sea")

        # Mark as setup
        self.is_setup = True
        logger.debug("MapRenderer setup complete")
        if self.ion:
            self.fig.show()

    def render_frame(self, trajectory: List[Step]):
        """
        Render a frame with the current trajectory.

        Args:
            trajectory (List[Step]): List of Steps representing the ship's trajectory
        """
        if not self.is_setup:
            self.setup()

        if not trajectory:
            logger.warning("No trajectory data to render")
            return

        # Extract path coordinates
        lats = []
        lons = []
        for step in trajectory:
            coords_deg = step.state.current_coords_rad.to_deg()
            lats.append(coords_deg.lat)
            lons.append(coords_deg.lon)

        # Update path line
        self.path_line.set_data(lons, lats)

        # Update current position
        current_step = trajectory[-1]
        current_coords_deg = current_step.state.current_coords_rad.to_deg()
        self.current_pos.set_offsets([[current_coords_deg.lon, current_coords_deg.lat]])

        # Update direction arrow if we have action data
        if hasattr(current_step, "action") and current_step.action is not None:
            # Remove previous arrow if exists
            if self.arrow is not None:
                self.arrow.remove()

            # Create new arrow showing heading
            heading_rad = math.radians(current_step.action.heading_deg)
            speed_mps = current_step.action.speed_mps

            # Scale arrow length based on speed
            arrow_length = self.options["arrow_length"] * (
                speed_mps / 10.0
            )  # Normalize to typical ship speed

            # Calculate arrow endpoint
            dx = arrow_length * math.sin(heading_rad)
            dy = arrow_length * math.cos(heading_rad)

            self.arrow = self.ax.arrow(
                current_coords_deg.lon,
                current_coords_deg.lat,
                dx,
                dy,
                head_width=0.1,
                head_length=0.15,
                fc=self.options["arrow_color"],
                ec=self.options["arrow_color"],
                transform=ccrs.PlateCarree(),
            )

        # Update information text
        info_str = f"Step: {current_step.t}\n"

        if hasattr(current_step, "reward") and current_step.reward is not None:
            info_str += f"Reward: {current_step.reward:.2f}\n"

        if (
            hasattr(current_step, "total_fuel_consumed_kg")
            and current_step.total_fuel_consumed_kg is not None
        ):
            info_str += f"Fuel: {current_step.total_fuel_consumed_kg:.2f} kg\n"

        if hasattr(current_step, "action") and current_step.action is not None:
            info_str += f"Speed: {current_step.action.speed_mps:.2f} m/s\n"
            info_str += f"Heading: {current_step.action.heading_deg:.1f}°\n"

        # Include environmental data if available
        if (
            hasattr(current_step, "data")
            and current_step.data is not None
            and "environment" in current_step.data
        ):
            env_data = current_step.data["environment"]
            if isinstance(env_data, dict):
                for key, value in env_data.items():
                    if key in ["wind_speed", "wave_height", "current_speed"]:
                        info_str += f"{key.replace('_', ' ').title()}: {value:.2f}\n"

        # Include total fuel consumed if available
        if hasattr(current_step, "total_fuel_consumed_kg"):
            total_fuel = sum(
                step.total_fuel_consumed_kg
                for step in trajectory
                if step.total_fuel_consumed_kg is not None
            )
            info_str += f"Total Fuel: {total_fuel:.2f} kg\n"
        else:
            info_str += "Total Fuel: N/A\n"

        # Include total reward if available
        if hasattr(current_step, "reward"):
            total_reward = sum(
                step.reward for step in trajectory if step.reward is not None
            )
            info_str += f"Total Reward: {total_reward:.2f}\n"
        else:
            info_str += "Total Reward: N/A\n"

        # include total time taken if available
        total_time = sum(
            step.action.delta_t_hours
            for step in trajectory
            if step.action is not None and step.action.delta_t_hours is not None
        )
        info_str += f"Total Time: {total_time:.2f} hours\n"

        # Include reward components if available
        if (
            hasattr(current_step, "data")
            and current_step.data is not None
            and "reward_components" in current_step.data
        ):
            rc = current_step.data["reward_components"]
            info_str += "\nReward Components:\n"
            for key, value in rc.items():
                info_str += f"  {key}: {value:.2f}\n"

        self.info_text.set_text(info_str)

        # Refresh the figure
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        if plt.isinteractive():
            plt.pause(0.001)  # Small pause to allow GUI to update

    def close(self):
        """Close the renderer and clean up resources."""
        if self.fig is not None:
            plt.ioff()
            plt.close(self.fig)
            self.fig = None
            self.ax = None
            self.is_setup = False
            logger.debug("MapRenderer closed")


class RichMapRenderer:
    """Renderer for visualising ship routing in the North Sea with
    top-row fuel & speed plots, middle map, bottom text panel."""

    is_setup: bool = False

    def __init__(self, config, ion: bool = True, **kwargs):
        self.config = config
        self.ion = ion
        self.fig = None
        self.ax = None
        self.fuel_ax = None
        self.speed_ax = None
        self.text_ax = None

        self.path_coll = None
        self.current_pos = None
        self.arrow = None
        self.fuel_line = None
        self.speed_line = None
        self.info_step = None
        self.info_episode = None
        self.info_reward = None

        self.options = {
            # figure & dpi
            "figsize": (12, 10),
            "dpi": 100,
            # map margins
            "margin_degrees_lat": 0.1,
            "margin_degrees_lon": 0.1,
            # path styling
            "path_width": 2,
            "path_cmap": "viridis",
            # current‐pos dot
            "current_pos_size": 100,
            "current_pos_color": "red",
            # heading arrow
            "arrow_color": "green",
            "arrow_length": 0.5,
            # text fontsize
            "info_fontsize": 9,
            # pause interval
            "animation_interval": 1000
            / (
                config.metadata.get("render_fps", 4)
                if hasattr(config, "metadata")
                else 4
            ),
        }
        self.options.update(kwargs)

        # compute map bounds once
        self.lat_min = config.state.min_lat - self.options["margin_degrees_lat"]
        self.lat_max = config.state.max_lat + self.options["margin_degrees_lat"]
        self.lon_min = config.state.min_lon - self.options["margin_degrees_lon"]
        self.lon_max = config.state.max_lon + self.options["margin_degrees_lon"]

    def setup(self):
        """One-time figure + axes creation via GridSpec."""
        if self.is_setup:
            return
        if self.ion:
            plt.ion()
        self.fig = plt.figure(figsize=self.options["figsize"], dpi=self.options["dpi"])

        # 3 rows, 2 cols: [fuel | speed] / [ map (span 2) ] / [ text (span 2) ]
        gs = self.fig.add_gridspec(
            3,
            2,
            height_ratios=[1, 4, 1],
            width_ratios=[1, 1],
            hspace=0.3,
            wspace=0.3,
        )

        # ─── Top left: Fuel plot ────────────────────────────────────────────
        self.fuel_ax = self.fig.add_subplot(gs[0, 0])
        self.fuel_ax.set_title("Fuel / step", fontsize=8, pad=2)
        self.fuel_ax.set_xlabel("step", fontsize=7)
        self.fuel_ax.set_ylabel("kg", fontsize=7)
        self.fuel_ax.tick_params(labelsize=7)
        (self.fuel_line,) = self.fuel_ax.plot([], [], lw=1, marker="o", markersize=3)

        # ─── Top right: Speed plot ──────────────────────────────────────────
        self.speed_ax = self.fig.add_subplot(gs[0, 1])
        self.speed_ax.set_title("Speed / step", fontsize=8, pad=2)
        self.speed_ax.set_xlabel("step", fontsize=7)
        self.speed_ax.set_ylabel("m/s", fontsize=7)
        self.speed_ax.tick_params(labelsize=7)
        (self.speed_line,) = self.speed_ax.plot([], [], lw=1, marker="o", markersize=3)

        # ─── Middle row (span both cols): Map ──────────────────────────────
        self.ax = self.fig.add_subplot(gs[1, :], projection=ccrs.PlateCarree())
        self.ax.set_extent(
            [self.lon_min, self.lon_max, self.lat_min, self.lat_max],
            crs=ccrs.PlateCarree(),
        )
        # map features
        self.ax.add_feature(cfeature.LAND, facecolor="lightgray")
        self.ax.add_feature(cfeature.OCEAN, facecolor="lightblue")
        self.ax.add_feature(cfeature.COASTLINE, edgecolor="gray")
        self.ax.add_feature(cfeature.BORDERS, linestyle=":")
        gl = self.ax.gridlines(
            draw_labels=True, linewidth=0.5, color="gray", alpha=0.5, linestyle=":"
        )
        gl.top_labels = False
        gl.right_labels = False

        # start & dest
        s_deg = self.config.state.start_coords_deg
        e_deg = self.config.state.end_coords_deg
        self.ax.plot(
            s_deg.lon,
            s_deg.lat,
            "go",
            markersize=10,
            transform=ccrs.PlateCarree(),
            label="Start",
        )
        self.ax.plot(
            e_deg.lon,
            e_deg.lat,
            "mo",
            markersize=10,
            transform=ccrs.PlateCarree(),
            label="Destination",
        )
        # destination threshold
        circle = plt.Circle(
            (e_deg.lon, e_deg.lat),
            self.config.state.destination_threshold_km / 111,
            color="m",
            fill=False,
            alpha=0.5,
            transform=ccrs.PlateCarree(),
        )
        self.ax.add_patch(circle)

        # coloured path (LineCollection)
        self.path_coll = LineCollection(
            [],
            linewidths=self.options["path_width"],
            cmap=self.options["path_cmap"],
            norm=mpl.colors.Normalize(),
            transform=ccrs.PlateCarree(),
        )
        self.ax.add_collection(self.path_coll)

        # current position
        self.current_pos = self.ax.scatter(
            [],
            [],
            s=self.options["current_pos_size"],
            color=self.options["current_pos_color"],
            transform=ccrs.PlateCarree(),
            label="Current",
        )

        # legend + title
        legend_elems = [
            mlines.Line2D([], [], color="blue", label="Path"),
            mlines.Line2D(
                [], [], color="green", marker="o", linestyle="None", label="Start"
            ),
            mlines.Line2D(
                [],
                [],
                color="magenta",
                marker="o",
                linestyle="None",
                label="Destination",
            ),
            mlines.Line2D(
                [], [], color="red", marker="o", linestyle="None", label="Current"
            ),
        ]
        self.ax.legend(handles=legend_elems, loc="upper left")
        self.ax.set_title("Ship Routing Simulation – North Sea")

        # ─── Bottom row (span both cols): Text panel ────────────────────────
        self.text_ax = self.fig.add_subplot(gs[2, :])
        self.text_ax.axis("off")
        fs = self.options["info_fontsize"]
        self.info_step = self.text_ax.text(
            0.02, 0.90, "", transform=self.text_ax.transAxes, va="top", fontsize=fs
        )
        self.info_episode = self.text_ax.text(
            0.35, 0.90, "", transform=self.text_ax.transAxes, va="top", fontsize=fs
        )
        self.info_reward = self.text_ax.text(
            0.68, 0.90, "", transform=self.text_ax.transAxes, va="top", fontsize=fs
        )

        self.is_setup = True
        logger.debug("SimpleMapRenderer setup complete")
        if self.ion:
            self.fig.show()

    def render_frame(self, trajectory: List):
        """Update the two plots, the map, and the text."""
        if not self.is_setup:
            self.setup()
        if not trajectory:
            logger.warning("No trajectory to render")
            return

        # ─── Build lons/lats + speed per step ───────────────────────────────
        lats, lons, speeds = [], [], []
        for step in trajectory:
            cd = step.state.current_coords_rad.to_deg()
            lats.append(cd.lat)
            lons.append(cd.lon)
            speeds.append(step.action.speed_mps if step.action else 0.0)

        # ─── Update coloured path ───────────────────────────────────────────
        if len(lats) > 1:
            segs = [
                ((lons[i], lats[i]), (lons[i + 1], lats[i + 1]))
                for i in range(len(lats) - 1)
            ]
            self.path_coll.set_segments(segs)
            arr = np.asarray(speeds[1:])
            self.path_coll.set_array(arr)
            if arr.size:
                self.path_coll.norm.vmin = arr.min()
                self.path_coll.norm.vmax = arr.max()

        # ─── Current position + heading arrow ──────────────────────────────
        cur = trajectory[-1]
        cd = cur.state.current_coords_rad.to_deg()
        self.current_pos.set_offsets([[cd.lon, cd.lat]])

        # remove stale arrow
        if self.arrow is not None:
            self.arrow.remove()
            self.arrow = None
        # draw new if action present
        if cur.action:
            hr = math.radians(cur.action.heading_deg)
            length = self.options["arrow_length"] * (cur.action.speed_mps / 10.0)
            dx, dy = length * math.sin(hr), length * math.cos(hr)
            self.arrow = self.ax.arrow(
                cd.lon,
                cd.lat,
                dx,
                dy,
                head_width=0.1,
                head_length=0.15,
                fc=self.options["arrow_color"],
                ec=self.options["arrow_color"],
                transform=ccrs.PlateCarree(),
                zorder=5,
            )

        # ─── Update fuel plot ───────────────────────────────────────────────
        xs = list(range(len(trajectory)))
        ys_fuel = [s.fuel_consumed for s in trajectory]
        self.fuel_line.set_data(xs, ys_fuel)
        self.fuel_ax.relim()
        self.fuel_ax.autoscale_view()

        # ─── Update speed plot ──────────────────────────────────────────────
        ys_speed = speeds
        self.speed_line.set_data(xs, ys_speed)
        self.speed_ax.relim()
        self.speed_ax.autoscale_view()

        # ─── Update text panel ──────────────────────────────────────────────
        # STEP
        if cur.action:
            speed_s = f"{cur.action.speed_mps:6.2f} m/s"
            head_s = f"{cur.action.heading_deg:5.1f}°"
            dt_s = f"{cur.action.delta_t_hours:.2f} h"
        else:
            speed_s = head_s = dt_s = "--"
        step_txt = (
            f"STEP {cur.t}\n"
            f"  speed   {speed_s}\n"
            f"  heading {head_s}\n"
            f"  fuel    {cur.fuel_consumed:6.2f} kg\n"
            f"  Δt      {dt_s}"
        )

        # EPISODE totals
        tot_fuel = sum(s.fuel_consumed for s in trajectory)
        tot_time = sum(
            (s.action.delta_t_hours if s.action else 0.0) for s in trajectory
        )
        tot_dist = sum(s.distance_travelled for s in trajectory)

        epi_txt = (
            "EPISODE\n"
            f"  steps     {len(trajectory)}\n"
            f"  fuel      {tot_fuel:8.2f} kg\n"
            f"  time      {tot_time:8.2f} h\n"
            f"  distance  {tot_dist:8.2f} km\n"
        )

        # REWARD
        step_r = cur.reward_components.total()
        cum_r = sum(s.reward for s in trajectory)
        comp = cur.reward_components

        # Cumulative components
        cum_fuel = sum(s.reward_components.fuel for s in trajectory)
        cum_time = sum(s.reward_components.time for s in trajectory)
        cum_dest = sum(s.reward_components.destination for s in trajectory)
        cum_step = sum(s.reward_components.step for s in trajectory)
        cum_overdue = sum(s.reward_components.overdue for s in trajectory)

        rew_txt = (
            "REWARD\n"
            f"  step   {step_r:7.2f} (Σ {cum_r:7.2f})\n"
            "  components:\n"
            f"   ▸ fuel {comp.fuel:6.2f}   (Σ {cum_fuel:7.2f})\n"
            f"   ▸ time {comp.time:6.2f}   (Σ {cum_time:7.2f})\n"
            f"   ▸ step {comp.step:6.2f}   (Σ {cum_step:7.2f})\n"
            f"   ▸ over {comp.overdue:6.2f}   (Σ {cum_overdue:7.2f})\n"
            f"   ▸ dest {comp.destination:6.2f}   (Σ {cum_dest:7.2f})\n"
            f"   ▸ coll {comp.collision:6.2f}   (Σ {comp.collision:7.2f})"
        )

        self.info_step.set_text(step_txt)
        self.info_episode.set_text(epi_txt)
        self.info_reward.set_text(rew_txt)

        # ─── Redraw everything ───────────────────────────────────────────────
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        if plt.isinteractive():
            plt.pause(self.options["animation_interval"] / 1000.0)

    def close(self):
        """Shut down the interactive figure."""
        if self.fig is not None:
            plt.ioff()
            plt.close(self.fig)
            self.fig = self.ax = None
            self.is_setup = False
            logger.debug("SimpleMapRenderer closed")


def renderer_factory(renderer_key: str | None) -> Renderer | None:
    """Returns uninitialized renderer instance based on the key."""
    if renderer_key is None:
        return None
    _map = {
        "empty": EmptyRenderer,
        "simple": SimpleMapRenderer,
        "rich": RichMapRenderer,
    }
    if renderer_key not in _map:
        raise ValueError(f"Renderer '{renderer_key}' not recognized.")
    return _map[renderer_key]
