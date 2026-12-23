from collections import defaultdict

import numpy as np


COLORS = ("#2368ae", "#cd5c1b", "#17816a")


class History:
    """Simulation and MPC samples on their own clocks, with time on axis zero."""

    def __init__(self, ground_centers, cycle):
        self.ground_centers = ground_centers
        self.cycle = cycle
        self.samples = defaultdict(list)
        self.min_height = np.inf
        self.max_height = -np.inf
        self.peak_tilt = 0.0
        self.peak_torque = 0.0
        self.saturated_steps = 0

    def plan(self, state, mpc, elapsed, reference, contact, arms, intervals):
        self.samples["solver_time"].append(elapsed)
        self.samples["solver_cost"].append(mpc.objective)
        self.samples["t_mpc"].append(state["time"])
        self.samples["F"].append(mpc.forces[0].copy())
        self.samples["mpc_intervals"].append(intervals)
        self.samples["Xref"].append(reference)
        self.samples["contact"].append(contact[:, 0])
        self.samples["R"].append(arms[0])
        self.samples["solver_iter"].append(mpc.iterations)

    def step(self, state, mpc, legs, measured_forces, command, applied):
        z = state["position"][2]
        self.min_height = min(z, self.min_height)
        self.max_height = max(z, self.max_height)
        self.peak_tilt = max(self.peak_tilt, np.max(np.abs(state["rpy"][:2])))
        self.peak_torque = max(self.peak_torque, np.max(np.abs(applied)))
        self.saturated_steps += int(np.any(command != applied))
        self.samples["t"].append(state["time"])
        self.samples["X"].append(mpc.get_current_state(state))
        self.samples["measured_forces"].append(measured_forces)
        self.samples["foot_contacts"].append(state["foot_contacts"])
        self.samples["scheduled_contact"].append(legs.scheduled.copy())
        # Mask the last swing target once the controller switches to support.
        reference = legs.swing.reference.copy()
        reference[legs.contact] = np.nan
        self.samples["swing_reference"].append(reference)
        self.samples["foot_positions"].append(state["foot_positions_world"])
        self.samples["torque"].append(applied)

    def report(self):
        if not self.samples["solver_time"]:
            return
        times = 1000 * np.asarray(self.samples["solver_time"])
        costs = self.samples["solver_cost"]
        print(f"MPC updates={len(times)} mean={times.mean():.2f}ms "
              f"p95={np.percentile(times, 95):.2f}ms max={times.max():.2f}ms "
              f"cost_initial={costs[0]:.5g} cost_final={costs[-1]:.5g}")
        print(f"CoM z=[{self.min_height:.4f}, {self.max_height:.4f}]m "
              f"peak_roll_pitch={np.rad2deg(self.peak_tilt):.2f}deg "
              f"peak_torque={self.peak_torque:.2f}Nm saturated_steps={self.saturated_steps}")

    def _leg_plots(self, figure, directory, duration):
        from matplotlib.patches import Patch

        t = np.asarray(self.samples["t"])
        edges = np.append(t, duration)
        scheduled = np.asarray(self.samples["scheduled_contact"])
        measured = np.asarray(self.samples["foot_contacts"])
        clearance = (np.asarray(self.samples["foot_positions"])[:, :, 2] - self.ground_centers) * 1000
        target = (np.asarray(self.samples["swing_reference"])[:, :, 2] - self.ground_centers) * 1000
        windows = [(0, "Full run")]
        if duration > 4 * self.cycle:
            windows.append((duration - 3 * self.cycle, "Last 3 cycles"))

        for gait in (True, False):
            fig = figure(figsize=(12, 4.5 if gait else 7))
            axes = fig.subplots(4, len(windows), sharex="col", sharey=True, squeeze=False)
            fig.subplots_adjust(left=.1, right=.98, top=.81, bottom=.14, hspace=.18, wspace=.09)
            for col, (start, title) in enumerate(windows):
                axes[0, col].set_title(title, loc="left", fontsize=11)
                for leg, label in enumerate(("FL", "FR", "RL", "RR")):
                    ax = axes[leg, col]
                    ax.spines[:].set_visible(False)
                    ax.tick_params(length=0, colors="#586471", labelsize=9)
                    ax.set_xlim(start, duration)
                    if col == 0:
                        ax.set_ylabel(label, rotation=0, labelpad=20, va="center")
                    if gait:
                        ax.set_yticks([])
                        for y, mask, color in ((1, scheduled, COLORS[0]), (0, measured, COLORS[2])):
                            changes = np.flatnonzero(np.diff(mask[:, leg], prepend=False, append=False))
                            spans = edges[changes].reshape(-1, 2)
                            ax.broken_barh([(a, b-a) for a, b in spans], (y, .8), facecolors=color)
                        ax.set_ylim(-.1, 1.9)
                    else:
                        ax.grid(axis="y", color="#e6e9ed", linewidth=.7)
                        ax.plot(t, clearance[:, leg], color=COLORS[0], lw=1)
                        ax.plot(t, target[:, leg], color=COLORS[1], lw=1.2, ls="--")
            if gait:
                handles = [Patch(color=COLORS[0]), Patch(color=COLORS[2])]
                labels = ("Scheduled stance", "Measured contact")
            else:
                handles = axes[0, 0].lines
                labels = ("Foot clearance (mm)", "Swing reference (mm)")
            fig.legend(handles, labels, loc="upper center", ncols=2, frameon=False)
            fig.supxlabel("Time (s)", fontsize=10, y=.025)
            fig.savefig(directory / ("gait_graphs.png" if gait else "swing_graphs.png"), dpi=140)

    def save(self, directory, duration, show):
        if show:
            import matplotlib.pyplot as plt
            figure = plt.figure
        else:
            from matplotlib.figure import Figure as figure

        directory.mkdir(parents=True, exist_ok=True)
        self.report()
        np.savez_compressed(directory / "run.npz", ground_centers=self.ground_centers, **self.samples)

        states = np.asarray(self.samples["X"])[:, :12].reshape(-1, 4, 3)
        forces = np.asarray(self.samples["F"])
        panels = (
            ("state_graphs", self.samples["t"], states[:, [1, 0, 3, 2]],
             ("Position (m)", "Attitude (rad)", "Velocity (m/s)", "Angular velocity (rad/s)"),
             ("X / Roll", "Y / Pitch", "Z / Yaw")),
            ("force_graphs", self.samples["t_mpc"], forces,
             ("Front left (N)", "Front right (N)", "Rear left (N)", "Rear right (N)"),
             ("Fx", "Fy", "Fz")),
        )
        for name, time, values, titles, labels in panels:
            fig = figure(figsize=(11, 6))
            axes = fig.subplots(2, 2, sharex=True, sharey=name == "force_graphs")
            fig.subplots_adjust(left=.075, right=.98, top=.86, bottom=.13, hspace=.28, wspace=.18)
            for i, ax in enumerate(axes.flat):
                for j, color in enumerate(COLORS):
                    ax.plot(time, values[:, i, j], color=color, lw=1,
                            marker="." if len(time) == 1 else None)
                ax.set_title(titles[i], loc="left", fontsize=11)
                ax.set_xlim(0, duration)
                ax.spines[:].set_visible(False)
                ax.grid(axis="y", color="#e6e9ed", linewidth=.7)
                ax.tick_params(length=0, colors="#586471", labelsize=9)
            fig.legend(axes[0, 0].lines, labels, loc="upper center", ncols=3, frameon=False)
            fig.supxlabel("Time (s)", fontsize=10, y=.035)
            fig.savefig(directory / f"{name}.png", dpi=140)
        self._leg_plots(figure, directory, duration)
        print(f"Results saved to {directory.resolve()}")
        if show:
            plt.show()
