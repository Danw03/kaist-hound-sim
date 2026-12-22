from collections import defaultdict

import numpy as np


COLORS = ("#2368ae", "#cd5c1b", "#17816a")
LEGS = ("FL", "FR", "RL", "RR")


class History:
    """Simulation and MPC samples on their own clocks, with time on axis zero."""

    def __init__(self, record_details=False):
        self.record_details = record_details
        self.samples = defaultdict(list)
        self.min_height = np.inf
        self.max_height = -np.inf
        self.peak_tilt = 0.0
        self.peak_torque = 0.0
        self.saturated_steps = 0

    def plan(self, state, mpc, elapsed, reference, contact, arms):
        self.samples["solver_time"].append(elapsed)
        self.samples["solver_cost"].append(mpc.objective)
        self.samples["t_mpc"].append(state["time"])
        self.samples["F"].append(mpc.forces[0].copy())
        if self.record_details:
            self.samples["Xref"].append(reference)
            self.samples["contact"].append(contact[:, 0])
            self.samples["R"].append(arms[0])
            self.samples["solver_iter"].append(mpc.iterations)

    def step(self, state, mpc, measured_forces, command, applied):
        z = state["position"][2]
        self.min_height = min(z, self.min_height)
        self.max_height = max(z, self.max_height)
        self.peak_tilt = max(self.peak_tilt, np.max(np.abs(state["rpy"][:2])))
        self.peak_torque = max(self.peak_torque, np.max(np.abs(applied)))
        self.saturated_steps += int(np.any(command != applied))
        self.samples["t"].append(state["time"])
        self.samples["X"].append(mpc.get_current_state(state))
        if self.record_details:
            self.samples["measured_forces"].append(measured_forces)
            self.samples["foot_contacts"].append(state["foot_contacts"])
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

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.samples)

    @staticmethod
    def _plot_components(ax, time, values, labels, title, unit):
        for component, label in enumerate(labels):
            ax.plot(time, values[:, component], color=COLORS[component], label=label,
                    lw=1.4, marker="o" if len(time) == 1 else None)
        ax.set_title(title, loc="left", weight="bold", fontsize=12)
        ax.set_ylabel(unit)
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.2)
        ax.margins(x=0, y=0.16)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", ncol=4, frameon=False, fontsize=9)

    def _plot_states(self, axes, displacement=False):
        states = np.asarray(self.samples["X"])
        if displacement:
            states[:, 3:6] = (states[:, 3:6] - states[0, 3:6]) * 1000
        panels = [
            (3, "COM displacement" if displacement else "COM position",
             "mm" if displacement else "m", ("X", "Y", "Z")),
            (0, "Trunk attitude", "rad", ("Roll", "Pitch", "Yaw")),
            (9, "COM linear velocity", "m/s", ("$v_x$", "$v_y$", "$v_z$")),
            (6, "SRB angular velocity", "rad/s", (r"$\omega_x$", r"$\omega_y$", r"$\omega_z$")),
        ]
        for ax, (start, title, unit, labels) in zip(axes.flat, panels):
            self._plot_components(ax, self.samples["t"], states[:, start:start + 3],
                                  labels, title, unit)

    def _plot_forces(self, axes):
        # MATLAB history.F contains the first optimal force from each MPC solve.
        forces = np.asarray(self.samples["F"])
        names = ("FL (Front Left)", "FR (Front Right)", "RL (Rear Left)", "RR (Rear Right)")
        for leg, (ax, name) in enumerate(zip(axes.flat, names)):
            self._plot_components(ax, self.samples["t_mpc"], forces[:, leg],
                                  ("$F_x$", "$F_y$", "$F_z$"), name, "N")

    def plot_results(self, directory, gait, duration, show=False):
        """Save both full-run figures from visualize.m before opening the plot windows."""
        if show:
            import matplotlib.pyplot as plt
            new_figure = plt.figure
        else:
            from matplotlib.figure import Figure as new_figure

        directory.mkdir(parents=True, exist_ok=True)
        for title, filename, draw in (
            ("Robot states", "state_graphs.png", self._plot_states),
            ("MPC ground reaction forces", "force_graphs.png", self._plot_forces),
        ):
            fig = new_figure(figsize=(12, 8), layout="constrained")
            if show:
                fig.canvas.manager.set_window_title(f"KAIST Hound · {gait} · {title}")
            fig.suptitle(f"{title}   /   KAIST Hound   /   {gait}", fontsize=16, weight="bold")
            axes = fig.subplots(2, 2)
            draw(axes)
            for ax in axes.flat:
                ax.set_xlim(0, duration)
            fig.savefig(directory / filename, dpi=145)
        print(f"Results saved to {directory.resolve()}", flush=True)
        if show:
            plt.show()

    def plot(self, path, gait):
        """Optional compact comparison with the contact forces measured by MuJoCo."""
        from matplotlib.figure import Figure

        time = np.asarray(self.samples["t"])
        plan_time = np.asarray(self.samples["t_mpc"])
        measured = np.asarray(self.samples["measured_forces"])
        planned = np.asarray(self.samples["F"])
        fig = Figure(figsize=(14, 11), layout="constrained")
        fig.suptitle(f"KAIST Hound   /   ConvexMPC   /   {gait}", fontsize=17, weight="bold")
        axes = fig.subplots(4, 2)
        self._plot_states(axes[:2], displacement=gait == "stand")
        # Use the same force scale for all legs. Zoom into the final strides.
        start_time = 0 if gait == "stand" else max(0, time[-1] - 1)
        visible = measured[time >= start_time]
        lower = min(visible.min(), 0)
        upper = max(visible.max(), planned[plan_time >= start_time, :, 2].max(initial=0))
        span = max(1, upper - lower)
        for leg, (ax, name) in enumerate(zip(axes[2:].flat, LEGS)):
            self._plot_components(ax, time, measured[:, leg], ("Fx", "Fy", "Fz"),
                                  f"{name} ground reaction force", "N")
            ax.step(np.append(plan_time, time[-1]), np.append(planned[:, leg, 2], planned[-1, leg, 2]),
                    where="post", color="#353948", ls="--", lw=1.1, label="MPC Fz")
            ax.legend(loc="upper right", ncol=4, frameon=False, fontsize=9)
            ax.set_ylim(lower - 0.08 * span, upper + 0.25 * span)
            if time[-1] > 0:
                ax.set_xlim(start_time, time[-1])
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=145)
