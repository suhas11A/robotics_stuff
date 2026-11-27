"""Proprioceptive, one-leg-at-a-time probe-before-step locomotion.

Equation (7), contact debounce, displacement-based collapse detection,
probe-around and return-to-safe behavior follow Medeiros et al. (2025),
arXiv:2510.21369. Fixed force and bounded blind foothold search are configurable
adaptations; this module does not implement the paper's TO/VFA/GRF envelope.
All positions, Jacobians and forces use world axes. Forces are ground-on-robot.
"""
from dataclasses import dataclass
import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
PROBE_OFFSETS = (
    (1, 0), (2, 0), (-1, 0), (-2, 0),
    (0, 1), (0, 2), (0, -1), (0, -2),
)


def support_triangle(feet_xy, margin=0.015):
    """Return unit-normal halfspaces A @ xy <= b, inset by margin metres."""
    points = np.asarray(feet_xy, dtype=float).reshape(3, 2)
    center = points.mean(axis=0)
    points = points[np.argsort(np.arctan2(points[:, 1]-center[1],
                                         points[:, 0]-center[0]))]
    edges = np.roll(points, -1, axis=0) - points
    v, w = points[1]-points[0], points[2]-points[0]
    area2 = v[0]*w[1]-v[1]*w[0]
    if abs(float(area2)) < 1e-5:
        raise ValueError("Degenerate support triangle")
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    bounds = np.sum(normals * points, axis=1) - margin
    if np.any(normals @ center > bounds):
        raise ValueError("Support margin leaves no usable triangle centroid")
    return normals, bounds, center


def estimate_contact_forces(go2, joint_torques):
    """Paper Eq. (7): f_i = -solve(J_i.T, tau_i - h_i), quasi-static.

    joint_torques must be measured/applied actuator torques in LEGS order,
    never a commanded GRF or simulator contact force. Singular legs return NaN.
    The approximation neglects acceleration torques, as in the paper; use it
    for slow descent/probing, not to detect contacts during fast swing motion.
    """
    tau = np.asarray(joint_torques, dtype=float).reshape(4, 3)
    h = go2.compute_bias_torques()
    forces = np.full((4, 3), np.nan)
    for i, leg in enumerate(LEGS):
        J = go2.compute_3x3_foot_Jacobian_world(leg)
        if np.linalg.cond(J) < 1e6:
            forces[i] = -np.linalg.solve(J.T, tau[i] - h[6+3*i:9+3*i])
    return forces


@dataclass
class ProbeConfig:
    force_world: tuple = (0.0, 0.0, 35.0)
    force_weight: float = 0.02
    force_tolerance: float = 5.0
    hold_time: float = 0.15
    force_timeout: float = 2.0
    contact_threshold: float = 5.0
    contact_samples: int = 3
    collapse_distance: float = 0.03
    around_radius: float = 0.025
    probe_around: bool = True
    support_margin: float = 0.015
    shift_hold: float = 0.15
    shift_timeout: float = 8.0
    swing_duration: float = 0.45
    retract_duration: float = 0.20
    max_swing_speed: float = 0.35
    clearance: float = 0.06
    around_clearance: float | None = None
    descent_speed: float = 0.025
    max_descent: float = 0.14
    max_leg_reach: float = 0.39
    max_probe_speed: float = 0.04
    stance_slip_distance: float = 0.03
    stance_slip_hold: float = 0.10
    search_spacing: float = 0.04
    search_radius: float = 0.08
    settle_time: float = 0.20
    body_height: float = 0.27
    foot_radius: float = 0.02

    def __post_init__(self):
        f = np.asarray(self.force_world, dtype=float)
        if f.shape != (3,) or not np.all(np.isfinite(f)) or f[2] <= 0:
            raise ValueError("force_world must be a finite 3D upward GRF target")
        for name in ("force_weight", "force_tolerance", "hold_time", "force_timeout",
                     "contact_threshold", "collapse_distance", "swing_duration",
                     "retract_duration", "descent_speed", "max_descent", "search_spacing",
                     "shift_timeout", "max_leg_reach", "max_swing_speed",
                     "stance_slip_distance", "stance_slip_hold"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.contact_samples < 1 or self.search_radius < 0 or self.support_margin < 0:
            raise ValueError("Invalid contact debounce, search radius or support margin")
        if self.clearance <= 0 or (self.around_clearance is not None and
                (self.around_clearance <= 0 or self.around_clearance > self.clearance)):
            raise ValueError("Clearance must be positive; around clearance cannot exceed step clearance")


@dataclass
class ProbeCommand:
    contacts: np.ndarray
    feet: np.ndarray
    foot_velocities: np.ndarray
    com: np.ndarray
    yaw: float
    active_leg: int | None
    support_A: np.ndarray | None = None
    support_b: np.ndarray | None = None
    force_target: np.ndarray | None = None
    force_weight: float = 0.0


class ProbeWalk:
    """Event-driven crawl. A step command is latched once per four-leg cycle.

    Call update at the control frequency with measured state/force and a world
    translation plus yaw increment for the next cycle. FL, FR, RL, RR move in
    order; the other legs stay in stance. Goal/navigation logic belongs to the
    caller. BLOCKED requires reset_blocked after the caller chooses a new goal.
    """
    def __init__(self, config=None):
        self.config = config or ProbeConfig()
        self.state = "IDLE"
        self.iterations = 0
        self.reason = ""
        self.active = 0
        self.initialized = False
        self._contact_count = 0
        self._good_since = None
        self.returning = False
        self.transitions = []
        self._slip_since = np.full(4, np.nan)

    def _transition(self, state, t):
        self.transitions.append((float(t), self.state, state, LEGS[self.active]))
        self.state, self.since = state, t
        self._contact_count, self._good_since = 0, None

    def _held(self, condition, t, duration):
        if not condition:
            self._good_since = None
            return False
        if self._good_since is None:
            self._good_since = t
        return t - self._good_since >= duration

    def _geometry(self, feet=None):
        other = np.arange(4) != self.active
        self.A, self.b, self.center = support_triangle(
            (self.anchors if feet is None else feet)[other, :2], self.config.support_margin)
        self.com_ref = np.r_[self.center, self.base_z]

    def _begin_leg(self, t):
        self.safe = self.anchors[self.active].copy()
        self.attempt = 0
        self.returning = False
        self._geometry()
        self._candidate()
        self._transition("SHIFT", t)

    def _candidate(self):
        self.candidate = self.targets[self.active].copy()
        self.candidate[:2] += self.offsets[self.attempt]
        self.points = [self.candidate]
        if self.config.probe_around:
            for offset in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                world_xy = self.step_rotation @ (
                    self.config.around_radius * np.asarray(offset)
                )
                self.points.append(self.candidate + np.r_[world_xy, 0.])
            self.points.append(self.candidate)
        self.point_index = 0
        self.point = self.points[0]

    def _move(self, go2, t, destination, state="MOVE", duration=None):
        self.p0 = go2.get_single_foot_state_in_world(LEGS[self.active])[0].copy()
        self.pf = np.asarray(destination, dtype=float).copy()
        # Quintic interpolation peaks at 1.875*distance/T. Slow a deep-contact
        # retraction enough to avoid saturating joints and disturbing the base.
        self.move_duration = max(duration or self.config.swing_duration,
                                 1.875*np.linalg.norm(self.pf-self.p0)/self.config.max_swing_speed)
        self._transition(state, t)

    def _hover(self, point):
        p = point.copy()
        height = self.config.clearance
        if (not self.returning and self.point_index > 0 and
                self.config.around_clearance is not None):
            height = self.config.around_clearance
        p[2] += height
        return p

    def _reject(self, go2, t, reason, stop=False):
        self.reason = reason
        self.returning = stop or self.attempt + 1 >= len(self.offsets)
        # Remove the foot first; never retry by dragging it through bad terrain.
        p = go2.get_single_foot_state_in_world(LEGS[self.active])[0].copy()
        p[2] = max(p[2], self.safe[2]) + self.config.clearance
        self._move(go2, t, p, "RETRACT", self.config.retract_duration)

    def abort(self, go2, t, reason="MPC infeasible"):
        """Cancel this cycle and return the moving foot to its last safe point."""
        if self.state in ("IDLE", "SHIFT", "BODY", "SETTLE", "BLOCKED"):
            self.reason = reason
            self._transition("BLOCKED", t)
        else:
            self._reject(go2, t, reason, stop=True)

    def reset_blocked(self):
        if self.state == "BLOCKED":
            self.state = "IDLE"
            self.reason = ""

    def update(self, go2, t, forces_world, translation_world=(0., 0.), yaw_step=0.):
        c = self.config
        feet = np.asarray(go2.get_foot_placement_in_world()).copy()
        yaw_now = float(go2.compute_com_x_vec().reshape(-1)[5])
        if not self.initialized:
            self.anchors = feet.copy()
            self.com_offset = go2.pos_com_world[:2] - feet[:, :2].mean(axis=0)
            self.base_z = c.body_height + feet[:, 2].mean() - c.foot_radius
            self.com_ref = np.r_[feet[:, :2].mean(axis=0)+self.com_offset, self.base_z]
            self.yaw_ref = yaw_now
            self.since = t
            spacing = c.search_spacing
            n = int(np.floor(c.search_radius / spacing))
            self.offsets = [np.array([0., 0.])]
            # Deterministic, bounded nearby alternatives; no terrain oracle.
            self.initialized = True

        delta = np.asarray(translation_world, dtype=float).reshape(2)
        if not np.all(np.isfinite(delta)) or not np.isfinite(yaw_step):
            raise ValueError("Step commands must be finite")
        if self.state == "IDLE":
            # Startup settling is allowed. After walking starts, verified
            # anchors must survive cycle boundaries: slip is not a new target.
            if not hasattr(self, "targets"):
                self.anchors = feet.copy()
            self.base_z = c.body_height + feet[:, 2].mean() - c.foot_radius
            self.com_ref[2] = self.base_z
        if self.state == "IDLE" and (np.linalg.norm(delta) > 1e-6 or abs(yaw_step) > 1e-6):
            center = self.anchors[:, :2].mean(axis=0)
            if not hasattr(self, "nominal_offsets"):
                cy, sy = np.cos(yaw_now), np.sin(yaw_now)
                initial_R = np.array([[cy,-sy],[sy,cy]])
                self.nominal_offsets = (self.anchors[:,:2]-center) @ initial_R
            # Keep the settled footprint shape. Repeated touchdown tracking
            # errors must not stretch or shrink the next cycle's footprint.
            cy, sy = np.cos(yaw_now+yaw_step), np.sin(yaw_now+yaw_step)
            R = np.array([[cy, -sy], [sy, cy]])
            self.targets = self.anchors.copy()
            self.targets[:, :2] = center + self.nominal_offsets @ R.T + delta
            self.yaw_goal = yaw_now + yaw_step
            self.step_rotation = R
            self.offsets = [np.zeros(2)]
            for offset in PROBE_OFFSETS:
                local_xy = c.search_spacing * np.asarray(offset)
                if np.linalg.norm(local_xy) <= c.search_radius + 1e-9:
                    self.offsets.append(R @ local_xy)
            self.active = 0
            self._begin_leg(t)

        if hasattr(self, "targets"):
            # Only verified stance feet are guarded. The moving/probing foot
            # keeps the terrain-collapse and return-to-safe state machine.
            stance = self.command(t).contacts.astype(bool)
            if self.state != "IDLE" and self.state != "BODY":
                stance[self.active] = False
            errors = np.linalg.norm(feet-self.anchors, axis=1)
            for i in range(4):
                if stance[i] and errors[i] > c.stance_slip_distance:
                    if np.isnan(self._slip_since[i]):
                        self._slip_since[i] = t
                    elif t-self._slip_since[i] >= c.stance_slip_hold:
                        raise RuntimeError(f"Stance slip on {LEGS[i]}: "
                                           f"{errors[i]*1000:.1f} mm from verified contact")
                else:
                    self._slip_since[i] = np.nan

        leg = LEGS[self.active]
        if self.state in ("SHIFT", "MOVE", "DESCEND", "PROBE", "RETRACT", "RETURN_MOVE", "FAULT_AIR"):
            # Constraints use the measured support feet, not planned footholds.
            self._geometry(feet)
        pos, vel = go2.get_single_foot_state_in_world(leg)
        f = np.asarray(forces_world).reshape(4, 3)[self.active]
        elapsed = t - self.since

        if self.state == "SHIFT":
            inside = np.all(self.A @ go2.pos_com_world[:2] <= self.b - 0.002)
            slow = np.linalg.norm(go2.vel_com_world) < 0.035
            if self._held(inside and slow, t, c.shift_hold):
                self._move(go2, t, self._hover(self.point))
            elif elapsed > c.shift_timeout:
                self.reason = "Could not shift CoM into the support triangle"
                self._transition("BLOCKED", t)
        elif self.state in ("MOVE", "RETURN_MOVE"):
            if elapsed >= self.move_duration:
                self.descent_start = self.pf.copy()
                self._transition("DESCEND", t)
        elif self.state == "DESCEND":
            contact = np.isfinite(f[2]) and f[2] > c.contact_threshold
            self._contact_count = self._contact_count + 1 if contact else 0
            if self._contact_count >= c.contact_samples:
                self.contact_position = pos.copy()
                if self.returning:
                    self.anchors[self.active] = pos.copy()
                    self._transition("BLOCKED", t)
                else:
                    self._transition("PROBE", t)
            else:
                hip = go2.current_config.base_pos + go2.R_body_to_world @ go2.get_hip_offset(leg)
                no_contact = (c.descent_speed * elapsed > c.max_descent or
                              np.linalg.norm(pos - hip) > c.max_leg_reach)
                if no_contact:
                    if self.returning:
                        self.reason += "; previous safe contact could not be recovered"
                        self._move(go2, t, self._hover(self.safe), "FAULT_AIR")
                    else:
                        self._reject(go2, t, "No contact within descent/reach limit")
        elif self.state == "PROBE":
            moved = np.linalg.norm(pos - self.contact_position) > c.collapse_distance
            delta = pos - self.contact_position
            print(
                f"{leg} attempt={self.attempt} point={self.point_index} "
                f"contact_z={self.contact_position[2]:.3f} z={pos[2]:.3f} "
                f"moved={np.linalg.norm(delta):.3f} limit={c.collapse_distance:.3f}"
            )
            if moved:
                self._reject(go2, t, "Terrain moved more than the collapse threshold")
            else:
                tracked = (np.all(np.isfinite(f)) and
                           np.linalg.norm(f - np.asarray(c.force_world)) <= c.force_tolerance and
                           np.linalg.norm(vel) < c.max_probe_speed and
                           np.all(self.A @ go2.pos_com_world[:2] <= self.b))
                if self._held(tracked, t, c.hold_time):
                    self.point_index += 1
                    if self.point_index < len(self.points):
                        self.point = self.points[self.point_index]
                        self._move(go2, t, self._hover(self.point))
                    else:
                        self.anchors[self.active] = pos.copy()
                        self.reason = ""
                        self._transition("SETTLE", t)
                elif elapsed > c.force_timeout:
                    # Unachievable force is not evidence of a weak foothold.
                    self._reject(go2, t, "Probe force/stability did not settle within tolerance")
        elif self.state == "RETRACT" and elapsed >= self.move_duration:
            if self.returning:
                self.point = self.safe.copy()
                self._move(go2, t, self._hover(self.safe), "RETURN_MOVE")
            else:
                self.attempt += 1
                self._candidate()
                self._move(go2, t, self._hover(self.point))
        elif self.state == "SETTLE" and elapsed >= c.settle_time:
            self.active += 1
            if self.active == 4:
                self.active = 3
                self.com_ref = np.r_[self.anchors[:, :2].mean(axis=0)+self.com_offset,
                                     c.body_height+self.anchors[:, 2].mean()-c.foot_radius]
                self.base_z = self.com_ref[2]
                self.yaw_ref = self.yaw_goal
                self._transition("BODY", t)
            else:
                self._begin_leg(t)
        elif self.state == "BODY":
            yaw_error = np.arctan2(np.sin(yaw_now-self.yaw_ref), np.cos(yaw_now-self.yaw_ref))
            reached = (np.linalg.norm(go2.pos_com_world-self.com_ref) < 0.025 and
                       np.linalg.norm(go2.vel_com_world) < 0.04 and abs(yaw_error) < 0.04)
            if self._held(reached, t, c.settle_time):
                self.iterations += 1
                self._transition("IDLE", t)
            elif elapsed > c.shift_timeout:
                self.reason = "Body did not settle after the four-leg cycle"
                self._transition("BLOCKED", t)

        return self.command(t)

    def command(self, t):
        c = self.config
        contacts = np.ones(4, dtype=int)
        refs = self.anchors.copy()
        velocities = np.zeros((4, 3))
        air = self.state in ("MOVE", "DESCEND", "RETRACT", "RETURN_MOVE", "FAULT_AIR")
        if air:
            contacts[self.active] = 0
            elapsed = t-self.since
            if self.state == "DESCEND":
                refs[self.active] = self.descent_start - np.array([0., 0., c.descent_speed*elapsed])
                velocities[self.active, 2] = -c.descent_speed
            else:
                s = np.clip(elapsed/self.move_duration, 0., 1.)
                blend = 10*s**3 - 15*s**4 + 6*s**5
                derivative = (30*s**2 - 60*s**3 + 30*s**4)/self.move_duration
                refs[self.active] = self.p0 + (self.pf-self.p0)*blend
                velocities[self.active] = (self.pf-self.p0)*derivative
        elif self.state == "PROBE":
            refs[self.active] = self.contact_position
        constrained = air or self.state == "PROBE"
        target = np.asarray(c.force_world) if self.state == "PROBE" else None
        return ProbeCommand(contacts, refs, velocities, self.com_ref.copy(), self.yaw_ref,
                            self.active if constrained else None,
                            self.A if constrained else None, self.b if constrained else None,
                            target, c.force_weight if target is not None else 0.)
