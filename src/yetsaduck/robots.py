"""The two robots: the walking duck (learned policy) and a wheeled one (plain formula).

Both understand the same command, so every test can run on either of them:

    command = [forward m/s, sideways m/s, turn rad/s, neck, head pitch, head yaw, head roll]
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime

from yetsaduck.scene import base_spec
from yetsaduck.upstream import policy_file

PHYSICS_DT = 0.002  # s, one MuJoCo step
PHYSICS_STEPS = 10  # physics steps per control step
CONTROL_DT = PHYSICS_DT * PHYSICS_STEPS  # 0.02 s: the policy runs at 50 Hz

FALLEN_BELOW = 0.5  # uprightness: 1 = standing straight, 0 = lying on the side


class Robot:
    """What both robots share: state, reset and a control step of 0.02 s."""

    kind = "robot"

    def __init__(self, spec: mujoco.MjSpec):
        self.model = spec.compile()
        self.model.opt.timestep = PHYSICS_DT
        self.data = mujoco.MjData(self.model)
        self.trunk = self.model.body("trunk_assembly").id
        self._up_z = self.model.sensor("upvector").adr[0] + 2
        self.command = np.zeros(7)

    # ---- state ----
    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def position(self) -> tuple[float, float]:
        return float(self.data.qpos[0]), float(self.data.qpos[1])

    @property
    def heading_deg(self) -> float:
        """Direction the robot faces. 0 = +x, positive = to the left."""
        w, _, _, z = self.data.qpos[3:7]
        return math.degrees(2 * math.atan2(z, w))

    @property
    def uprightness(self) -> float:
        return float(self.data.sensordata[self._up_z])

    @property
    def has_fallen(self) -> bool:
        return self.uprightness < FALLEN_BELOW

    # ---- control ----
    def reset(self, x: float = 0.0, y: float = 0.0, heading_deg: float = 0.0) -> None:
        """Back to the start pose. Obstacles stay where they are."""
        mocap_pos, mocap_quat = self.data.mocap_pos.copy(), self.data.mocap_quat.copy()
        self._reset_pose()
        self.data.mocap_pos[:], self.data.mocap_quat[:] = mocap_pos, mocap_quat
        half = math.radians(heading_deg) / 2
        self.data.qpos[0] += x
        self.data.qpos[1] += y
        self.data.qpos[3:7] = [math.cos(half), 0, 0, math.sin(half)]
        self.command = np.zeros(7)
        mujoco.mj_forward(self.model, self.data)

    def step(self) -> None:
        """Advance the simulation by one control step (0.02 s)."""
        raise NotImplementedError

    def _reset_pose(self) -> None:
        raise NotImplementedError

    def physics(self) -> None:
        for _ in range(PHYSICS_STEPS):
            mujoco.mj_step(self.model, self.data)


class WalkingDuck(Robot):
    """Open Duck Mini v2 with its pre-trained walking policy.

    The policy is a neural network with 101 inputs and 14 outputs. It was trained by the Open Duck
    project; this class rebuilds the inputs it expects, without the training framework (no JAX).
    """

    kind = "legs"

    ACTION_SCALE = 0.25  # network output -> joint angle (rad)
    JOINT_SPEED_SCALE = 0.05
    ACCELEROMETER_X_OFFSET = 1.3  # the policy was trained with this shift
    MAX_JOINT_SPEED = 5.24  # rad/s, limit of the real STS3215 servo
    GAIT_PERIOD = 27  # control steps per walking cycle (0.54 s)

    def __init__(
        self,
        spec: mujoco.MjSpec | None = None,
        policy: Path | str | None = None,
        feel_obstacles: bool = False,
    ):
        """
        feel_obstacles: the policy gets one "foot on the ground" signal per foot. In the original
            code it only reacts to the floor itself, so a foot on a step counts as "in the air".
            True also counts obstacles, like a real switch under the foot would.
        """
        super().__init__(spec if spec is not None else base_spec())
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1  # small network: one thread is faster and repeatable
        self._session = onnxruntime.InferenceSession(
            str(policy or policy_file()), options, providers=["CPUExecutionProvider"]
        )
        model = self.model
        joints = [model.joint(model.actuator(i).name) for i in range(model.nu)]
        self._qpos = np.array([joint.qposadr[0] for joint in joints])
        self._qvel = np.array([joint.dofadr[0] for joint in joints])
        self._gyro = model.sensor("gyro").adr[0]
        self._accelerometer = model.sensor("accelerometer").adr[0]
        self._feet = (model.body("foot_assembly").id, model.body("foot_assembly_2").id)
        self._home = model.keyframe("home").id
        self._home_ctrl = model.keyframe("home").ctrl.copy()

        floor = model.body("floor").id
        self._ground = {floor}
        if feel_obstacles:
            # Everything that hangs directly on the world and is not the robot itself.
            robot = model.body_rootid[self.trunk]
            self._ground |= {b for b in range(1, model.nbody) if model.body_rootid[b] != robot}
        self.reset()

    def _reset_pose(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home)
        self.data.ctrl[:] = self._home_ctrl
        self._targets = self._home_ctrl.copy()
        self._actions = np.zeros((3, self.model.nu))  # newest first
        self._gait_step = 0
        self._gait_phase = np.zeros(2)

    def _foot_contacts(self) -> list[bool]:
        bodies = self.model.geom_bodyid[self.data.contact.geom]  # one (body, body) row per contact
        touching = {tuple(pair) for pair in bodies.tolist()}
        return [
            any((foot, g) in touching or (g, foot) in touching for g in self._ground)
            for foot in self._feet
        ]

    def observation(self) -> np.ndarray:
        """The 101 numbers the policy sees, in the order it was trained with."""
        sensors, qpos, qvel = self.data.sensordata, self.data.qpos, self.data.qvel
        accelerometer = sensors[self._accelerometer : self._accelerometer + 3].copy()
        accelerometer[0] += self.ACCELEROMETER_X_OFFSET
        return np.concatenate(
            [
                sensors[self._gyro : self._gyro + 3],
                accelerometer,
                self.command,
                qpos[self._qpos] - self._home_ctrl,
                qvel[self._qvel] * self.JOINT_SPEED_SCALE,
                self._actions.ravel(),  # its own last three outputs
                self._targets,
                self._foot_contacts(),
                self._gait_phase,  # a clock: where in the walking cycle are we?
            ]
        ).astype(np.float32)

    def step(self) -> None:
        self.physics()
        self.think()

    def think(self) -> None:
        """One policy step: observation -> network -> new joint targets."""
        self._gait_step = (self._gait_step + 1) % self.GAIT_PERIOD
        angle = 2 * np.pi * self._gait_step / self.GAIT_PERIOD
        self._gait_phase = np.array([np.cos(angle), np.sin(angle)])

        action = self._session.run(None, {"obs": self.observation()[None]})[0][0]
        self._actions = np.vstack([action, self._actions[:2]])

        # A servo cannot jump to its target, so the target may only move at servo speed.
        limit = self.MAX_JOINT_SPEED * CONTROL_DT
        wanted = self._home_ctrl + action * self.ACTION_SCALE
        self._targets = np.clip(wanted, self._targets - limit, self._targets + limit)
        self.data.ctrl[:] = self._targets


# ---- wheels ----
WHEEL_RADIUS = 0.05
WHEEL_TRACK = 0.16  # distance between the two wheels


def _swap_legs_for_wheels(spec: mujoco.MjSpec) -> None:
    """Remove both legs and mount two driven wheels and two small skids."""
    for key in list(spec.keys):  # the start pose of the legs is meaningless now
        spec.delete(key)
    for sensor in list(spec.sensors):
        if "foot" in sensor.name:
            spec.delete(sensor)
    for motor in list(spec.actuators):
        if motor.name.startswith(("left_", "right_")):
            spec.delete(motor)
    for leg in ("hip_roll_assembly", "hip_roll_assembly_2"):
        spec.delete(spec.body(leg))

    trunk = spec.body("trunk_assembly")
    for side, y in (("left", WHEEL_TRACK / 2), ("right", -WHEEL_TRACK / 2)):
        wheel = trunk.add_body(name=f"{side}_wheel", pos=[-0.02, y, -0.06])
        wheel.add_joint(
            name=f"{side}_wheel", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=0.01
        )
        wheel.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[WHEEL_RADIUS, 0.012, 0],
            quat=[0.7071068, 0.7071068, 0, 0],  # lay the cylinder on its side
            rgba=[0.15, 0.15, 0.15, 1],
            contype=1,
            conaffinity=1,
            friction=[1.2, 0.01, 0.001],
            mass=0.08,
        )
        motor = spec.add_actuator(
            name=f"{side}_wheel_motor",
            target=f"{side}_wheel",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        motor.set_to_velocity(kv=2)
        motor.forcerange = [-1.5, 1.5]
        motor.forcelimited = True

    # Skids keep the robot from tipping over. They hang 8 mm above the floor on purpose: when
    # they touched it, the front one ran into the step and lifted the driven wheels off the floor.
    for name, x in (("front", 0.07), ("rear", -0.1)):
        trunk.add_geom(
            name=f"skid_{name}",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.015, 0, 0],
            pos=[x, 0, -0.06 - WHEEL_RADIUS + 0.023],
            rgba=[0.7, 0.7, 0.7, 1],
            contype=1,
            conaffinity=1,
            condim=1,
            mass=0.01,
        )


class WheeledDuck(Robot):
    """The same body on wheels. No neural network: differential drive turns the command into
    wheel speeds. It cannot move sideways, so that part of the command is ignored."""

    kind = "wheels"

    HEAD_MOTORS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")

    def __init__(self, spec: mujoco.MjSpec | None = None):
        spec = spec if spec is not None else base_spec()
        original = spec.compile()  # the head keeps the pose it has on the walking robot
        home = original.keyframe("home").ctrl
        head_pose = [float(home[original.actuator(name).id]) for name in self.HEAD_MOTORS]
        _swap_legs_for_wheels(spec)
        super().__init__(spec)
        self._left = self.model.actuator("left_wheel_motor").id
        self._right = self.model.actuator("right_wheel_motor").id
        self._head = [self.model.actuator(name).id for name in self.HEAD_MOTORS]
        self._head_pose = np.array(head_pose)
        self.reset()

    def _reset_pose(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0, 0, 0.115]

    def step(self) -> None:
        forward, _, turn = self.command[:3]
        ctrl = self.data.ctrl
        ctrl[self._left] = (forward - turn * WHEEL_TRACK / 2) / WHEEL_RADIUS
        ctrl[self._right] = (forward + turn * WHEEL_TRACK / 2) / WHEEL_RADIUS
        ctrl[self._head] = self._head_pose + self.command[3:]
        self.physics()


ROBOTS: dict[str, Callable[..., Robot]] = {"legs": WalkingDuck, "wheels": WheeledDuck}


def angle_difference(target_deg: float, current_deg: float) -> float:
    """Shortest turn from one heading to another, between -180 and 180 degrees."""
    return (target_deg - current_deg + 180) % 360 - 180


def steer_straight(robot: Robot, speed: float) -> None:
    """Walk towards +x and correct the heading. Used by the step test."""
    robot.command[0] = speed
    robot.command[2] = np.clip(-math.radians(robot.heading_deg) * 2.0, -1.0, 1.0)
