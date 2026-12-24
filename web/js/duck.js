// The walking duck: MuJoCo model + learned network. A port of WalkingDuck in robots.py.

const PHYSICS_DT = 0.002; // s, one MuJoCo step
const PHYSICS_STEPS = 10; // physics steps per control step
export const CONTROL_DT = PHYSICS_DT * PHYSICS_STEPS; // the network runs at 50 Hz

const ACTION_SCALE = 0.25; // network output -> joint angle (rad)
const JOINT_SPEED_SCALE = 0.05;
const ACCELEROMETER_X_OFFSET = 1.3; // the network was trained with this shift
const MAX_JOINT_SPEED = 5.24; // rad/s, limit of the real servo
const GAIT_PERIOD = 27; // control steps per walking cycle (0.54 s)
const FALLEN_BELOW = 0.5; // uprightness: 1 = standing straight, 0 = lying on the side
const PUSH_STEPS = 5; // control steps: 0.1 s
const SENSOR_RANGE = 1; // m, everything further away counts as free

export class Duck {
  constructor(mujoco, model, network) {
    this.mujoco = mujoco;
    this.model = model;
    this.network = network;
    this.data = new mujoco.MjData(model);
    model.opt.timestep = PHYSICS_DT;

    const { mjOBJ_BODY, mjOBJ_SENSOR, mjOBJ_KEY } = mujoco.mjtObj;
    const id = (type, name) => mujoco.mj_name2id(model, type.value, name);
    const sensor = (name) => model.sensor_adr[id(mjOBJ_SENSOR, name)];
    this.trunk = id(mjOBJ_BODY, "trunk_assembly");
    this.floor = id(mjOBJ_BODY, "floor");
    this.feet = [id(mjOBJ_BODY, "foot_assembly"), id(mjOBJ_BODY, "foot_assembly_2")];
    this.sensors = Object.fromEntries(
      ["gyro", "accelerometer", "upvector"].map((name) => [name, sensor(name)]),
    );
    this.eyes = Object.fromEntries(
      ["front", "left", "right"].map((name) => [name, sensor(`distance_${name}`)]),
    );
    const joints = Array.from({ length: model.nu }, (_, i) => model.actuator_trnid[2 * i]);
    this.qpos = joints.map((joint) => model.jnt_qposadr[joint]);
    this.qvel = joints.map((joint) => model.jnt_dofadr[joint]);
    this.home = id(mjOBJ_KEY, "home");
    this.homeCtrl = Array.from(
      model.key_ctrl.slice(this.home * model.nu, (this.home + 1) * model.nu),
    );
    this.reset();
  }

  // ---- state ----
  get time() {
    return this.data.time;
  }
  get position() {
    const { qpos } = this.data;
    return [qpos[0], qpos[1]];
  }
  /** Direction the duck faces, in degrees. 0 = +x, positive = to the left. */
  get heading() {
    const { qpos } = this.data;
    return (2 * Math.atan2(qpos[6], qpos[3]) * 180) / Math.PI;
  }
  get hasFallen() {
    return this.data.sensordata[this.sensors.upvector + 2] < FALLEN_BELOW;
  }
  distance(eye) {
    const value = this.data.sensordata[this.eyes[eye]];
    return value < 0 || value > SENSOR_RANGE ? SENSOR_RANGE : value; // -1 = nothing hit
  }

  // ---- control ----
  reset(x = 0, y = 0, headingDeg = 0) {
    const obstacles = this.data.mocap_pos.slice(); // they stay where they are
    this.mujoco.mj_resetDataKeyframe(this.model, this.data, this.home);
    this.data.mocap_pos.set(obstacles);
    this.data.ctrl.set(this.homeCtrl);
    const half = (headingDeg * Math.PI) / 360;
    const { qpos } = this.data;
    qpos[0] += x;
    qpos[1] += y;
    qpos.set([Math.cos(half), 0, 0, Math.sin(half)], 3);
    // [forward m/s, sideways m/s, turn rad/s, neck, head pitch, head yaw, head roll]
    this.command = [0, 0, 0, 0, 0, 0, 0];
    this.targets = [...this.homeCtrl];
    this.actions = [0, 1, 2].map(() => new Array(this.model.nu).fill(0)); // newest first
    this.gaitStep = 0;
    this.pushLeft = 0;
    this.mujoco.mj_forward(this.model, this.data);
  }

  /** Push the trunk for 0.1 s with a force in newton, in world direction (x, y). */
  push(x, y) {
    this.data.xfrc_applied.set([x, y], 6 * this.trunk);
    this.pushLeft = PUSH_STEPS;
  }

  /** One control step of 0.02 s: physics first, then the network. */
  step() {
    for (let i = 0; i < PHYSICS_STEPS; i++) this.mujoco.mj_step(this.model, this.data);
    if (this.pushLeft > 0 && --this.pushLeft === 0) {
      this.data.xfrc_applied.set([0, 0], 6 * this.trunk);
    }
    this.gaitStep = (this.gaitStep + 1) % GAIT_PERIOD;
    const action = Array.from(this.network.run(this.observation()));
    this.actions = [action, ...this.actions.slice(0, 2)];

    // A servo cannot jump to its target, so the target may only move at servo speed.
    const limit = MAX_JOINT_SPEED * CONTROL_DT;
    this.targets = this.targets.map((target, i) => {
      const wanted = this.homeCtrl[i] + action[i] * ACTION_SCALE;
      return Math.min(Math.max(wanted, target - limit), target + limit);
    });
    this.data.ctrl.set(this.targets);
  }

  /** The 101 numbers the network sees, in the order it was trained with. */
  observation() {
    const { sensordata, qpos, qvel } = this.data;
    const read = (address) => Array.from(sensordata.slice(address, address + 3));
    const [ax, ay, az] = read(this.sensors.accelerometer);
    const angle = (2 * Math.PI * this.gaitStep) / GAIT_PERIOD;
    return [
      ...read(this.sensors.gyro),
      ax + ACCELEROMETER_X_OFFSET,
      ay,
      az,
      ...this.command,
      ...this.qpos.map((address, i) => qpos[address] - this.homeCtrl[i]),
      ...this.qvel.map((address) => qvel[address] * JOINT_SPEED_SCALE),
      ...this.actions.flat(),
      ...this.targets,
      ...this.footContacts(),
      Math.cos(angle), // a clock: where in the walking cycle are we?
      Math.sin(angle),
    ];
  }

  footContacts() {
    const touching = [0, 0];
    const contacts = this.data.contact; // a copy that has to be freed
    for (let i = 0; i < contacts.size(); i++) {
      const contact = contacts.get(i);
      const [a, b] = Array.from(contact.geom, (geom) => this.model.geom_bodyid[geom]);
      this.feet.forEach((foot, side) => {
        if ((a === foot && b === this.floor) || (b === foot && a === this.floor))
          touching[side] = 1;
      });
      contact.delete();
    }
    contacts.delete();
    return touching;
  }

  delete() {
    this.data.delete();
    this.model.delete();
  }
}
