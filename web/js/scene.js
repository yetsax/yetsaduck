// Build MuJoCo scenes: the original robot plus obstacles. The same rules as in scene.py.

// Collision bits. Two geoms touch if contype of one shares a bit with conaffinity of the other.
const FEET = 1; // what the original model uses for the soles of the feet
const BODY = 2; // added here, so that legs, trunk and head can hit things too

export const STATIONS = [
  { name: "Assembly", pos: [1, 0], color: [0.2, 0.75, 0.35] },
  { name: "Quality check", pos: [1, 1], color: [0.2, 0.45, 0.9] },
  { name: "Warehouse", pos: [0, 1], color: [0.95, 0.6, 0.1] },
  { name: "Charging", pos: [0, 0], color: [0.6, 0.6, 0.6] },
];

const GREY = [0.55, 0.57, 0.6];
const WOOD = [0.6, 0.45, 0.3];

// Boxes are given with half lengths, cylinders with radius and half height, all in metres.
export const FACTORY = [
  { name: "machine", box: [0.08, 0.12, 0.15], pos: [0.5, 0, 0.15], color: [0.85, 0.3, 0.2] },
  { name: "pole", cylinder: [0.04, 0.15], pos: [1, 0.5, 0.15], color: [0.9, 0.8, 0.1] },
  { name: "surprise", box: [0.07, 0.07, 0.15], pos: [0.5, 1, 0.15], color: [0.55, 0.35, 0.75] },
  { name: "conveyor", box: [0.18, 0.06, 0.15], pos: [0.4, 0.5, 0.15], color: [0.3, 0.32, 0.36] },
  { name: "shelf_1", box: [0.06, 0.2, 0.2], pos: [-0.4, 1, 0.2], color: WOOD },
  { name: "shelf_2", box: [0.06, 0.2, 0.2], pos: [-0.4, 0.5, 0.2], color: WOOD },
  { name: "wall_front", box: [0.02, 1.02, 0.15], pos: [1.5, 0.5, 0.15], color: GREY },
  { name: "wall_back", box: [0.02, 1.02, 0.15], pos: [-0.55, 0.5, 0.15], color: GREY },
  { name: "wall_right", box: [1, 0.02, 0.15], pos: [0.475, -0.5, 0.15], color: GREY },
  { name: "wall_left", box: [1, 0.02, 0.15], pos: [0.475, 1.5, 0.15], color: GREY },
  ...STATIONS.map((s, i) => ({
    name: `station_${i}`,
    cylinder: [0.1, 0.001],
    pos: [...s.pos, 0.001],
    color: s.color,
    solid: false,
  })),
];

// A step whose height can be changed while the simulation runs. The box is always 4 cm high; what
// does not stick out is sunk into the floor.
const STEP_HALF_HEIGHT = 0.02;
export const stepZ = (heightCm) => heightCm / 100 - STEP_HALF_HEIGHT;
export const OPEN_FLOOR = [
  {
    name: "step",
    box: [0.06, 0.25, STEP_HALF_HEIGHT],
    pos: [0.45, 0, stepZ(0)],
    color: [0.95, 0.6, 0.1],
    movable: true,
  },
];

const SENSOR_ANGLES = { front: 0, left: 35, right: -35 }; // degrees

function* geomsOf(mujoco, spec) {
  let element = mujoco.mjs_firstElement(spec, mujoco.mjtObj.mjOBJ_GEOM);
  while (element) {
    yield element;
    element = mujoco.mjs_nextElement(spec, element);
  }
}

/** Let the body parts collide too. In the original model only the soles of the feet do. */
function addBodyCollisions(mujoco, spec) {
  for (const element of geomsOf(mujoco, spec)) {
    const geom = mujoco.mjs_asGeom(element);
    const parent = mujoco.mjs_getName(mujoco.mjs_getParent(element).element);
    const isBodyPart = geom.type === mujoco.mjtGeom.mjGEOM_MESH && geom.group === 2;
    if (isBodyPart && !parent.startsWith("foot_assembly")) {
      geom.contype = BODY;
      geom.conaffinity = 0;
    }
    if (mujoco.mjs_getName(element) === "floor") geom.conaffinity = BODY;
  }
}

function addObstacle(mujoco, spec, item) {
  const defaults = mujoco.mjs_getSpecDefault(spec);
  const body = mujoco.mjs_addBody(mujoco.mjs_findBody(spec, "world"), defaults);
  mujoco.mjs_setName(body.element, item.name);
  body.pos.set(item.pos);
  body.mocap = Boolean(item.movable);
  const geom = mujoco.mjs_addGeom(body, defaults);
  geom.type = item.box ? mujoco.mjtGeom.mjGEOM_BOX : mujoco.mjtGeom.mjGEOM_CYLINDER;
  geom.size.set(item.box ?? [...item.cylinder, 0]);
  geom.rgba.set([...item.color, 1]);
  const solid = item.solid ?? true;
  geom.contype = solid ? FEET : 0;
  geom.conaffinity = solid ? FEET | BODY : 0;
}

/** Three distance sensors on the trunk: ahead, and 35 degrees to each side. */
function addDistanceSensors(mujoco, spec) {
  const trunk = mujoco.mjs_findBody(spec, "trunk_assembly");
  for (const [name, angle] of Object.entries(SENSOR_ANGLES)) {
    const site = mujoco.mjs_addSite(trunk, mujoco.mjs_getSpecDefault(spec));
    mujoco.mjs_setName(site.element, `eye_${name}`);
    site.pos.set([0.05, 0, 0.05]);
    // The sensor measures along its z axis. Tip z forward by 86 degrees, so that the beam points
    // slightly up and does not hit the floor when the robot sways. Then turn it to the side.
    const yaw = (angle * Math.PI) / 360;
    const tip = (86 * Math.PI) / 360;
    site.quat.set([
      Math.cos(yaw) * Math.cos(tip),
      -Math.sin(yaw) * Math.sin(tip),
      Math.cos(yaw) * Math.sin(tip),
      Math.sin(yaw) * Math.cos(tip),
    ]);
    const sensor = mujoco.mjs_addSensor(spec);
    mujoco.mjs_setName(sensor.element, `distance_${name}`);
    sensor.type = mujoco.mjtSensor.mjSENS_RANGEFINDER;
    sensor.objtype = mujoco.mjtObj.mjOBJ_SITE;
    sensor.objname = `eye_${name}`;
    sensor.intprm[0] = 1; // return the distance only
  }
}

/** Compile the robot together with a list of obstacles. `files` comes from upstream.js. */
export function buildModel(mujoco, files, obstacles) {
  const disk = new mujoco.MjVFS();
  for (const [name, bytes] of files) disk.addBuffer(name, bytes);
  const scene = new TextDecoder().decode(files.get("scene_flat_terrain.xml"));
  const spec = mujoco.parseXMLString(scene, disk);
  addBodyCollisions(mujoco, spec);
  for (const item of obstacles) addObstacle(mujoco, spec, item);
  addDistanceSensors(mujoco, spec);
  const model = mujoco.mj_compile(spec, disk);
  spec.delete();
  disk.delete();
  return model;
}
