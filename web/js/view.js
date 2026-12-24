// Draws a MuJoCo model with three.js. MuJoCo does the physics, this file only copies positions.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { STATIONS } from "./scene.js";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1); // MuJoCo: z points up

const BACKGROUND = 0x1b2330;
const COLLISION_GROUP = 3; // invisible copies of the soles
const TRAIL_LENGTH = 900;
const STATE_COLORS = { GO: 0x4c9bff, AVOID: 0xff8a3d, INSPECT: 0x2fd6a5, DRIVE: 0x4c9bff };
const CAMERAS = {
  tour: { target: [0.47, 0.42, 0.05], offset: [-0.45, -2.35, 2.45] },
  drive: { target: [0.1, 0, 0.12], offset: [-0.55, -1.0, 0.6] },
};

function meshGeometry(model, mesh) {
  const vertices = model.mesh_vert.subarray(
    3 * model.mesh_vertadr[mesh],
    3 * (model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]),
  );
  const faces = model.mesh_face.subarray(
    3 * model.mesh_faceadr[mesh],
    3 * (model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]),
  );
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(vertices), 3));
  geometry.setIndex(Array.from(faces));
  return geometry;
}

export class View {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BACKGROUND);
    this.scene.fog = new THREE.Fog(BACKGROUND, 6, 14);
    this.camera = new THREE.PerspectiveCamera(38, 1, 0.05, 30);
    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, {
      enableDamping: true,
      enablePan: false,
      minDistance: 0.6,
      maxDistance: 9,
      maxPolarAngle: 1.5, // stay above the floor
    });
    this.raycaster = new THREE.Raycaster();
    this.#addLights();
    this.#addFloor();
    this.#addTrail();
    this.#addBeams();
    this.target = new THREE.Mesh(
      new THREE.TorusGeometry(0.125, 0.006, 8, 48),
      new THREE.MeshBasicMaterial(),
    );
    this.scene.add(this.target);
    this.robot = new THREE.Group();
    this.scene.add(this.robot);
  }

  #addLights() {
    this.scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x3a4255, 1.5));
    this.sun = new THREE.DirectionalLight(0xfff1de, 2.6);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    Object.assign(this.sun.shadow.camera, { left: -2, right: 2, top: 2, bottom: -2, far: 8 });
    this.sun.shadow.normalBias = 0.004;
    this.scene.add(this.sun, this.sun.target);
  }

  #addFloor() {
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(12, 48),
      new THREE.MeshStandardMaterial({ color: 0x27303f, roughness: 1 }),
    );
    floor.receiveShadow = true;
    const grid = new THREE.GridHelper(24, 96, 0x5a6884, 0x434f68);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = 0.0005;
    this.scene.add(floor, grid);
  }

  #addTrail() {
    const dot = new THREE.CircleGeometry(0.008, 10);
    this.trail = new THREE.InstancedMesh(dot, new THREE.MeshBasicMaterial(), TRAIL_LENGTH);
    this.trail.frustumCulled = false;
    this.scene.add(this.trail);
    this.clearTrail();
  }

  #addBeams() {
    const lines = new THREE.BufferGeometry();
    lines.setAttribute("position", new THREE.BufferAttribute(new Float32Array(18), 3));
    this.beams = new THREE.LineSegments(
      lines,
      new THREE.LineBasicMaterial({ color: 0xffd257, transparent: true, opacity: 0.75 }),
    );
    this.beams.frustumCulled = false;
    this.scene.add(this.beams);
  }

  /** Show another model. */
  show(duck, mode) {
    for (const mesh of this.robot.children) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    this.robot.clear();
    this.duck = duck;
    this.mode = mode;
    const { model } = duck;
    const { mjtGeom } = duck.mujoco;
    const shapes = {
      [mjtGeom.mjGEOM_MESH.value]: (i) => meshGeometry(model, model.geom_dataid[i]),
      [mjtGeom.mjGEOM_BOX.value]: (_, x, y, z) => new THREE.BoxGeometry(2 * x, 2 * y, 2 * z),
      [mjtGeom.mjGEOM_CYLINDER.value]: (_, radius, half) =>
        new THREE.CylinderGeometry(radius, radius, 2 * half, 48).rotateX(Math.PI / 2),
    };
    for (let i = 0; i < model.ngeom; i++) {
      const build = shapes[model.geom_type[i]];
      if (!build || model.geom_group[i] === COLLISION_GROUP) continue;
      const material = model.geom_matid[i];
      const [r, g, b] =
        material >= 0 ? model.mat_rgba.subarray(4 * material) : model.geom_rgba.subarray(4 * i);
      const mesh = new THREE.Mesh(
        build(i, ...model.geom_size.subarray(3 * i, 3 * i + 3)),
        new THREE.MeshStandardMaterial({
          color: new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace),
          roughness: 0.6,
          flatShading: true,
        }),
      );
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.matrixAutoUpdate = false;
      const root = model.body_rootid[model.geom_bodyid[i]];
      mesh.userData = { geom: i, isDuck: root === model.body_rootid[duck.trunk] };
      this.robot.add(mesh);
    }
    this.clearTrail();
    this.resetCamera();
  }

  resetCamera() {
    const { target, offset } = CAMERAS[this.mode];
    // On a narrow screen, step back until the scene fits.
    const distance = Math.max(1, 0.85 / this.camera.aspect);
    this.controls.target.set(...target);
    this.camera.position.set(...target).add(new THREE.Vector3(...offset).multiplyScalar(distance));
  }

  clearTrail() {
    this.trailCount = 0;
    this.trail.count = 0;
  }

  addTrailDot([x, y], state) {
    const index = this.trailCount++ % TRAIL_LENGTH;
    this.trail.setMatrixAt(index, new THREE.Matrix4().makeTranslation(x, y, 0.004));
    this.trail.setColorAt(index, new THREE.Color(STATE_COLORS[state]));
    this.trail.count = Math.min(this.trailCount, TRAIL_LENGTH);
    this.trail.instanceMatrix.needsUpdate = true;
    this.trail.instanceColor.needsUpdate = true;
  }

  /** Is the duck under this point of the canvas? */
  hitsDuck(event) {
    const box = this.renderer.domElement.getBoundingClientRect();
    const point = new THREE.Vector2(
      ((event.clientX - box.left) / box.width) * 2 - 1,
      1 - ((event.clientY - box.top) / box.height) * 2,
    );
    this.raycaster.setFromCamera(point, this.camera);
    return Boolean(this.raycaster.intersectObjects(this.robot.children)[0]?.object.userData.isDuck);
  }

  /** Horizontal direction the camera looks in. */
  get direction() {
    const direction = this.camera.getWorldDirection(new THREE.Vector3());
    return [direction.x, direction.y];
  }

  resize(width, height, shift) {
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    // Move the picture away from the panel, which covers a part of the canvas.
    this.camera.setViewOffset(width, height, -shift[0] / 2, shift[1] / 2, width, height);
    this.camera.updateProjectionMatrix();
  }

  render(navigator, seconds) {
    const { duck } = this;
    const { geom_xpos: position, geom_xmat: rotation } = duck.data;
    for (const mesh of this.robot.children) {
      const p = 3 * mesh.userData.geom;
      const r = 3 * p;
      // prettier-ignore
      mesh.matrix.set(
        rotation[r], rotation[r + 1], rotation[r + 2], position[p],
        rotation[r + 3], rotation[r + 4], rotation[r + 5], position[p + 1],
        rotation[r + 6], rotation[r + 7], rotation[r + 8], position[p + 2],
        0, 0, 0, 1,
      );
      mesh.matrixWorldNeedsUpdate = true;
    }
    this.#updateBeams(navigator);
    this.#updateTarget(navigator);

    const [x, y] = duck.position;
    if (this.mode === "drive") {
      // Follow the duck, and take the camera along.
      const step = new THREE.Vector3(x, y, 0.12).sub(this.controls.target);
      step.multiplyScalar(1 - Math.exp(-3 * seconds));
      this.controls.target.add(step);
      this.camera.position.add(step);
      this.sun.target.position.set(x, y, 0);
    } else this.sun.target.position.set(0.5, 0.5, 0);
    this.sun.position.copy(this.sun.target.position).add(new THREE.Vector3(-1.4, -1.6, 3));
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  #updateBeams(navigator) {
    this.beams.visible = navigator !== null && navigator.state !== "DONE" && !this.duck.hasFallen;
    if (!this.beams.visible) return;
    const { model, data, mujoco } = this.duck;
    const points = this.beams.geometry.attributes.position;
    ["front", "left", "right"].forEach((eye, i) => {
      const site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE.value, `eye_${eye}`);
      const start = data.site_xpos.subarray(3 * site, 3 * site + 3);
      const axis = [2, 5, 8].map((k) => data.site_xmat[9 * site + k]); // the z axis of the site
      const length = this.duck.distance(eye);
      points.setXYZ(2 * i, ...start);
      points.setXYZ(2 * i + 1, ...axis.map((a, k) => start[k] + a * length));
    });
    points.needsUpdate = true;
  }

  #updateTarget(navigator) {
    const station = navigator && STATIONS[navigator.target];
    this.target.visible = Boolean(station);
    if (!station) return;
    this.target.position.set(...station.pos, 0.006);
    this.target.material.color.setRGB(...station.color, THREE.SRGBColorSpace);
    const pulse = 1 + 0.06 * Math.sin(this.duck.time * 6);
    this.target.scale.set(pulse, pulse, 1);
  }
}
