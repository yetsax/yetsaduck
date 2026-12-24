// The browser version has to walk exactly like the Python version. Both are compared with
// reference.json; the Python side is in tests/test_browser_reference.py.

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import loadMujoco from "@mujoco/mujoco";
import { Duck } from "../js/duck.js";
import { Navigator } from "../js/navigator.js";
import { WalkingNetwork } from "../js/network.js";
import { buildModel, FACTORY, OPEN_FLOOR, stepZ } from "../js/scene.js";
import { loadUpstream } from "../js/upstream.js";

const json = async (path) => JSON.parse(await readFile(new URL(path, import.meta.url), "utf8"));
const reference = await json("reference.json");
const [mujoco, files] = await Promise.all([
  loadMujoco(),
  loadUpstream(await json("../data/upstream.json")),
]);
const network = new WalkingNetwork(files.policy.get("BEST_WALK_ONNX_2.onnx"));
const create = (obstacles) => new Duck(mujoco, buildModel(mujoco, files.robot, obstacles), network);

test("walks the same path as the Python version", () => {
  const duck = create(FACTORY);
  duck.command[0] = reference.forward;
  for (const { step, pose } of reference.walk) {
    while (Math.round(duck.time / 0.02) < step) duck.step();
    pose.forEach((value, i) => {
      assert.ok(Math.abs(duck.data.qpos[i] - value) < 1e-3, `step ${step}, qpos[${i}]`);
    });
  }
});

test("completes the same tour as the Python version", () => {
  const duck = create(FACTORY);
  const navigator = new Navigator(duck);
  while (navigator.state !== "DONE" && duck.time < 180) {
    navigator.update();
    duck.step();
    assert.ok(!duck.hasFallen);
  }
  assert.equal(navigator.avoided, reference.tour.avoided);
  assert.ok(Math.abs(duck.time - reference.tour.duration_s) < 0.5);
});

test("a hard push makes it fall, a light one does not", () => {
  const duck = create(OPEN_FLOOR);
  for (const [force, falls] of [
    [5, false],
    [30, true],
  ]) {
    duck.reset(-1);
    for (let i = 0; i < 250; i++) {
      if (i === 100) duck.push(0, force);
      duck.step();
      if (duck.hasFallen) break;
    }
    assert.equal(duck.hasFallen, falls, `${force} N`);
  }
});

test("a high step stops it, a flat one does not", () => {
  const duck = create(OPEN_FLOOR);
  for (const [height, passes] of [
    [0, true],
    [2, false],
  ]) {
    duck.reset();
    duck.data.mocap_pos[2] = stepZ(height);
    while (duck.time < 10 && !duck.hasFallen) {
      duck.command[0] = 0.15;
      duck.command[2] = Math.max(-1, Math.min(1, (-duck.heading * Math.PI) / 90));
      duck.step();
    }
    assert.equal(duck.position[0] > 0.56, passes, `${height} cm`);
  }
});
