import loadMujoco from "@mujoco/mujoco";
import { CONTROL_DT, Duck } from "./duck.js";
import { Navigator } from "./navigator.js";
import { WalkingNetwork } from "./network.js";
import { buildModel, FACTORY, OPEN_FLOOR, STATIONS, stepZ } from "./scene.js";
import { loadUpstream } from "./upstream.js";
import { View } from "./view.js";

const $ = (selector) => document.querySelector(selector);
const SPEEDS = [1, 2, 4];
const LIE_FOR = 1.8; // s on the floor before the duck is put back on its feet
const KEYS = {
  KeyW: "forward", ArrowUp: "forward", KeyS: "back", ArrowDown: "back",
  KeyA: "left", ArrowLeft: "left", KeyD: "right", ArrowRight: "right",
}; // prettier-ignore
const STATE_COLORS = { GO: "#4c9bff", AVOID: "#ff8a3d", INSPECT: "#2fd6a5", DONE: "#2fd6a5" };

// ---- what the user chose ----
let mode = "tour";
let speed = 1;
let paused = false;
const pressed = new Set();
const yours = new Map(); // force -> { pushes, falls }
let force = 0;
let stepHeight = 0;

// ---- the running simulation ----
let duck, navigator, view, start;
let fallenAt = null;
let lastPush = null; // { force, time }: does the next fall belong to it?
let lastDot = 0;
let safePose = [0, 0, 0];
let elapsed = 0; // the clock of the duck restarts after a fall, this one does not

// ---- published results ----
/** Reads a table from results/ and counts per value of `column`: { value: [hits, runs] }. */
async function counts(file, column, isHit, keep = () => true) {
  const text = await (await fetch(`data/${file}`)).text();
  const [head, ...lines] = text
    .trim()
    .split(/\r?\n/)
    .map((line) => line.split(","));
  const result = new Map();
  for (const line of lines) {
    const row = Object.fromEntries(head.map((name, i) => [name, line[i]]));
    if (!keep(row)) continue;
    const entry = result.get(Number(row[column])) ?? [0, 0];
    result.set(Number(row[column]), [entry[0] + isHit(row), entry[1] + 1]);
  }
  return result;
}

/** A slider that stops only at the values that were tested. */
function testedSlider(input, tested, initial, onChange) {
  const values = [...tested.keys()].sort((a, b) => a - b);
  Object.assign(input, { min: 0, max: values.length - 1, step: 1, value: values.indexOf(initial) });
  const update = () => onChange(values[input.value], tested.get(values[input.value]));
  input.addEventListener("input", update);
  update();
}

function showYours() {
  const { pushes, falls } = yours.get(force) ?? { pushes: 0, falls: 0 };
  $("#force-yours").textContent = pushes ? `Yours: ${falls} of ${pushes}` : "";
}

// ---- actions ----
function begin(newMode) {
  mode = document.body.dataset.mode = newMode;
  for (const button of document.querySelectorAll(".switch button")) {
    button.setAttribute("aria-pressed", button.dataset.mode === mode);
  }
  duck?.delete();
  duck = start(mode === "tour" ? FACTORY : OPEN_FLOOR);
  layout();
  view.show(duck, mode);
  if (mode === "drive") setStep(stepHeight);
  restart();
}

function restart() {
  duck.reset();
  navigator = mode === "tour" ? new Navigator(duck) : null;
  fallenAt = lastPush = null;
  safePose = [0, 0, 0];
  lastDot = elapsed = 0;
  view.clearTrail();
  view.resetCamera();
}

function setStep(height) {
  stepHeight = height;
  if (mode === "drive") duck.data.mocap_pos[2] = stepZ(height);
}

/** Push from the side, as in the experiment, and away from the viewer. */
function push() {
  if (fallenAt !== null || paused) return;
  const heading = (duck.heading * Math.PI) / 180;
  const [x, y] = [-Math.sin(heading), Math.cos(heading)]; // to the left of the duck
  const [vx, vy] = view.direction;
  const side = x * vx + y * vy > 0 ? 1 : -1;
  duck.push(side * force * x, side * force * y);
  lastPush = { force, time: duck.time };
  const record = yours.get(force) ?? { pushes: 0, falls: 0 };
  record.pushes += 1;
  yours.set(force, record);
  showYours();
}

function drive() {
  const is = (action) => [...pressed].some((key) => KEYS[key] === action);
  const command = duck.command.fill(0);
  command[0] = 0.15 * (is("forward") - is("back"));
  command[2] = is("left") - is("right");
}

function afterFall() {
  if (fallenAt === null) {
    fallenAt = duck.time;
    if (lastPush && duck.time - lastPush.time < 3) {
      yours.get(lastPush.force).falls += 1; // the experiment also watches for 3 s
      showYours();
    }
  } else if (duck.time - fallenAt > LIE_FOR) {
    duck.reset(...safePose);
    navigator?.resume();
    fallenAt = lastPush = null;
    lastDot = 0;
  }
}

function advance() {
  if (navigator?.state === "DONE") return;
  if (navigator) navigator.update();
  else drive();
  duck.step();
  elapsed += CONTROL_DT;
  if (fallenAt !== null || duck.hasFallen) return afterFall();
  if (duck.time - lastDot > 0.1) {
    lastDot = duck.time;
    view.addTrailDot(duck.position, navigator?.state ?? "DRIVE");
    const calm = !lastPush || duck.time - lastPush.time > 2;
    if (calm) safePose = [...duck.position, duck.heading];
  }
}

// ---- screen ----
function status() {
  const place = STATIONS[navigator?.target]?.name;
  let [text, color] = navigator
    ? [
        {
          GO: `Walking to ${place}`,
          AVOID: "Going around an obstacle",
          INSPECT: `Inspecting ${place}`,
          DONE: "Tour completed",
        }[navigator.state],
        STATE_COLORS[navigator.state],
      ]
    : ["You are driving", STATE_COLORS.GO];
  if (fallenAt !== null) [text, color] = ["It fell", "#ff5c5c"];
  if (paused) [text, color] = ["Paused", "#a9b3c6"];
  const label = $("#status span");
  if (label.textContent !== text) label.textContent = text; // screen readers announce changes only
  $("#status").style.setProperty("--state", color);
  $("#status time").textContent = `${elapsed.toFixed(0)} s`;
}

function layout() {
  const panel = $("#panel").getBoundingClientRect();
  const isSheet = innerWidth <= 720;
  document.body.style.setProperty("--panel-height", `${panel.height}px`);
  view.resize(innerWidth, innerHeight, isSheet ? [0, panel.height] : [panel.right, 0]);
}

let last = 0;
let owed = 0; // simulated seconds we are behind
function frame(now) {
  requestAnimationFrame(frame);
  const seconds = Math.min((now - last) / 1000, 0.05); // no jump after a hidden tab
  last = now;
  if (!paused) owed += seconds * speed;
  while (owed >= CONTROL_DT) {
    advance();
    owed -= CONTROL_DT;
  }
  status();
  view.render(navigator, seconds);
}

function setPaused(value) {
  paused = value;
  $("#pause").setAttribute("aria-pressed", paused);
}

function connectControls() {
  for (const button of document.querySelectorAll(".switch button")) {
    button.addEventListener("click", () => begin(button.dataset.mode));
  }
  $("#push").addEventListener("click", push);
  $("#restart").addEventListener("click", restart);
  $("#pause").addEventListener("click", () => setPaused(!paused));
  $("#speed").addEventListener("click", () => {
    speed = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length];
    $("#speed").textContent = `${speed}×`;
    $("#speed").setAttribute("aria-label", `Speed ${speed}×`);
  });

  // After a mouse click, give the keyboard back to the duck: Space should push, not click again.
  $("#panel").addEventListener("click", (event) => event.detail > 0 && event.target.blur());

  addEventListener("resize", layout);
  addEventListener("keydown", (event) => {
    if (event.target.matches("input, button, a") && !event.code.startsWith("Key")) return;
    if (event.code === "Space") push();
    else if (mode === "drive" && KEYS[event.code]) pressed.add(event.code);
    else return;
    event.preventDefault();
  });
  addEventListener("keyup", (event) => pressed.delete(event.code));
  addEventListener("blur", () => pressed.clear());

  for (const button of document.querySelectorAll("#pad button")) {
    const hold = (isDown) => {
      button.classList.toggle("down", isDown);
      if (isDown) pressed.add(button.dataset.key);
      else pressed.delete(button.dataset.key);
    };
    button.addEventListener("pointerdown", () => hold(true));
    for (const end of ["pointerup", "pointerleave", "pointercancel"]) {
      button.addEventListener(end, () => hold(false));
    }
  }

  // A click on the duck pushes it, a drag turns the camera.
  const stage = $("#stage");
  let downAt = null;
  stage.addEventListener("pointerdown", (event) => (downAt = [event.clientX, event.clientY]));
  stage.addEventListener("pointerup", (event) => {
    const moved = Math.hypot(event.clientX - downAt?.[0], event.clientY - downAt?.[1]);
    if (moved < 6 && view.hitsDuck(event)) push();
  });
  stage.addEventListener("pointermove", (event) => {
    if (!event.buttons) stage.style.cursor = view.hitsDuck(event) ? "pointer" : "grab";
  });
}

async function main() {
  const label = $("#status span");
  view = new View($("#stage"));
  const progress = (part) => (label.textContent = `Loading the robot, ${Math.round(100 * part)} %`);
  const manifest = await (await fetch("data/upstream.json")).json();
  const [mujoco, files, pushes, steps] = await Promise.all([
    loadMujoco(),
    loadUpstream(manifest, progress),
    counts("push.csv", "force_N", (row) => row.fell === "True"),
    counts(
      "steps.csv",
      "step_cm",
      (r) => r.result === "passed",
      (r) => r.robot === "legs",
    ),
  ]);
  const network = new WalkingNetwork(files.policy.get("BEST_WALK_ONNX_2.onnx"));
  start = (obstacles) => new Duck(mujoco, buildModel(mujoco, files.robot, obstacles), network);

  pushes.delete(0);
  testedSlider($("#force"), pushes, 18, (value, [falls, runs]) => {
    force = value;
    $("#force-value").textContent = `${value} N`;
    $("#force-tested").textContent = `My tests: ${falls} of ${runs} fell`;
    showYours();
  });
  testedSlider($("#step"), steps, 0.5, (value, [passed, runs]) => {
    setStep(value);
    $("#step-value").textContent = `${value} cm`;
    $("#step-tested").textContent = `My tests: ${passed} of ${runs} got over it`;
  });
  $("#panel").hidden = false;
  connectControls();
  begin("tour");
  setPaused(matchMedia("(prefers-reduced-motion: reduce)").matches);
  requestAnimationFrame(frame);
}

main().catch((error) => {
  console.error(error);
  $("#status span").textContent =
    "The demo could not start. The video in the repository shows the same tour.";
});
