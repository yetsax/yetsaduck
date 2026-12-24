// The rule-based upper layer: where to go, and what to do about obstacles. Same rules as tour.py.

import { STATIONS } from "./scene.js";

const angleDifference = (target, current) => ((((target - current + 180) % 360) + 360) % 360) - 180;
const clamp = (value, low, high) => Math.min(Math.max(value, low), high);

export class Navigator {
  constructor(duck) {
    this.duck = duck;
    this.state = "GO"; // GO, AVOID, INSPECT, DONE
    this.target = 0; // index into STATIONS
    this.side = 0; // which way to avoid: +1 = left, -1 = right
    this.avoided = 0;
    this.since = 0;
    this.lastCheck = [0, 0, 0]; // time, x, y
  }

  #switch(state) {
    this.state = state;
    this.since = this.duck.time;
    this.lastCheck = [this.duck.time, ...this.duck.position];
  }

  /** Go on to the same station after the duck was put back on its feet (its clock restarts). */
  resume() {
    this.#switch("GO");
  }

  /** Call once before every control step. Writes the command for the walking network. */
  update() {
    const { duck } = this;
    const command = duck.command.fill(0);
    if (this.state === "DONE") return;

    let elapsed = duck.time - this.since;
    const [x, y] = duck.position;
    const station = STATIONS[this.target];
    const [dx, dy] = [station.pos[0] - x, station.pos[1] - y];
    const remaining = Math.hypot(dx, dy);

    if (this.state === "INSPECT") {
      command[5] = 1.2 * Math.sin(elapsed * 2.5); // stand still and look around
      if (elapsed > 3) {
        this.target += 1;
        this.#switch(this.target === STATIONS.length ? "DONE" : "GO");
      }
      return;
    }
    if (remaining < 0.1) return this.#switch("INSPECT");

    // Less than 5 cm in 5 s means we are stuck: try the other side.
    const [checkedAt, lastX, lastY] = this.lastCheck;
    if (duck.time - checkedAt > 5) {
      if (Math.hypot(x - lastX, y - lastY) < 0.05) {
        this.side = -this.side || 1;
        this.#switch("AVOID");
      }
      this.lastCheck = [duck.time, x, y];
    }

    const [front, left, right] = ["front", "left", "right"].map((eye) => duck.distance(eye));
    if (this.state === "GO" && front < Math.min(0.3, remaining)) {
      this.side = left > right ? 1 : -1; // towards the free side
      this.avoided += 1;
      this.#switch("AVOID");
    }

    if (this.state === "AVOID") {
      elapsed = duck.time - this.since;
      command[1] = 0.2 * this.side; // keep the heading and side-step
      command[0] = front > 0.2 ? 0 : -0.12; // too close: back off a little
      if (front > 0.5 && elapsed > 1) this.#switch("GO");
      else if (elapsed > 1.5 && front > 0.35) command[0] = 0.1;
      if (elapsed > 6) this.#switch("GO");
      return;
    }

    // GO: turn towards the station and walk. The network ignores small commands, so there is no
    // "slowly": either 0.12 to 0.15 m/s, or nothing.
    const error = angleDifference((Math.atan2(dy, dx) * 180) / Math.PI, duck.heading);
    command[2] = clamp(((error * Math.PI) / 180) * 2, -1, 1);
    if (Math.abs(error) < 30) command[0] = remaining > 0.25 ? 0.15 : 0.12;
    else if (Math.abs(error) < 60) command[0] = 0.12;
    if (left < 0.15) command[1] = -0.2;
    else if (right < 0.15) command[1] = 0.2;
  }
}
