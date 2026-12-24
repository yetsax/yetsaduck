<h1 align="center">YetsaDuck</h1>

<p align="center">
  <b>How far can you trust a robot that learned to walk?</b><br>
  Reproducible limit tests for a small two-legged robot, in simulation.
</p>

<p align="center">
  <a href="https://github.com/yetsax/yetsaduck/actions/workflows/ci.yml"><img src="https://github.com/yetsax/yetsaduck/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/physics-MuJoCo-orange" alt="Physics: MuJoCo">
</p>

<p align="center">
  <a href="https://yetsax.github.io/yetsaduck/"><b>Push the duck in your browser</b></a>
</p>

<p align="center">
  <img src="assets/tour.webp" alt="The robot walks through a mini factory, goes around obstacles and visits four stations" width="880">
</p>

The [Open Duck Mini v2](https://github.com/apirrone/Open_Duck_Mini) is an open-source robot inspired by Disney's BDX droids. It comes with a neural network that learned to walk. YetsaDuck takes this network as it is, pushes it until it fails, and builds a navigator on top that stays inside those limits.

## What came out

| Question | Answer | Runs |
| :--- | :--- | ---: |
| Can it finish a tour of four stations, around obstacles it does not know? | **Yes, 100 of 100** from random starts (95 % CI: 96 to 100 %) | 100 |
| Which step can it climb? | 0.25 cm always, 0.5 cm in 40 % of runs, **0.75 cm never** | 960 |
| How hard can you push it? | No falls up to 14 N for 0.1 s, **about half of the runs at 20 N** | 600 |
| Does it do what you command? | Not below 0.09 m/s, and only **62 %** of the top speed | 58 |
| What if the floor is slippery? | Safe down to a friction of 0.3, worst at 0.1 (19 of 40 fell) | 400 |
| What if it carries more weight? | No falls with 1 kg extra, but half the distance | 280 |

All of this is simulation. Nothing here has been tested on a real robot yet.

## Try it

**In the browser:** [yetsax.github.io/yetsaduck](https://yetsax.github.io/yetsaduck/). Nothing to install. The physics and the network run on your own device, and the walk is the same as in Python.

**On your computer:** you need [uv](https://docs.astral.sh/uv/). A graphics card is not necessary.

```bash
git clone https://github.com/yetsax/yetsaduck
cd yetsaduck
uv run yetsaduck tour          # the tour as text, a few seconds
uv run yetsaduck tour --view   # watch it live
uv run yetsaduck drive         # steer the duck and build your own obstacle course
uv run yetsaduck test push     # one experiment, with table and plot
```

On macOS, live windows need MuJoCo's own Python: `uv run mjpython -m yetsaduck drive`.

The first start downloads the robot model and the walking network from their original repositories, pinned to one commit and checked with SHA-256.

<details>
<summary><b>What you can type while driving</b></summary>
<br>

Arrow keys walk, <kbd>Q</kbd> and <kbd>E</kbd> turn, <kbd>H</kbd> moves the head. In the terminal:

```text
add box 0.5 0.2      put an obstacle at x = 0.5 m, y = 0.2 m
step 0.5             change the height of the step (cm)
move pole1 0.6 0     move an obstacle
robot wheels         swap the legs for wheels
reset                back to the start
```

</details>

## The experiments

### Steps: legs against wheels

<img src="results/steps.png" alt="Success rate by step height for legs, legs with step contact, and wheels" width="720">

The network only ever saw flat ground. A simple wheeled version without any learning gets a little further, but one centimetre stops both.

My first guess was a missing signal: the network is told when a foot touches the floor, but not when it touches a step. So I added that signal (green line). It did not help. The limit is in what the network learned, not in what it is told.

### Pushes

<img src="results/push.png" alt="Fall rate by push force" width="720">

In training, the robot was pushed by up to 1 m/s, which is about 21 N here. Falls already begin at 16 N.

### Commands

<img src="results/dead_zone.png" alt="Commanded speed against actual speed for forward, sideways and turning" width="860">

Small commands do nothing at all. A navigator that slows down gently near its goal would simply stop moving. Mine walks at 0.1 m/s or more, or not at all.

<details>
<summary><b>More: floor and weight, random terrain, repeatability, all tour paths</b></summary>
<br>

**Floor and weight**

<img src="results/ground.png" alt="Distance and fall rate by floor friction and added weight" width="800">

**Random terrain.** This is the "before" value for my next goal, training a network that can handle steps.

<img src="results/terrain.png" alt="Distance and fall rate on random terrain" width="800">

**Repeatability.** I replayed 112 s of recorded keyboard input. From the same start, the robot ends within 0.01 cm of the recording. From a slightly different start, it ends 88 cm away. That is why every experiment here uses many random starts instead of one good run.

<img src="results/replay.png" alt="Paths of a recording and two replays" width="800">

**Tour paths** of 20 random starts

<img src="results/tour.png" alt="Map of the mini factory with 20 paths" width="560">

</details>

Every number behind the plots is in [`results/`](results). To produce them again (about four minutes on four cores):

```bash
uv run yetsaduck test all --out results
```

## How it works

```mermaid
flowchart LR
    S["3 distance sensors"] --> N
    P["Position"] --> N["<b>Navigator</b><br>simple rules<br><i>where do I go?</i>"]
    N -- "forward, sideways, turn" --> W["<b>Walking network</b><br>learned, 50 times per second<br><i>how do I step?</i>"]
    W -- "14 joint targets" --> M["<b>MuJoCo</b><br>physics"]
    M -- "joints, balance, foot contact" --> W
    M --> S
    M --> P
```

The navigator knows where the stations are, but not the obstacles. It only notices them through three distance sensors.

| File | What it does |
| :--- | :--- |
| [`robots.py`](src/yetsaduck/robots.py) | The walking duck and its wheeled version, with the same interface |
| [`tour.py`](src/yetsaduck/tour.py) | The mini factory and the navigator |
| [`experiments/`](src/yetsaduck/experiments) | One file per experiment |
| [`playground.py`](src/yetsaduck/playground.py) | The obstacle course for `drive` |
| [`upstream.py`](src/yetsaduck/upstream.py) | Downloads and checks the original robot files |
| [`web/`](web) | The browser version: MuJoCo as WebAssembly, the network in plain JavaScript |

**Can you trust the numbers?** Each run has its own random seed, so results do not depend on the number of cores. Rates come with a 95 % confidence interval. The tests repeat a sample of the published results and fail if the code no longer produces them. MuJoCo is locked to one version, because a newer one already changes the steps slightly.

## Limits

- I did not train the walking network. It is the original one from the Open Duck project.
- The navigator reads the exact position from the simulation. A real robot would have to estimate it.
- Obstacles in the tour are at fixed places. Only the start of the robot is random.
- Simulated motors and sensors are cleaner than real ones.

## Next

- [ ] Train a network on stepped ground and compare it with the results above
- [ ] Replace the exact position with camera-based perception
- [ ] Build the real robot

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
python3 -m http.server --directory web     # browser version, then open http://localhost:8000
npm --prefix web ci && npm --prefix web test
```

Python and browser version are tested against the same [reference walk](web/test/reference.json).

I am learning Python with this project and use AI assistance (Claude) for the code.

## Credits

Robot design and walking network: [Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini) and [Open Duck Playground](https://github.com/apirrone/Open_Duck_Playground) by Antoine Pirrone and contributors. Their files are not part of this repository; they are downloaded from the original source and keep their own terms. Physics: [MuJoCo](https://github.com/google-deepmind/mujoco). 3D view in the browser: [three.js](https://github.com/mrdoob/three.js).

The code in this repository is under the [MIT license](LICENSE).
