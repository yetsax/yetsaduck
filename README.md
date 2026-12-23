# YetsaDuck

**How far can you trust a learned walking policy? Testing a small two-legged robot in simulation.**

![YetsaDuck: testing a robot that learned to walk](assets/cover.jpg)

YetsaDuck is based on the open-source [Open Duck Mini v2](https://github.com/apirrone/Open_Duck_Mini), a small robot inspired by Disney's BDX droids. I use its pre-trained walking policy (ONNX) in MuJoCo, measure where it fails, and build the decision layer on top.

> This repository is the project page. I did not train the walking policy myself; that is the next step.

## Autonomous inspection tour

The robot visits four stations in a mini factory and returns to the start.

![The robot walking its route in MuJoCo, at three times the speed](assets/tour.gif)

- **Where to go:** a rule-based layer picks the next station and reacts to obstacles.
- **How to walk:** the learned policy turns each command into joint movements.
- **What it sees:** three distance sensors, for obstacles it does not know in advance.

| Stations reached | Duration | Avoidance manoeuvres | Successful runs, random start |
| :---: | :---: | :---: | :---: |
| 4 of 4 | 63 s | 6 | 8 of 8 |

<img src="assets/route.png" alt="Top view of the route, coloured by time" width="560">

## What I measured

**Small commands are ignored.** Below about 0.09 m/s forward and 0.18 m/s sideways the robot does not move. Otherwise it reaches only about 60 % of the commanded speed.

<img src="assets/dead-zone.png" alt="Commanded speed against actual speed" width="640">

**Steps are the limit.** At 0.5 cm the walking robot passes only sometimes, while a wheeled version always does. From 1 cm both fail. The policy was trained on flat ground.

<img src="assets/legs-vs-wheels.png" alt="Success rate of legs and wheels by step height" width="640">

**Runs can be repeated.** Replaying 112 s of recorded keyboard input ended 0.2 cm from the original position.

## Next steps

1. Retrain the policy on stepped terrain (0 to 3 cm) and compare before and after.
2. Add camera-based perception.
3. Build the real robot.

Python, MuJoCo, ONNX, NumPy, Matplotlib. All results come from simulation.

## Credits

Robot design and walking policy: the [Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini) project and [Open Duck Playground](https://github.com/apirrone/Open_Duck_Playground).
