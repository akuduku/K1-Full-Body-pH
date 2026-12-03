# A1: raise the right arm on a request

A small task with a known answer, used to test the gradient learner (`Model Based RL`, `mbrl/grad`). The robot
stands. While a 0/1 request is on, it raises the right arm forward to horizontal and holds it. When the request goes
off, it lowers the arm.

The known answer comes from the right shoulder's soft PD spring: kp = 3.95 N·m/rad, against a gravity torque of
1.55 N·m at horizontal. A target of "horizontal" therefore leaves the arm about 21° low (rule A). The
gravity-corrected target, horizontal + holding torque / kp, holds it (rule B, action about −2.21).

## The interface (`contract.py`)

The stand agent's 72 inputs, then the request: 73 inputs, the same 22 actions, the same gains and decode. Index trap:
the right shoulder pitch is real joint 6, action entry 2, and input columns 8 (angle), 30 (speed) and 52 (last action).
Plant joint 2 is the left shoulder pitch. The module refuses to load if the names and indices disagree.

## The task (`task.py`): written once, used by both plants

`task.py` holds the request, the reference, the cost and the scores. It holds no plant. The C++ plant runs it in
`env.py` (scoring, evaluation, export, video). The differentiable Python plant runs it in `Model Based RL`
`mbrl/grad/arm_env.py`, and the learner differentiates that copy.

* **Request**: during training, random on (1–2 s) and off (0.5–2.5 s) periods, about half the time on. For scoring,
  a fixed schedule: from 3 s, on 1.5 s, off 4.5 s, so 10 requests in 60 s.
* **Reference**: the right shoulder pitch's reference follows the request like a damped spring (τ = 0.35 s; the
  firmware's arm targets move at most 6 rad/s).
* **Cost**: the stand task's eleven smooth terms with their weights, against one reference pose x_opt(t), which is
  the home pose with the reference in the right shoulder pitch:

| Term | Stand task | A1 |
| --- | --- | --- |
| `similar_to_default` (pose error, L1) | distance to home, all 22 joints | distance to x_opt(t) |
| `action_excess` (actions above 1 in size) | all 22 joints | the 4 right-arm actions left out |
| `arm_track` | – | (right shoulder pitch − reference)², weight `w_track` (stage S6 sets it; `train.py --w-track`) |

  Term 2 at a window's end keeps the stand's form, against x_opt. `ArmParams(cost="stand+track")` is the stand cost
  with `arm_track` on top. It is used once, in stage S4, to measure how far short of horizontal the arm stops.
* **Scores** (`ArmScore`, no derivative): completed raises, hold error, and hold action. A completed raise is within
  5° of the reference for 1 s while requested, then back within 10° of home at most 1 s after the request ends,
  without a fall. Hold error and hold action are taken over the last 0.5 s of each request.

## Run it

    python rl/arm/evaluate.py --policy logs/<run>/deploy_120.bin -B 128 --seeds 3         # the learner
    python rl/arm/evaluate.py --policy ../Model\ Based\ RL/policies/grad-stand-v1c_80.pt \
        --spreads ../Model\ Based\ RL/steps/A1_spreads.json --rule B [--quiet]             # a hand rule
    python rl/arm/eval_mujoco.py --policy <same> [--rule A|B] [--push 0.3] [--viewer]      # the same in MuJoCo
    python rl/arm/export.py logs/<run>/model_120.pt                                        # -> deploy_120.bin (73 -> 22)

The evaluation plays one 60 s episode per robot under the scoring schedule, in the training's world (pushes, sensor
noise, gain errors, 10–70 ms delays) or, with `--quiet`, without them. It prints falls (also those with no raise
asked), completed raises of 10, hold error, hold action and watts. Its result also has `fell_settled` and
`watts_settled`: no raise asked and the arm's reference back within 2° of home. The learner's stand guard uses these,
because "request off" alone includes lowering the arm (rule B pays 4.4–4.7 W there, the start policy 2.6 W).

A stand checkpoint (72 inputs) is widened when it is loaded: the request gets weight 0, so the actions are the same.
`--spreads` replaces the normaliser spreads of the right arm's inputs. Without them the stand network falls on every
raise (stage S0: 8 of 8), because a raised arm is an input about 65 spreads from anything it saw.

`--rule A|B` (`baselines.py`) keeps the network for every joint and drives the right shoulder pitch by the hand rule.

`video.py` films one quiet 12 s episode with two raises. It also draws the energy figure: the Hamiltonian's tanks,
the robot's energy book, the shoulder's angle against its reference, and its coil heat. The C++ plant books energy
per robot only, so the shoulder's own book (supplied, copper and gearbox energy per joint) comes from the Python plant.

## Measured with the start policy (quiet, 12 s, two requests)

| | pH plant (C++) | MuJoCo |
| --- | --- | --- |
| start policy (request ignored) | hold error 90.1° | 90.1° |
| rule A | 23.2°, action −1.72 | 23.2°, −1.72 |
| rule B | 2.5°, action −2.16, 2 of 2 raises | 2.5°, −2.16, 2 of 2 |

The hold error is measured against horizontal, so it includes the reference's own lag. Over the last 0.5 s of a 1.5 s request the reference is still 5.2° to 1.3° short.

The steps, their bars and the Kaggle run: `Model Based RL/steps/A1.sh` and `docs/designs/a1_arm_raise_design.md`.
