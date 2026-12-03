"""rl/arm: the contract's indices, the reference, the request schedules, the cost's masks, the hand rules, the score."""

import math

import pytest
import torch

from ph_k1.model import load_k1
from rl.arm import contract as C
from rl.arm.task import ArmParams, ArmScore, ArmTask

DT = 0.02


@pytest.fixture(scope="module")
def task():
    return ArmTask(load_k1(dtype=torch.float64), dtype=torch.float64)


def rng(seed=0):
    g = torch.Generator().manual_seed(seed)
    return lambda *shape: torch.rand(*shape, generator=g, dtype=torch.float64)


def test_index_trap():
    assert C.JOINT_NAMES[C.RSP] == "ARight_Shoulder_Pitch" and C.RSP == 6
    assert C.RSP_ACTION == 2 and C.REAL2SIM[C.RSP_ACTION] == C.RSP
    assert C.RIGHT_ARM_OBS["ARight_Shoulder_Pitch"] == (8, 30, 52)
    con = C.Contract(torch.float64)
    a = torch.zeros(1, C.NUM_ACTIONS, dtype=torch.float64)
    a[0, C.RSP_ACTION] = 1.0
    moved = (con.decode(a) - con.default_qpos).abs()[0] > 0
    assert moved.nonzero().flatten().tolist() == [C.RSP]          # the action entry moves real joint 6 only


def test_observe_appends_request():
    con = C.Contract(torch.float64)
    B = 3
    theta = con.default_qpos.expand(B, -1).clone()
    theta[:, C.RSP] = -1.0
    quat = torch.tensor([[1.0, 0, 0, 0]], dtype=torch.float64).expand(B, -1)
    z3, z22 = torch.zeros(B, 3, dtype=torch.float64), torch.zeros(B, 22, dtype=torch.float64)
    obs = con.observe(theta, z22, z3, quat, z22, torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64))
    assert obs.shape == (B, C.OBS_DIM) and obs[:, C.REQUEST_COLUMN].tolist() == [0.0, 1.0, 1.0]
    assert torch.allclose(obs[:, 8], torch.full((B,), -1.0, dtype=torch.float64))   # column 8 = right shoulder pitch


def test_reference_is_a_damped_spring_below_the_slew_limit(task):
    mem = {"t": torch.zeros(1), "request": torch.ones(1), "timer": torch.zeros(1), "ref": torch.zeros(1)}
    mem = {k: v.double() for k, v in mem.items()}
    refs = []
    for _ in range(50):
        mem = task.advance_reference(mem, DT)
        refs.append(float(mem["ref"]))
    n = torch.arange(1, 51, dtype=torch.float64)
    expect = -math.pi / 2 * (1 - torch.exp(-n * DT / 0.35))
    assert torch.allclose(torch.tensor(refs, dtype=torch.float64), expect, atol=1e-12)
    assert max(abs(refs[0]), *(abs(b - a) for a, b in zip(refs, refs[1:]))) / DT < 6.0   # firmware arm slew


def test_memory_is_never_written_in_place(task):
    r = rng()
    mem = task.new_memory(8, r, "train")
    before = {k: v.clone() for k, v in mem.items()}
    m2 = task.update_request(mem, DT, r, "train")
    m3 = task.advance_reference(m2, DT)
    task.reset_memory(m3, torch.tensor([1, 3]), r, "train")
    for k in mem:
        assert torch.equal(mem[k], before[k]), k


def test_score_schedule_gives_ten_requests_per_minute(task):
    mem = task.new_memory(1, rng(), "score")
    on = []
    for _ in range(3000):
        mem = task.update_request(mem, DT, rng(), "score")
        on.append(float(mem["request"]))
    on = torch.tensor(on)
    starts = ((on[1:] > 0.5) & (on[:-1] < 0.5)).nonzero().flatten() + 1
    assert len(starts) == 10
    assert abs(float(starts[0] + 1) * DT - 3.0) < 1e-9          # first request at 3 s
    assert int(on[starts[0]:starts[0] + 100].sum()) == 75       # on for 1.5 s


def test_train_schedule_is_about_half_on(task):
    r = rng(1)
    mem = task.new_memory(512, r, "train")
    share = 0.0
    for _ in range(1500):
        mem = task.update_request(mem, DT, r, "train")
        share += float(mem["request"].mean())
    assert 0.40 < share / 1500 < 0.60


def test_cost_reference_pose_and_masks(task):
    mem = {"ref": torch.tensor([-1.0], dtype=torch.float64)}
    x = task.x_opt(mem)
    home = task.default_qpos
    assert float(x[0, C.RSP]) == -1.0
    assert torch.equal(torch.cat((x[0, :C.RSP], x[0, C.RSP + 1:])), torch.cat((home[:C.RSP], home[C.RSP + 1:])))
    for i in C.RIGHT_ARM_ACTIONS:
        assert float(task.excess_mask[i]) == 0.0
    assert float(task.excess_mask.sum()) == C.NUM_ACTIONS - 4


def test_holding_torque_and_hand_rules(task):
    horiz = torch.tensor([-math.pi / 2], dtype=torch.float64)
    assert abs(float(task.holding_torque(horiz)) + 1.549) < 0.005          # 1.55 N.m (MuJoCo statics agreed)
    assert float(task.rule_action(horiz, "A")) == pytest.approx(-1.772, abs=2e-3)
    assert float(task.rule_action(horiz, "B")) == pytest.approx(-2.214, abs=2e-3)   # the known answer


def test_score_counts_a_tracked_raise_and_not_a_sagging_one():
    p = ArmParams()
    sc = ArmScore(2, p, DT)
    task_like_ref = torch.zeros(2, dtype=torch.float64)
    for k in range(int(9.0 / DT)):
        t = (k + 1) * DT
        on = 3.0 <= t < 4.5
        goal = p.goal_rad if on else 0.0
        task_like_ref = task_like_ref + (goal - task_like_ref) * (1 - math.exp(-DT / p.tau_s))
        angle = torch.stack((task_like_ref[0], task_like_ref[1] * 0.77))   # robot 1 sags (about rule A)
        sc.update(angle, torch.full((2,), -2.2, dtype=torch.float64), torch.full((2,), float(on)),
                  task_like_ref, torch.zeros(2, dtype=torch.bool))
    s = sc.summary()
    assert s["requests"] == 2.0
    assert sc.completed.tolist() == [1.0, 0.0]
    assert sc.err_sum[0] / sc.holds[0] < 6.0 < sc.err_sum[1] / sc.holds[1]
    assert s["hold_action"] == pytest.approx(-2.2)


def test_score_drops_a_raise_when_the_robot_falls():
    p = ArmParams()
    sc = ArmScore(1, p, DT)
    ref = torch.zeros(1, dtype=torch.float64)
    for k in range(int(9.0 / DT)):
        t = (k + 1) * DT
        on = 3.0 <= t < 4.5
        ref = ref + ((p.goal_rad if on else 0.0) - ref) * (1 - math.exp(-DT / p.tau_s))
        sc.update(ref, torch.zeros(1), torch.tensor([float(on)]), ref, torch.tensor([4.5 <= t < 4.6]))
    assert sc.completed.tolist() == [0.0]


def test_request_changes_only_in_update_request(task):
    """The reference moves, the request and its timer do not: only update_request changes them (between steps)."""
    mem = task.new_memory(4, rng(2), "train")
    mem = {**mem, "request": torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float64)}
    after = task.advance_reference(mem, DT)
    for k in mem:
        if k != "ref":
            assert torch.equal(after[k], mem[k]), k
    assert not torch.equal(after["ref"], mem["ref"])


@pytest.mark.parametrize("deg, table", [(0, 0.02), (45, 1.11), (90, 1.55)])
def test_holding_torque_equals_mujoco_statics(task, deg, table):
    """The holding-torque table (the plant's kinematics) against MuJoCo's bias force at rest on the same model:
    trunk upright, the other joints at home.  Measured 3 Dec 2026: equal to 2e-5 N.m at 0, 45 and 90 deg."""
    mujoco = pytest.importorskip("mujoco")
    from ph_k1.model import load_mj

    model = load_k1(dtype=torch.float64)
    mj = load_mj(model.xml_path)
    d = mujoco.MjData(mj)
    angle = -math.radians(deg)
    d.qpos[2], d.qpos[3] = 0.55, 1.0
    d.qpos[7:] = C.DEFAULT_QPOS
    d.qpos[7 + C.RSP] = angle
    mujoco.mj_forward(mj, d)
    mj_hold = float(d.qfrc_bias[6 + C.RSP])            # the torque that holds the arm still (no speed: gravity only)
    ours = float(task.holding_torque(torch.tensor([angle], dtype=torch.float64)))
    assert ours == pytest.approx(mj_hold, rel=0.02, abs=1e-3)
    assert abs(ours) == pytest.approx(table, abs=0.01)


def test_in_run_evaluation_meets_the_same_pushes_every_call():
    """ArmEval: two calls on one network give the same numbers, and the training's random stream is untouched.  The old
    way (same_pushes=False) gave each call new pushes (Journal step 17, mistake 18): it must still differ, or this test
    could not see pushes at all."""
    from rl.arm.env import ArmConfig
    from rl.arm.evaluate import ArmEval

    hold = lambda o: torch.zeros(8, C.NUM_ACTIONS)  # noqa: E731  (targets = the default pose)
    torch.manual_seed(5)
    ev = ArmEval(ArmConfig(num_envs=8, dtype="float32", seed=1), robots=8, seconds=20.0)
    before = torch.get_rng_state()
    a, b = ev(hold), ev(hold)
    assert torch.equal(torch.get_rng_state(), before)
    assert a == b
    old = ArmEval(ArmConfig(num_envs=8, dtype="float32", seed=1), robots=8, seconds=20.0, same_pushes=False)
    c, d = old(hold), old(hold)
    assert c != d
    assert c == a        # the first call is the same in both ways: the start policy's numbers do not change
