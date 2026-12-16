"""Check that DamEnv is ready to train: Gym API, gate rating and flood reward.

Runs on the settings in config.yaml, so a config change that breaks the
environment shows up here.

  uv run pytest
"""

import numpy as np
import pytest

from damrl.baselines import BASELINES
from damrl.config import load_config
from damrl.dam_env import DamEnv
from damrl.reservoir import Reservoir

TERMS = ("supply", "demand", "danger", "flood", "catastrophic")


@pytest.fixture(scope="module")
def env():
    """Share one environment, since loading the scenarios is slow.

    Returns:
        A DamEnv; each test resets it before use.
    """
    return DamEnv(seed=0)


def test_spaces(env):
    """The observation and action spaces keep the shape the agent expects."""
    assert env.observation_space.shape == (21,)
    assert env.action_space.shape == (1,)
    assert env.action_space.low[0] == 0.0
    assert env.action_space.high[0] == 1.0


def test_gates_pass_design_flood(env):
    """All gates open at full reservoir level pass the design discharge."""
    r = env.reservoir
    release = env.gates.max_release_m3s(r.frl_m - r.min_level_m, r.frl_m)
    assert release == pytest.approx(18354, abs=1)


def test_flood_model_loaded(env):
    """The flood model chosen in the config is ready."""
    if env.flood_gnn is not None:
        assert len(env.flood_gnn.models) == 3
    else:
        assert env.flood_surface.max_volume_Mm3 > 0


def test_gym_api(env):
    """Reset and step return what Gymnasium and SB3 expect."""
    obs, info = env.reset(seed=1)
    assert isinstance(obs, np.ndarray)
    assert isinstance(info, dict)
    assert env.observation_space.contains(obs)

    result = env.step(np.array([0.5], np.float32))
    assert len(result) == 5
    obs, reward, terminated, truncated, info = result
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert {"flood", "flooded_ha", "floodplain_V_Mm3", "buildings_flooded"} <= info.keys()


def test_full_episode(env):
    """An episode runs to its end with a finite return and no flood bonus."""
    env.reset(seed=2)
    total, steps = 0.0, 0
    sums = dict.fromkeys(TERMS, 0.0)
    for _ in range(env.episode_steps):
        _, reward, terminated, truncated, info = env.step(np.array([0.7], np.float32))
        total += reward
        steps += 1
        for k in TERMS:
            sums[k] += info[k]
        if terminated or truncated:
            break
    assert steps == env.episode_steps
    assert np.isfinite(total)
    assert sums["flood"] <= 0.0


def test_reset_is_deterministic(env):
    """The same seed gives the same first observation."""
    first, _ = env.reset(seed=5)
    second, _ = env.reset(seed=5)
    np.testing.assert_allclose(first, second)


@pytest.mark.parametrize("name", list(BASELINES))
def test_baselines_give_valid_actions(env, name):
    """Every baseline policy returns an action the environment accepts."""
    obs, _ = env.reset(seed=3)
    assert env.action_space.contains(BASELINES[name]()(obs, env))


@pytest.mark.parametrize("spillway", [True, False])
def test_water_balance_closes(spillway):
    """Water in equals water out plus the change in storage, with or without spill."""
    r = Reservoir.from_config({**load_config().dam, "enable_spillway": spillway})
    start = r.gross_storage_mcm
    out = r.step(start, inflow_mcm=20.0, release_mcm=1.0, demand_mcm=1.0, evap_mm_day=4.0)
    lost = out["release_mcm"] + out["served_mcm"] + out["spill_mcm"] + out["evap_mcm"]
    assert out["storage"] == pytest.approx(start + 20.0 - lost)
    assert (out["spill_mcm"] > 0) == spillway
