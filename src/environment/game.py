"""Batched goal-conditioned Craftax-Symbolic-v1 (no autoreset), simulated on CPU with jax.vmap.

Seed -> map mapping is identical to ``craftax_obs.CraftaxEpisode``:
``key, reset_key = split(PRNGKey(seed))``; each step splits ``key`` again.

Episode termination (same rule everywhere: zero-shot, collection, eval, PPO):
  * goal achievement unlocked  -> terminated, stop_reason "goal_success"
  * player died                -> terminated, "death"
  * ``max_steps`` actions taken -> truncated, "step_limit"
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

from src.environment.observations import ACHIEVEMENT_NAMES, ACTION_NAMES, decode_symbolic, _MAP_SIZE
from src.environment.prompts import GOALS

_RT = {}


def _runtime():
    if not _RT:
        import jax
        from craftax.craftax_env import make_craftax_env_from_name
        env = make_craftax_env_from_name("Craftax-Symbolic-v1", auto_reset=False)
        params = env.default_params
        cpu = jax.devices("cpu")[0]

        def split(k):
            a, b = jax.random.split(k)
            return a, b

        _RT.update(
            jax=jax, params=params, cpu=cpu,
            reset=jax.jit(jax.vmap(env.reset_env, in_axes=(0, None)), backend="cpu"),
            step=jax.jit(jax.vmap(env.step_env, in_axes=(0, 0, 0, None)), backend="cpu"),
            split=jax.jit(jax.vmap(split), backend="cpu"),
            seedkey=jax.jit(jax.vmap(jax.random.PRNGKey), backend="cpu"),
            where=jax.jit(lambda m, a, b: jax.tree_util.tree_map(
                lambda x, y: jax.numpy.where(m.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b), backend="cpu"),
        )
    return _RT


class BatchEnv:
    """N parallel slots. Call ``reset(slot_seeds, slot_goals)`` for any subset of slots."""

    def __init__(self, n, max_steps=300, independent=False):
        """``independent``: a slot's random key advances only when that slot itself steps, so an episode depends on its seed
        and actions alone even when slots are stepped at different times (collect_async.py). With all live slots stepped
        together (every other caller) both settings give the same episodes."""
        self.n, self.max_steps, self.independent = n, max_steps, independent
        rt = _runtime()
        self.jax = rt["jax"]
        seeds = np.zeros(n, dtype=np.uint32)
        self.key, rkey = rt["split"](rt["seedkey"](seeds))
        self.obs, self.state = rt["reset"](rkey, rt["params"])
        self.obs_np = np.asarray(self.obs)
        self.ach = np.asarray(self.state.achievements).astype(bool)
        self.seed = [None] * n
        self.goal = [None] * n
        self.steps = np.zeros(n, dtype=np.int64)
        self.done = np.ones(n, dtype=bool)

    def reset(self, slot_seeds: dict, slot_goals: dict):
        rt = _runtime()
        seeds = np.zeros(self.n, dtype=np.uint32)
        mask = np.zeros(self.n, dtype=bool)
        for s, seed in slot_seeds.items():
            seeds[s], mask[s] = seed, True
            self.seed[s], self.goal[s] = seed, slot_goals[s]
            self.steps[s], self.done[s] = 0, False
        key, rkey = rt["split"](rt["seedkey"](seeds))
        obs, state = rt["reset"](rkey, rt["params"])
        m = self.jax.numpy.asarray(mask)
        self.key = rt["where"](m, key, self.key)
        self.obs, self.state = rt["where"](m, (obs, state), (self.obs, self.state))
        self.obs_np = np.asarray(self.obs)
        self.ach = np.asarray(self.state.achievements).astype(bool)

    def observation(self, s):
        return decode_symbolic(self.obs_np[s])

    def step(self, actions):
        """``actions``: list of action names (or None for inactive slots). Returns per-slot info dicts."""
        rt = _runtime()
        ids = np.array([ACTION_NAMES.index(a) if a else 0 for a in actions], dtype=np.int32)
        active = np.array([a is not None and not self.done[i] for i, a in enumerate(actions)])
        key, skey = rt["split"](self.key)
        obs, state, reward, gdone, _ = rt["step"](skey, self.state, self.jax.numpy.asarray(ids), rt["params"])
        m = self.jax.numpy.asarray(active)
        self.key = rt["where"](m, key, self.key) if self.independent else key
        self.obs, self.state = rt["where"](m, (obs, state), (self.obs, self.state))
        self.obs_np = np.asarray(self.obs)
        new_ach = np.asarray(self.state.achievements).astype(bool)
        reward, gdone = np.asarray(reward), np.asarray(gdone)
        out = []
        for i in range(self.n):
            if not active[i]:
                out.append(None)
                continue
            self.steps[i] += 1
            unlocked = [ACHIEVEMENT_NAMES[j] for j in np.flatnonzero(new_ach[i] & ~self.ach[i])]
            goal_ach = GOALS[self.goal[i]][1]
            success = bool(new_ach[i][ACHIEVEMENT_NAMES.index(goal_ach)])
            health = float(self.obs_np[i][_MAP_SIZE + 22]) * 10
            death = bool(gdone[i]) and health <= 0
            truncated = bool(not success and not death and (int(self.steps[i]) >= self.max_steps or bool(gdone[i])))
            done = bool(success or death or truncated)
            self.done[i] = done
            out.append({
                "env_reward": float(reward[i]), "new_achievements": unlocked,
                "achievements": [ACHIEVEMENT_NAMES[j] for j in np.flatnonzero(new_ach[i])],
                "goal_success": success, "done": done, "terminated": success or death, "truncated": truncated,
                "stop_reason": "goal_success" if success else "death" if death else "step_limit" if truncated else None,
                "step": int(self.steps[i]),
            })
        self.ach = new_ach
        return out
