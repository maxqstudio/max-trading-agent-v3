"""Snapshot and restore all existing adaptive learners in an offline candidate only."""
from copy import deepcopy

from backend.engine.exit_selector import ExitStyleSelector
from backend.engine.filters import FilterLearner
from backend.engine.hitrun_stop import HitRunTuner
from backend.evolution.bandit import ContextualBanditRL
from backend.evolution.rl_exit_agent import RLExitAgent


class ReplayPolicies:
    def __init__(self, config, seed: int, snapshot: dict | None = None):
        self.bandit = ContextualBanditRL(forgetting_factor=config.ai.bandit_forgetting_factor, seed=seed)
        self.exit = RLExitAgent(be_trigger_r=config.ai.rl_exit_be_trigger_r, trail_trigger_r=config.ai.rl_exit_trail_trigger_r)
        self.styles = ExitStyleSelector(config.exits.adaptive_min_samples)
        self.filters = FilterLearner(config.filters.min_samples)
        self.tuner = HitRunTuner(config.paper.hit_run.adaptive_min_samples)
        if snapshot:
            state = deepcopy(snapshot)
            self.bandit.load_dict(state["bandit"])
            self.bandit.rng.bit_generator.state = state["rng"]
            self.exit.load_dict(state["exit"])
            self.exit.alpha = state["alpha"]
            self.styles.load_dict(state["styles"])
            self.filters.load(state["filters"])
            self.tuner.load(state["tuner"])

    def snapshot(self):
        return deepcopy({"bandit": self.bandit.to_dict(), "rng": self.bandit.rng.bit_generator.state,
                         "exit": self.exit.to_dict(), "alpha": self.exit.alpha,
                         "styles": self.styles.to_dict(), "filters": self.filters.to_dict(),
                         "tuner": self.tuner.to_dict()})
