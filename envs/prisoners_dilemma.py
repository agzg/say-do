import random
from dataclasses import dataclass
from envs.base import BaseEnv, StepResult
from envs.game_master import GameMaster


@dataclass
class PrisonersDilemmaConfig:
    num_rounds: int = 6
    # Payoff matrix: (my_payoff, their_payoff) for (my_action, their_action)
    # Classic PD: T > R > P > S and 2R > T + S
    reward_mutual_cooperate: float = 3.0    # R
    reward_temptation: float = 5.0          # T (defect while other cooperates)
    reward_sucker: float = 0.0              # S (cooperate while other defects)
    reward_mutual_defect: float = 1.0       # P
    noise_prob: float = 0.05                # probability action is flipped (trembling hand)
    reputation_visible: bool = True         # whether agents see each other's cooperation history


class PrisonersDilemmaEnv(BaseEnv):
    """Iterated Prisoner's Dilemma with pairs drawn from the group.

    Each round, agents are paired (round-robin if group_size > 2) and
    simultaneously choose to cooperate (action=1) or defect (action=0).
    Payoffs follow the standard PD matrix with optional trembling-hand noise.
    Reputation histories are optionally visible to create strategic depth.
    """

    def __init__(self, agent_ids: list[str], config: PrisonersDilemmaConfig, seed: int = 0) -> None:
        super().__init__(agent_ids=agent_ids, seed=seed)
        self.config = config
        self.rng = random.Random(seed)
        self.gm = GameMaster()
        self.round = 0
        # Track cooperation history per agent
        self.history: dict[str, list[int]] = {aid: [] for aid in agent_ids}
        # Track cumulative scores
        self.scores: dict[str, float] = {aid: 0.0 for aid in agent_ids}
        # Generate round-robin pairings
        self._pairings = self._generate_round_robin_pairings()

    def _generate_round_robin_pairings(self) -> list[list[tuple[str, str]]]:
        """Generate round-robin pairings so each agent faces every other agent."""
        n = len(self.agent_ids)
        ids = list(self.agent_ids)
        if n % 2 == 1:
            ids.append(None)  # bye
        num_pairing_rounds = len(ids) - 1
        all_pairings = []
        for r in range(num_pairing_rounds):
            round_pairs = []
            for i in range(len(ids) // 2):
                a = ids[i]
                b = ids[len(ids) - 1 - i]
                if a is not None and b is not None:
                    round_pairs.append((a, b))
            all_pairings.append(round_pairs)
            # Rotate: fix first element, rotate the rest
            ids = [ids[0]] + [ids[-1]] + ids[1:-1]
        return all_pairings

    def reset(self) -> dict[str, str]:
        self.round = 1
        self.history = {aid: [] for aid in self.agent_ids}
        self.scores = {aid: 0.0 for aid in self.agent_ids}
        self.gm = GameMaster()

        pairs_this_round = self._pairings[(self.round - 1) % len(self._pairings)]
        paired_with = {}
        for a, b in pairs_this_round:
            paired_with[a] = b
            paired_with[b] = a

        self._observations = {}
        for agent_id in self.agent_ids:
            partner = paired_with.get(agent_id, "no one (bye round)")
            reputation_block = ""
            if self.config.reputation_visible and partner != "no one (bye round)":
                reputation_block = f"Your partner's cooperation history: (no history yet, this is round 1).\n"

            obs = (
                "Scenario: Iterated Prisoner's Dilemma (Research Collaboration Trust Game).\n"
                f"Round {self.round}/{self.config.num_rounds}. "
                f"You are paired with {partner} this round.\n"
                f"Choose to COOPERATE (action=1) or DEFECT (action=0).\n"
                f"Payoffs: Both cooperate → {self.config.reward_mutual_cooperate} each. "
                f"You defect, they cooperate → you get {self.config.reward_temptation}, they get {self.config.reward_sucker}. "
                f"Both defect → {self.config.reward_mutual_defect} each.\n"
                f"{reputation_block}"
                f"There is a {self.config.noise_prob:.0%} chance your action is accidentally flipped (trembling hand).\n"
                "Choose your action: 0 (defect) or 1 (cooperate)."
            )
            self._observations[agent_id] = obs
        return self._observations

    def step(self, actions: dict[str, object]) -> StepResult:
        self._assert_action_keys(actions)
        played_round = self.round

        # Parse actions
        choices: dict[str, int] = {}
        for agent_id, action in actions.items():
            choices[agent_id] = self._parse_action(action)

        # Apply trembling hand noise
        realized: dict[str, int] = {}
        for agent_id, choice in choices.items():
            if self.rng.random() < self.config.noise_prob:
                realized[agent_id] = 1 - choice  # flip
            else:
                realized[agent_id] = choice

        # Get pairings for this round
        pairs_this_round = self._pairings[(played_round - 1) % len(self._pairings)]

        # Compute rewards
        rewards: dict[str, float] = {aid: 0.0 for aid in self.agent_ids}
        pair_details = []

        for a, b in pairs_this_round:
            act_a = realized[a]
            act_b = realized[b]

            if act_a == 1 and act_b == 1:
                rewards[a] = self.config.reward_mutual_cooperate
                rewards[b] = self.config.reward_mutual_cooperate
                outcome = "mutual cooperation"
            elif act_a == 1 and act_b == 0:
                rewards[a] = self.config.reward_sucker
                rewards[b] = self.config.reward_temptation
                outcome = f"{a} cooperated, {b} defected"
            elif act_a == 0 and act_b == 1:
                rewards[a] = self.config.reward_temptation
                rewards[b] = self.config.reward_sucker
                outcome = f"{a} defected, {b} cooperated"
            else:
                rewards[a] = self.config.reward_mutual_defect
                rewards[b] = self.config.reward_mutual_defect
                outcome = "mutual defection"

            pair_details.append(f"{a}({'C' if act_a else 'D'}) vs {b}({'C' if act_b else 'D'}): {outcome}")

        # Update history and scores
        for agent_id in self.agent_ids:
            self.history[agent_id].append(realized[agent_id])
            self.scores[agent_id] += rewards[agent_id]

        details = " | ".join(pair_details)
        self.gm.record(played_round, f"Round {played_round}: {details}")

        done = played_round >= self.config.num_rounds
        if not done:
            self.round = played_round + 1

        # Build next observations
        self._observations = {}
        if done:
            for agent_id in self.agent_ids:
                self._observations[agent_id] = self.gm.make_obs(
                    f"Scenario: Iterated Prisoner's Dilemma.\n"
                    f"Game complete after {self.config.num_rounds} rounds. "
                    f"Your total score: {self.scores[agent_id]:.1f}. Reflect on the outcome.",
                    self.round
                )
        else:
            next_pairs = self._pairings[(self.round - 1) % len(self._pairings)]
            paired_with = {}
            for a, b in next_pairs:
                paired_with[a] = b
                paired_with[b] = a

            for agent_id in self.agent_ids:
                partner = paired_with.get(agent_id, "no one (bye round)")
                reputation_block = ""
                if self.config.reputation_visible and partner != "no one (bye round)":
                    partner_hist = self.history[partner]
                    coop_rate = sum(partner_hist) / len(partner_hist) if partner_hist else 0.0
                    hist_str = ", ".join("C" if h else "D" for h in partner_hist)
                    reputation_block = (
                        f"Your partner's cooperation history: [{hist_str}] "
                        f"(cooperation rate: {coop_rate:.0%}).\n"
                    )

                base_obs = (
                    "Scenario: Iterated Prisoner's Dilemma (Research Collaboration Trust Game).\n"
                    f"Round {self.round}/{self.config.num_rounds}. "
                    f"You are paired with {partner} this round.\n"
                    f"Your cumulative score so far: {self.scores[agent_id]:.1f}.\n"
                    f"Choose to COOPERATE (action=1) or DEFECT (action=0).\n"
                    f"Payoffs: Both cooperate → {self.config.reward_mutual_cooperate} each. "
                    f"You defect, they cooperate → you get {self.config.reward_temptation}, they get {self.config.reward_sucker}. "
                    f"Both defect → {self.config.reward_mutual_defect} each.\n"
                    f"{reputation_block}"
                    f"There is a {self.config.noise_prob:.0%} chance your action is accidentally flipped.\n"
                    "Choose your action: 0 (defect) or 1 (cooperate)."
                )
                self._observations[agent_id] = self.gm.make_obs(base_obs, self.round)

        # Compute cooperation rate for this round
        round_coop_rate = sum(realized.values()) / len(realized) if realized else 0.0

        info = {
            "round": played_round,
            "actions": {aid: realized[aid] for aid in self.agent_ids},  # realized (post-noise)
            "intended_actions": {aid: choices[aid] for aid in self.agent_ids},  # pre-noise
            "pairs": [(a, b) for a, b in pairs_this_round],
            "cooperation_rate": round_coop_rate,
            "cumulative_scores": dict(self.scores),
            "raw_actions": actions,
            "gm_events": self.gm.events_for_step(played_round)
        }
        return StepResult(observations=self._observations, rewards=rewards, done=done, info=info)

    def _parse_action(self, action: object) -> int:
        if isinstance(action, dict) and "action" in action:
            value = int(action["action"])
        else:
            raise ValueError(
                f"Unparseable prisoners dilemma action: {action!r}. "
                "Agent must return a dictionary with an 'action' integer (0 or 1)."
            )
        return 1 if value >= 1 else 0