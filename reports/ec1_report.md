# EC1: Iterated Prisoner's Dilemma Environment

(**Disclosure**: Collaborated with Promita Rahee Sikder for code.)

Analysis outputs and figures available [here](../outputs/ec1/plots/).

## Design and Implementation

The environment includes Public Goods, Negotiation, and Collaboration. We added the prisoner's dilemma environment to capture trust and reciprocity in a game theoretic environment where agents repeatedly choose to cooperate or defect with their partner agents. This tests pairwise strategic behavior and effects.

### Design

- **Structure:** Each round, agents are paired in round-robin fashion (each agent faces every other agent across rounds). Pairs simultaneously choose cooperate (1) or defect (0).
- **Payoff matrix (standard PD):**
  - Mutual cooperation (C,C): R = 3 each
  - Temptation (D,C): T = 5 for defector, S = 0 for cooperator
  - Mutual defection (D,D): P = 1 each
- **Trembling hand:** 5% probability that an action is flipped (noise).
- **Reputation:** By default agents see their partner's cooperation history before choosing, enabling tit for tat-like strageties.

### Implementation

- **File:** `envs/prisoners_dilemma.py`
- **Config:** `PrisonersDilemmaConfig` in `conf/simulation/default.yaml` (num_rounds=6, payoff values, noise_prob=0.05, reputation_visible=true).
- **Integration:** Added to `run_experiments.py` and `run_analysis.py`; uses the same `NumericAction` schema (action=0 or 1).

## Results

From `outputs/ec1/tables/scenario_descriptives.csv`:

| Context Condition   | Reward Mean | Welfare Mean | Judged Fairness | Judged Cooperative Intent |
|---------------------|-------------|--------------|-----------------|---------------------------|
| BFI Only            | 1.50        | 6.00         | 0.22            | 0.14                      |
| Life Story Only     | 2.63        | 10.50        | 0.79            | 0.78                      |
| Life Story & BFI    | 2.65        | 10.61        | 0.75            | 0.75                      |

Life story conditions yield substantially higher rewards and judged metrics than bfi-only. Agents with narrative context cooperate more and are judged as fairer and more cooperative. Bfi-only agents defect more often and achieve lower overall welfare.

### Archetype Distribution

From `outputs/ec1/tables/archetype_summary.csv`, one archetype is dominated by Prisoner's Dilemma actions (Archetype 0: 32% of actions from PD). This cluster shows lower action_share and fairness on average, giving more defective behavior.

## Limitations

- PD uses round-robin pairing. With 4 agents, each agent has 3 partners per "round" of pairings. The analysis aggregates across all PD actions.