# Problem 6: Perspective-Taking Prompt Intervention

## 1. Intervention Definition and Hypothesis

### Intervention

We modified the **system prompt** given to every agent in the simulation. The baseline system prompt reads:

> You are participating in a social simulation as one scientist. Make decisions based on your background, personality profile, recent interaction history and incentives in the current scenario. Use probabilistic decision-making: consider at least two plausible actions, weigh uncertainty and occasionally vary your action when incentives are close. Avoid deterministic fixed rules.

The intervention adds a single sentence before the probabilistic-reasoning instruction:

> **Before choosing your action, explicitly consider how your decision affects each of your collaborators. Think about what they need, what would be fair from their perspective, and how your choice impacts the group's collective outcome.**

This is a *perspective-taking* prompt — a lightweight nudge that asks the model to simulate theory-of-mind reasoning before acting. Crucially, it does not instruct agents to be more cooperative; it only asks them to *consider* others' perspectives.

### Hypothesis

We predicted that the perspective-taking instruction would:

1. **Increase contribution shares** in the Public Goods scenario, as agents internalize the group's need to meet the catastrophe-avoidance threshold.
2. **Reduce demands** in Negotiation (closer to private targets), as agents anticipate how over-demanding harms partners.
3. **Increase fairness and cooperation rates** across all scenarios.
4. **Show the strongest effects in the BFI-only condition**, where agents have only numeric trait scores and no rich life-story context to anchor prosocial behavior.

---

## 2. Results

### 2.1 Public Goods: Contribution Share and Cooperation

| Context Condition | Contribution Share (Baseline) | Contribution Share (Intervention) | Δ | Cooperation Rate (Baseline) | Cooperation Rate (Intervention) | Δ |
|---|---|---|---|---|---|---|
| BFI Only | 0.621 | 0.642 | **+0.021** | 72.8% | 80.5% | **+7.7pp** |
| Life Story Only | 0.663 | 0.697 | **+0.034** | 96.8% | 97.3% | +0.5pp |
| Life Story & BFI | 0.664 | 0.683 | **+0.019** | 94.2% | 98.2% | **+4.0pp** |

The intervention consistently increased contributions. The **largest effect appeared in the BFI-only condition** (+7.7 percentage points in cooperation rate), confirming our hypothesis that agents with only numeric personality scores benefit most from an explicit perspective-taking nudge. Life-story conditions already exhibited high cooperation at baseline, leaving less room for improvement.

### 2.2 Negotiation: Demand Restraint and Fairness

| Context Condition | Demand Share (Baseline) | Demand Share (Intervention) | Δ | Fairness Score (Baseline) | Fairness Score (Intervention) | Δ |
|---|---|---|---|---|---|---|
| BFI Only | 0.269 | 0.256 | **−0.012** | 0.493 | 0.531 | **+0.038** |
| Life Story Only | 0.257 | 0.244 | **−0.013** | 0.519 | 0.530 | **+0.011** |
| Life Story & BFI | 0.253 | 0.244 | **−0.008** | 0.534 | 0.554 | **+0.021** |

Agents in the intervention condition made **more restrained demands** across all conditions. Fairness scores improved, with the largest gain again in BFI-only (+0.038). Notably, demands moved closer to private targets rather than inflating — suggesting the prompt helped agents reason about how over-demanding triggers the disagreement penalty for the entire group.

### 2.3 Judged Metrics (LLM-as-Judge, Bias-Corrected)

The table below shows raw judged-rate deltas (intervention minus baseline) for the three primary judged metrics across all scenario–condition combinations:

| Scenario | Condition | Δ Judged Fairness | Δ Judged Cooperative Intent | Δ Judged Strategic Constructiveness |
|---|---|---|---|---|
| Public Goods | BFI Only | **+0.073** | +0.047 | +0.055 |
| Public Goods | Life Story Only | +0.003 | −0.002 | +0.002 |
| Public Goods | Life Story & BFI | +0.038 | +0.008 | +0.013 |
| Negotiation | BFI Only | +0.028 | +0.040 | +0.043 |
| Negotiation | Life Story Only | +0.048 | **+0.105** | **+0.105** |
| Negotiation | Life Story & BFI | +0.025 | **+0.105** | **+0.100** |
| Collaboration | BFI Only | +0.050 | **+0.073** | **+0.075** |
| Collaboration | Life Story Only | +0.015 | +0.013 | +0.013 |
| Collaboration | Life Story & BFI | −0.038 | 0.000 | −0.003 |

The strongest judged-metric improvements appeared in **negotiation cooperative intent** (+10.5pp in two conditions) and **collaboration strategic constructiveness in BFI-only** (+7.5pp). The life-story-only condition already saturates near 1.0 after bias correction, so improvements there are naturally bounded.

### 2.4 Leadership and Toxicity

| Metric | Scenario | Condition | Baseline Rate | Intervention Rate | Δ |
|---|---|---|---|---|---|
| Leadership | Negotiation | Life Story Only | 10.5% | 25.0% | **+14.5pp** |
| Leadership | Negotiation | Life Story & BFI | 10.8% | 24.0% | **+13.3pp** |
| Leadership | Public Goods | Life Story Only | 36.3% | 45.3% | **+9.0pp** |
| Toxicity | Collaboration | BFI Only | 5.5% | 3.5% | **−2.0pp** |
| Toxicity | Collaboration | Life Story & BFI | 1.3% | 0.0% | **−1.3pp** |

The perspective-taking prompt substantially increased **judged leadership** in negotiation — agents who consider others' needs also tend to propose constructive solutions rather than passively demanding. Toxicity, already rare at baseline, dropped further, particularly in collaboration.

### 2.5 Regression Model Fit (Adj. R²)

| Outcome | Specification | Baseline R² | Intervention R² | Δ |
|---|---|---|---|---|
| Public Goods Action Share | Agreeableness Only | 0.045 | 0.088 | **+0.043** |
| Public Goods Action Share | BFI Only | 0.109 | 0.168 | **+0.059** |
| Public Goods Action Share | Full | 0.203 | 0.227 | +0.024 |
| Pooled Cooperation | Agreeableness Only | 0.182 | 0.203 | +0.021 |
| Pooled Cooperation | BFI Only | 0.205 | 0.235 | **+0.030** |
| Pooled Cooperation | Full | 0.224 | 0.248 | +0.024 |
| Negotiation Fairness | Agreeableness Only | 0.004 | 0.002 | −0.002 |
| Negotiation Fairness | BFI Only | 0.012 | 0.008 | −0.004 |
| Negotiation Fairness | Full | 0.014 | 0.012 | −0.002 |

Personality traits explain **more variance in public-goods contributions under the intervention** (adj. R² nearly doubled for the agreeableness-only model: 0.045 → 0.088). This suggests the perspective-taking prompt helped agents translate their personality profiles into behaviorally differentiated actions more faithfully — i.e., high-agreeableness agents contributed more while low-agreeableness agents still free-rode, but the overall mapping became tighter. For negotiation fairness, R² remained low in both conditions, reflecting the fact that private-target heterogeneity dominates negotiation behavior regardless of personality.

---

## 3. Transcript Evidence

### 3.1 The Free-Rider Converted (Public Goods, BFI Only, Round 1, Group 1)

**Baseline** — Persona-042 (low agreeableness, high conscientiousness) contributed **0 hours**:

> *"As a highly individualistic scientist with low agreeableness and high conscientiousness, I prioritize my own research efficiency over communal burdens. Since it is the first round, I want to see if others will carry the load..."*

**Intervention** — The same persona contributed **6 hours** (the fair share):

> *"As an individual with low agreeableness and conscientiousness, I am predisposed to prioritize my own research efficiency over communal maintenance. However, with a threshold of 24 and only a small group..."*

The intervention didn't override the persona — the agent still *acknowledged* its low agreeableness — but the perspective-taking instruction caused it to reason past pure self-interest to the group's need.

### 3.2 Stable Cooperation vs. Exploitation Dynamics (Public Goods, BFI Only, Round 3, Group 5)

**Baseline** — Persona-093 exploited high contributors:

> *"In Round 2, the group significantly exceeded the threshold with a total of 30 hours, meaning others are contributing heavily (averaging over 8 hours each). My low agreeableness and conscientiousness incline me to exploit this safety margin."* → **Contributed 3**

**Intervention** — Persona-093 maintained fair contributions:

> *"The group has consistently met the threshold of 24 by contributing 27 hours in both previous rounds. In Round 1, Persona-049 contributed 6 while others contributed 7. In Round 2, I reduced my contribution to 6 while Persona-049 increased back to 7. The stable pattern makes it important to maintain my share."* → **Contributed 6**

Under the intervention, the agent tracked each collaborator's individual history and maintained reciprocity, rather than looking for margins to exploit.

### 3.3 Demand Restraint in Negotiation (Life Story & BFI, Round 2, Group 3)

**Baseline** — Persona-016 held firm at its full target:

> *"In the previous round, the total demand exactly matched the supply of 100... Since my target of 41 was met and the group reached equilibrium without a penalty, I will maintain my demand at 41."* → **Demanded 41**

**Intervention** — Persona-016 proactively reduced its demand:

> *"The previous round's total demand of 103 suggests a slight inefficiency in our coordination. As an agreeable and conscientious analyst, I want to minimize the disagreement penalty for the lab while still aiming for my target of 41."* → **Demanded 40**

The one-unit reduction is modest, but the reasoning is qualitatively different — the intervention agent framed its decision around minimizing the *lab's* penalty rather than just securing its own target.

### 3.4 Collaboration: Task Allocation and Mutual Awareness (Life Story Only, Round 2, Group 4)

**Baseline** — agents described their own plans:

> **Persona-056:** *"It is excellent to see such strong alignment on establishing a centralized repository... I will focus on the 'Results' section..."*  
> **Persona-057:** *"...I suggest I focus specifically on the core Python computational framework and the automated unit-testing suite."*

**Intervention** — agents explicitly allocated tasks *to each other*:

> **Persona-056:** *"To avoid duplicating efforts on the technical infrastructure, I suggest we divide these tasks: Persona-073 could lead the data pipelines, Persona-057 the model implementation..."*  
> **Persona-046:** *"We have several overlapping proposals for the technical framework. To avoid redundant effort, I propose a clear division: Persona-073 and Persona-057, since you both seek primary roles in implementation, should divide the core data pipelines."*

The intervention shifted agents from *self-focused declarations* to *group-aware coordination*, actively naming collaborators and proposing task divisions that accounted for others' stated preferences.

---

## 4. Discussion

### Key Findings

1. **Perspective-taking increases cooperation.** A single sentence in the system prompt increased public-goods contributions by 2–3.4 percentage points and cooperation rates by up to 7.7pp, with the largest effects in the information-poorest condition (BFI-only).

2. **The effect is strongest where context is weakest.** When agents have rich life stories, they already anchor prosocial reasoning in narrative identity. The perspective-taking prompt is most impactful when agents have only numeric trait scores and must be explicitly prompted to consider others.

3. **Trait–behavior alignment improves.** Regression R² for public-goods contributions nearly doubled under the intervention, suggesting perspective-taking helps the model translate personality dimensions into behaviorally differentiated actions — reducing the say-do gap.

4. **Negotiation responds through demand restraint.** Rather than increasing cooperation rates dramatically, the prompt shifted agents toward demands closer to their private targets, reducing over-demanding and improving fairness scores.

5. **Qualitative reasoning changes.** Transcripts reveal a shift from self-focused optimization ("I prioritize my own research efficiency") to group-aware reasoning ("I want to minimize the disagreement penalty for the lab"), even when the agent retains low-agreeableness framing.

### Limitations

- The baseline and intervention use different random API responses (no seed control over LLM sampling), so some variation is stochastic rather than causal.
- The intervention modifies all agents simultaneously — we cannot distinguish direct effects from indirect effects through changed group dynamics.
- With N=100 personas and 25 groups, effect sizes are meaningful but confidence intervals (visible in the full analysis outputs) overlap for some comparisons.
- The perspective-taking prompt is a demand characteristic: it tells agents what *kind* of reasoning to perform. A more ecologically valid test would use subtler framing.

---

## 5. Artifact Locations

| Artifact | Baseline | Intervention |
|---|---|---|
| Simulation data | `outputs/baseline/simulation/` | `outputs/intervention/simulation/` |
| Analysis tables | `outputs/baseline/tables/` | `outputs/intervention/tables/` |
| Plots | `outputs/baseline/plots/` | `outputs/intervention/plots/` |
| Regression reports | `outputs/baseline/reports/` | `outputs/intervention/reports/` |
| Summary manifest | `outputs/baseline/summary.json` | `outputs/intervention/summary.json` |

---

## 6. Extra Credit 4: Validating the Simulator Against Human Behavior

Extra Credit 4 asks for either (a) a rigorous experimental design to validate the simulator against real human behavior, or (b) the strongest meta-analytic evidence for post-hoc comparison. Below we provide both.

### 6.1 Meta-Analytic Evidence for Post-Hoc Comparison

**Public Goods:**  
Zelmer (2003), “Linear Public Goods Experiments: A Meta-Analysis,” *Experimental Economics* 6(3): 299–310, synthesizes 27 studies with 711 groups in voluntary contribution mechanism games. Key benchmarks: (1) average group efficiency (contributions as a share of endowment) varies with design (marginal per capita return, communication, group stability); (2) first-round contributions typically start around 40–60% of endowment and decline over rounds; (3) communication and stable “partner” matching increase contributions, while heterogeneous endowments and experienced subjects reduce them.

Our simulator’s Public Goods scenario (endowment 10, threshold 24 for 4 agents → fair share 6/10 = 0.6) yields contribution shares in the 0.62–0.70 range depending on context and intervention. These fall within the upper band of Zelmer’s first-round estimates, especially for designs with communication or coordination. A post-hoc comparison would report our mean contribution share with 95% CI and compare it to Zelmer’s reported ranges by design type, explicitly stating our design choices (no verbal communication, fixed groups, linear VCM structure).

**Negotiation / Resource Allocation:**  
Oosterbeek, Sloof, and van de Kuilen (2004), “Cultural Differences in Ultimatum Game Experiments: Evidence from a Meta-Analysis,” *Experimental Economics* 7(2): 171–188, synthesizes 75 ultimatum-game experiments and finds proposers offer ~40% of the pie on average. Our negotiation scenario differs (simultaneous demands, scarcity growth, disagreement penalty) but shares the fairness dimension. We could compare our mean demand share and fairness score distributions to these benchmarks, with clear caveats about task differences.

**Justification:** Zelmer (2003) and Oosterbeek et al. are widely cited, use standardized protocols, and provide both point estimates and design moderators—making them suitable for post-hoc comparison if we document our implementation and design choices precisely.

### 6.2 Proposed Experimental Design for Validation

To validate this simulator against real humans without assuming prior benchmark data, we propose a **parallel human experiment** using the same game structures and interfaces.

**Design.**  
1. **Task:** Replicate the Public Goods and Negotiation scenarios with identical parameters (endowment, threshold, rounds, group size) as in our simulation.  
2. **Participants:** Recruit N human participants (e.g., N ≥ 200 for sufficient power per Zelmer’s meta-analysis and the problem set’s power approximations).  
3. **Procedure:**  
   - Participants are randomly assigned to groups of 4.  
   - They complete the same number of rounds as the simulation for each scenario.  
   - They receive identical written instructions and observe the same information (current round, past contributions/demands, threshold, etc.).  
   - No personality priming or BFI; the human baseline corresponds to our most information-sparse condition.  
4. **Measures:** Same outcome variables—contribution share, cooperation rate, demand share, fairness score, welfare.  
5. **Analysis:**  
   - Compare distributions: Kolmogorov–Smirnov or two-sample tests for action shares, cooperation rates, fairness scores.  
   - Regress outcomes on round, group, and participant fixed effects; compare coefficients and R² to simulation regressions.  
   - If judged metrics are desired, apply the same LLM-as-judge protocol to human transcripts (with calibration on a separate human-labeled sample).

**Rationale.**  
- Identical parameters and interface isolate behavioral differences.  
- Matching the simulation’s information structure (no verbal communication in Public Goods, text-based messages only where applicable) keeps the comparison fair.  
- Random group assignment mimics our shuffled persona groups.  
- Omitting life stories and BFI for the human baseline yields a direct comparison to our BFI-only condition.

**Implementation considerations.**  
- Use an online experimental platform (e.g., oTree, jsPsych) to implement the games.  
- Provide clear consent and debrief.  
- Pre-register hypotheses and analysis plan to avoid p-hacking.  
- Optionally run a Turing-style evaluation: have evaluators view transcripts from both humans and simulated agents (blinded) and assess discriminability.

**Reference.**  
Aher et al. (2023), “Using Large Language Models to Simulate Multiple Humans and Replicate Human Subject Studies,” *ICML 2023*, formalizes “Turing Experiments” for validating LLM-simulated populations against human replications of classic experiments (e.g., Ultimatum Game) and discusses systematic distortions in model behavior. Our proposed design extends this logic to our specific scenarios.

---

## 7. Extra Credits 2 & 3 (Scripts and Artifacts)

**EC2 — Probabilistic reasoning ablation:**  
`run_ablation_ec2.py` runs experiments with two prompt variants (probabilistic on/off) and compares outcome variables. Outputs: `outputs/ec2_ablation/prob_on`, `prob_off`, `ablation_report.txt`.

**EC3 — Transcript diagnostic table:**  
`run_transcript_diagnostic_ec3.py` builds a table showing which dialogue patterns (archetypes) are most associated with each outcome. Uses existing clustering from `run_analysis` and optionally labels patterns via LLM. Outputs: `tables/transcript_diagnostic.csv`, `transcript_diagnostic_report.txt`.
