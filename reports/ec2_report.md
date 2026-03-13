# EC2: Ablation (Probabilistic Reasoning On/Off)

(**Disclosure**: Collaborated with Promita Rahee Sikder for code.)

Analysis outputs and figures available [here](../outputs/ec2_ablation/prob_on/plots).

## Intervention and Hypothesis
We used the following interventions:

| Variant   | System Prompt Addition |
|-----------|-------------------------|
| **prob_on**  | "Use probabilistic decision-making: consider at least two plausible actions, weigh uncertainty and occasionally vary your action when incentives are close. Avoid deterministic fixed rules." |
| **prob_off** | "For each decision, choose the single best action according to your analysis. Apply consistent rules and do not deliberately vary your action across similar situations." |

### Hypothesis

`prob_off` should reduce variance and strategic exploration, potentially lowering cooperation and fairness as agents become more rigid and less responsive to marginal incentives.

## Results

### Public Goods

| Context Condition   | prob_on (Action) | prob_off (Action) | Δ Action | prob_on (Coop) | prob_off (Coop) | Δ Coop |
|---------------------|------------------|-------------------|----------|----------------|-----------------|--------|
| BFI Only            | 0.863            | 0.782             | −0.081   | 95.8%          | 84.7%           | −11.1pp |
| Life Story Only     | 0.824            | 0.819             | −0.005   | 94.4%          | 95.8%           | +1.4pp  |
| Life Story & BFI    | 0.832            | 0.756             | −0.076   | 100%           | 100%            | 0       |

Probabilistic reasoning increases contributions in bfi-only and life story + bfi. The largest drop is in bfi-only, while life story only is stabile.

### Negotiation

| Context Condition   | prob_on (Action) | prob_off (Action) | Δ Action | prob_on (Fairness) | prob_off (Fairness) | Δ Fairness |
|---------------------|------------------|-------------------|----------|--------------------|---------------------|------------|
| BFI Only            | 0.256            | 0.268             | +0.012   | 0.574              | 0.542               | −0.032     |
| Life Story Only     | 0.238            | 0.248             | +0.010   | 0.495              | 0.530               | +0.035     |
| Life Story & BFI    | 0.239            | 0.240             | +0.001   | 0.662              | 0.688               | +0.026     |

`prob_off` agents demand slightly more (higher action share) in bfi-only and life story only. Changes to fairness: `prob_on` is fairer in bfi-only, but `prob_off` is fairer in life story only.

### Welfare (Public Goods + Negotiation)

| Scenario     | prob_on Welfare | prob_off Welfare |
|--------------|------------------|------------------|
| Public Goods | 22.0–23.8        | 24.0–26.8        |
| Negotiation  | −29.7 to −39.0   | −29.7 to −39.2   |

`prob_off` achieves higher welfare in Public Goods (especially life story + bfi: 26.8 vs 23.4), possibly because more deterministic play reduces failures in coordianting (which is somewhat counterintuitive.)
