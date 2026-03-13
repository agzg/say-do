# EC3: Transcript Diagnostic Table

(**Disclosure**: Collaborated with Promita Rahee Sikder for code.)

Analysis outputs and figures available [here](../outputs/ec1/plots).

## Method

We built a lightweight transcript diagnostic that links **dialogue patterns** (archetypes from action rationales) to **outcome variables**. Using the existing clustering in `run_analysis`, we grouped agent rationales into archetypes, then computed per-archetype means for action share, cooperation, fairness, reward, and judged metrics. An LLM labeled each archetype with a short pattern phrase.

## Dialogue Patterns and Outcome Associations

From `../outputs/ec1/tables/transcript_diagnostic.csv`:

| Pattern Label                      | n_actions | action_share | cooperative | fairness_score | reward | judged_fairness | judged_cooperative_intent |
|------------------------------------|-----------|--------------|-------------|----------------|--------|-----------------|---------------------------|
| Prioritizing operational stability | 261       | 0.379        | 0.542       | 0.463          | 1.82   | 0.939           | 0.931                     |
| Goal-oriented performance reporting| 240       | 0.361        | 0.475       | 0.441          | 0.16   | 0.717           | 0.729                     |
| Ensuring system integrity          | 219       | 0.324        | 0.457       | 0.401          | 0.87   | 0.630           | 0.616                     |

### Representative Excerpts

| Pattern                          | Representative Excerpt |
|----------------------------------|------------------------|
| Prioritizing operational stability | "persona's core tenet is optimization and ensuring project viability under constraints. the cluster staying online is paramount..." |
| Goal-oriented performance reporting | "in the previous round, the total was &lt;num&gt; hours, significantly exceeding the &lt;num&gt; -hour threshold, with my contribution at &lt;num&gt; hours..." |
| Ensuring system integrity        | "as persona, my primary goal is to establish a robust and methodologically sound foundation for this high-stakes paper..." |

## Interpretation

- **Operational-stability** rationales are associated with the highest cooperation, fairness, and judged metrics. Agents who frame decisions around system viability tend to contribute more and be judged as fairer.
- **Goal-oriented performance** rationales correlate with the lowest reward. This could be due to more self-focused or exploitative reasoning.
- **System-integrity** rationales sit in the middle on objective outcomes but show the highest judged toxicity (0.5% vs 0%), suggesting slightly more rigid or defensive language.

## Implementation

- **File:** `run_transcript_diagnostic_ec3.py`
- **Diagnostic table:** `../outputs/ec1/tables/transcript_diagnostic.csv`
- **Report:** `../outputs/ec1/transcript_diagnostic_report.txt`
