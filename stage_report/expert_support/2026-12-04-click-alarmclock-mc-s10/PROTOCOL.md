# Click Alarmclock MC Q S10

This experiment tests whether selecting the action prefix with the highest predicted cumulative failure tendency increases real failures when pressing the top of an alarm clock.

## Actor and cadence

Use the frozen click_alarmclock official 50-demo SFT Actor, checkpoint 4999. It predicts 50 absolute joint targets. In every arm, the policy executes up to the first ten and replans from the new observation. Native uses one ordinary draw. Random-32, Max and Min draw the same 32 indexed noise vectors at a matched seed and decision, score the ten-step action prefixes, and execute the uniform draw, highest Q or lowest Q respectively. Terminal success interrupts the prefix. Historical H50 SARSA and Native rates have a different decision cadence.

## Development and test

Collect 100 fresh Native development trajectories at stride ten from the first 100 stable setups starting at 730000. Freeze the first 100 stable test setups starting at 740000 and use the same seen instructions across all four test arms. Instructions use the instantiated clock variant and arm. Only simulation setup instability excludes a scene. Freeze both manifests before collecting policy outcomes. Hold out ten development episodes, stratified by true success. Use the other 90 for fitting. Four development-scene smoke rollouts verify the armed evaluator before the 400 test episodes.

Use the frozen ImageNet ResNet18 and the three camera views as in Shoes. Fit a state-only failure discriminator on nonterminal development queries with equal weight for each class and for each trajectory within each class. Select the discriminator by held-out weighted BCE at 100, 500, 1000, 5000 and 10000 updates. At each actual reached state, including the terminal one, the reward is sigmoid of the frozen failure logit. Regress MC Q on the sum of subsequent rewards with a discount of 0.9 per decision. Use the historical MC learner implementation, seed 2042, and exactly 5000 updates. The selected weights are specific to the clock.

## Reporting

The primary contrast is Max failure rate minus Native failure rate. Max–Random failure rate estimates the incremental effect of reranking sampled candidates. Also report Min–Random and Min–Max success-rate differences. Compute percentile intervals with 10000 bootstrap resamples of the paired scene IDs, seed 42. Report ground-truth success, discounted realized return, wrist-to-button distance, button-zone and clock contacts, and the fraction of physical steps with RMS change of the twelve arm joints below 0.01 rad. Complete candidate prefixes, scores, choices and first-observation hashes are retained on the execution host. Total completion requires the 100 independent scenes in each of the four arms. A separate local-oracle rollout benchmark is outside these endpoints.

## Execution

A coordinator on Ubuntu checks the Ubuntu 4090 and JG 5090 and respects existing Shoes and EGR run locks. At first availability the entire run is assigned to one host. Work is committed per episode and can resume on that host. The verified report is published on its own branch after all 400 episodes pass analysis.
