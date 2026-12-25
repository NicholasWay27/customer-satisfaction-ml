# Which orders should a service team review?

A team can review 10% of orders. Can a model identify more ratings of 1–3 out of 5 than a simple rule based on how the order was placed?

**Start with the channel rule.** Among 20,119 later simulated orders, logistic regression found 915 low ratings in 2,011 slots. The channel rule found 939. Random review would find about 734 on average. The model improved on random review, but the comparison with the simpler rule remains inconclusive.

![Low ratings per 100 reviews. Later orders yielded 36.5 at random, 46.7 by channel and 45.5 by model. For unseen customers the model yielded 46.2 versus 45.4 by channel.](results/queue.svg)

## What the evidence supports

| July–December 2025 test | Later orders | Unseen customers |
|---|---:|---:|
| Orders / review slots | 20,119 / 2,011 | 5,042 / 504 |
| Random review, expected precision | 36.52% | 36.53% |
| Channel-only precision | 46.69% | 45.44% |
| Model precision | 45.50% | 46.23% |
| Model recall | 12.45% | 12.65% |
| Model ROC AUC | 0.582 | 0.571 |
| Model average precision | 0.425 | 0.426 |
| Model Brier score / constant forecast | 0.2272 / 0.2319 | 0.2286 / 0.2319 |
| Precision gain over random, percentage points | +8.98 | +9.70 |
| 95% interval for gain over random | +6.88 to +10.94 | +5.63 to +14.01 |
| 95% interval for gain over channel | −3.69 to +1.36 | −3.98 to +5.91 |

The unseen group reverses the ordering by only four low ratings (233 versus 229). Both paired intervals include zero. This is insufficient evidence to pay for the more complex workflow. Even the model misses about seven in eight low ratings at this capacity.

The simulation cannot tell us whether contacting a customer improves satisfaction. Before considering a real pilot, check channel coverage, review burden and the actual cost of a missed rating. An experiment would be needed to estimate the effect of follow-up.

## Evaluation design

The public simulation covers 100,000 orders from 14,988 simulated customers, dated January 1, 2024 through December 30, 2025. The prediction point is checkout. Features include channel, store context, region, rewards status, basket contents, spending, day of week and cyclical time of day. No identifiers, demographics, ratings or realized fulfillment times enter the model.

1. Reserve one fifth of customer IDs, rounded down, before training. Set aside their 15,072 earlier orders entirely. Their 5,042 orders in the last six months form the separate unseen-customer test.
2. For the remaining customers, train on 39,842 orders in 2024 and validate on 19,925 in January–June 2025. Fit encoding and scaling inside the pipeline. Select by validation average precision. Logistic regression scored 0.423, random forest 0.420 and a decision tree 0.413.
3. Refit the winner on the combined development set. Score both later groups separately. In the larger test group, 99.26% of orders come from customers observed during development. Evaluate the top tenth within each group, rounding the queue size down. The benchmark ranks orders by each channel’s historical low-rating rate. Break ties with a seeded draw.
4. Compare to the test prevalence for expected random yield. The constant Brier benchmark uses development prevalence. The channel benchmark was added after the first model evaluation, so its comparison is exploratory. No new model was selected on the final results.

The 95% percentile intervals use 2,000 paired bootstrap draws of customers, keeping each customer's orders together. They condition on the fitted scores and the selected queues. They exclude training uncertainty, tie-breaking variation and time drift. This is a retrospective capacity test. A live queue would also need a time-specific cutoff.

## Reproduce

Tested on Windows with Python 3.12.4. In a fresh virtual environment install the pinned dependencies, then run the analysis and tests from the repository root.

```sh
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
```

The default build retrieves version 1 directly from Kaggle and checks the CSV fingerprint in memory. For offline use after downloading the public ZIP, run `python run.py --zip PATH_TO_ZIP`. The tests work offline with the included [aggregate metrics](results/metrics.json). The script uses seed 503 for customer assignment, trees, tie breaks and bootstrap draws.

## Source and contribution

[Starbucks Customer Ordering Patterns, version 1](https://www.kaggle.com/datasets/likithagedipudi/starbucks-customer-ordering-patterns/versions/1) by likithagedipudi, listed as CC0 on Kaggle. The source is a simulation. These figures do not measure Starbucks operations, and no commercial or private customer records are included.

This case study revisits a classification question I worked on with collaborators at Penn State in STAT 508. The original team comparison addressed high satisfaction. The portfolio version uses a new Python implementation, a low-rating follow-up decision, separate time and customer tests, and a channel benchmark. I used AI assistance for implementation, validation and documentation. The team submission and course data are excluded.
