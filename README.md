# Which orders deserve a place in a limited review queue?

My Penn State STAT 508 team studied high satisfaction. For this analysis I turned the question around. If staff can review just **10% of orders**, how many low ratings (1–3 out of 5) could they identify using information available at checkout?

**I’d start with the ordering channel.** In 2,011 review slots, a simple channel ranking found 939 low ratings. Logistic regression found 915. Random selection would find about 734 on average. Beating random selection looked promising until I compared the model with a rule a service team could implement directly.

![Low ratings per 100 reviews. Later orders yielded 36.5 at random, 46.7 by channel and 45.5 by model. For unseen customers the model yielded 46.2 versus 45.4 by channel.](results/queue.svg)

## Does the result carry over to new customers?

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

Among customers held out entirely, the model led by four ratings (233 versus 229). Both intervals for the gain over channel include zero. I’d want a fresh comparison before paying for a more complex system. The model also missed about seven in eight low ratings at this capacity.

## How I kept the test realistic

The simulation includes 100,000 orders from 14,988 customers between January 1, 2024 and December 30, 2025. I used order details, channel, store context, region, rewards status and calendar features available at checkout. I excluded identifiers, demographics, ratings and eventual fulfillment times.

1. **Separate customers first.** I reserved a fifth of customer IDs, rounded down. Their 15,072 earlier orders stayed out of development. Their 5,042 later orders formed a separate test.
2. **Select a model in time order.** I trained on 39,842 orders from 2024 and validated on 19,925 from January–June 2025. Encoding and scaling stayed inside the pipeline. Validation average precision was 0.423 for logistic regression, 0.420 for random forest and 0.413 for a decision tree.
3. **Compare queues at the same capacity.** I refit logistic regression on the combined development data. In each test group I took the top tenth, rounding down and breaking ties with a seeded draw. In the larger group, 99.26% of orders came from customers seen during development. The channel rule ranks orders by historical low-rating rate. I added it after the first evaluation, so that comparison is exploratory.
4. **Keep repeat orders together.** The 95% percentile intervals come from 2,000 paired customer bootstrap samples. They hold scores and queues fixed, leaving out refitting, new tie breaks and future drift. Expected random precision uses test prevalence. The constant Brier forecast uses development prevalence.

This retrospective test ranks a complete period. A live system would need a rolling cutoff. To learn whether follow-up actually helps customers, I’d randomize outreach within an eligible group.

## Reproduce

Tested on Windows with Python 3.12.4. In a fresh virtual environment install the pinned dependencies, then run the analysis and tests from the repository root.

```sh
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
```

The default build retrieves version 1 directly from Kaggle and checks the CSV fingerprint in memory. For offline use after downloading the public ZIP, run `python run.py --zip PATH_TO_ZIP`. The tests work offline with the included [aggregate metrics](results/metrics.json). The script uses seed 503 for customer assignment, trees, tie breaks and bootstrap draws.

## Data and contribution

[Starbucks Customer Ordering Patterns, version 1](https://www.kaggle.com/datasets/likithagedipudi/starbucks-customer-ordering-patterns/versions/1) by likithagedipudi, listed as CC0 on Kaggle. The source is a simulation. These figures do not measure Starbucks operations, and no commercial or private customer records are included.

I worked on the original classification question with classmates. The checkout decision, two holdouts and channel comparison are portfolio extensions. AI helped implement, validate and document the Python workflow.
