# Sampling for Pitch Bias Estimation

When we annotate horizon lines on a **subset** of the images, we are using a statistical sample to estimate the “true” pitch bias of the whole population (all eligible frames). This note explains the basic math in plain language.

## Population vs. Sample
- **Population (N):** all the images we care about (e.g., the 5 885 Mavic + Hasselblad train/val frames with altitude and gimbal pitch).
- **Sample (n):** the smaller group we actually annotate, chosen randomly from the population.
- **Statistic:** a number we compute from the sample (like the average pitch correction in degrees).
- **Parameter:** the unknown “true” value for the population (the actual pitch correction we would get if we annotated every frame).

We want to choose `n` big enough that our sample statistic is close to the population parameter with high confidence.

## Normal Distribution Basics
A normal distribution is the classic “bell curve.” Many measurement errors behave like this: most values cluster near the mean, and fewer values appear as we move further away.

Key terms:
- **Mean (µ):** the center of the bell curve (average value).
- **Standard deviation (σ):** how spread out the values are. Larger σ means more spread.
- **Standard error (SE):** how much the sample mean bounces around from sample to sample. For a large population: `SE = σ / sqrt(n)`.

If we repeatedly sample `n` items and compute their averages, those averages themselves follow a normal distribution centered at µ with standard deviation `SE`. This is called the **Central Limit Theorem**.

## Confidence Interval
A confidence interval is a range that likely contains the true population mean. For a normal distribution:

```
Sample mean ± Z * SE
```

- **Sample mean:** our observed average from the sample.
- **Z:** a multiplier that depends on the confidence level. For 95% confidence, Z ≈ 1.96.
- **SE:** standard error.

Example: if the sample mean pitch correction is –1.0° and SE = 0.2°, then the 95% confidence interval is –1.0° ± 1.96×0.2° = –1.0° ± 0.392°, i.e., [–1.392°, –0.608°]. We can say “we’re 95% confident the true bias lies between –1.39° and –0.61°.”

## Choosing the Sample Size
We decide how precise we want the estimate to be. Suppose we want the mean within ±0.2°. Rearranging the confidence interval formula gives an approximate sample size:

```
n ≈ (Z * σ / E)^2
```

- **E:** desired margin of error (tolerance) for the mean.

Plug in Z=1.96 (95% confidence), σ=1.92° (from our pilot study), E=0.2°:

```
(1.96 * 1.92 / 0.2)^2 ≈ 348 samples
```

Because our population isn’t infinite (N=5 885), we apply the **finite population correction** (FPC), which slightly reduces the required n:

```
Adjusted n = n / (1 + (n - 1) / N) ≈ 335 samples
```

This is why the script suggests ≈335 annotated frames.

## Valid Sampling Assumptions
The formulas assume:
- We sample randomly from the population.
- Each sample is independent (one frame won’t change another’s outcome).
- The sample size is large enough for the Central Limit Theorem to hold (n ≥ 30 is a common rule; 335 is plenty).

Even if the raw pitch errors aren’t perfectly normal, the **distribution of sample means** still tends to be normal when n is large. That’s why the approach works.

## Stratified Sampling (Optional Refinement)
If we know certain subgroups behave differently (e.g., low pitch vs. high pitch), we can split the population into strata and sample from each stratum proportionally. This reduces variance and ensures even coverage. The math above applies within each stratum.

- **Population:** 5 885 Mavic + Hasselblad train/val frames with altitude + pitch telemetry
- **Sampled:** 438 annotated frames (after topping-up and re-annotating the previously skipped set)
- **Horizon residual (actual − predicted):** mean −103.9 px, median −98.5 px, σ = 125.5 px, mean |δ| ≈ 113.4 px
- **Pitch correction:** mean −2.17°, median −2.07°
- **Linear fit:** `δ ≈ −14.38 − 7.36 × pitch`, R² ≈ 0.178 (pitch-dependent bias remains)
- **Remaining statuses:** 438 annotated, 4 skipped, 2 unannotated (flagged set cleared)

These figures come from `outputs/gsd_overlays_mavic_sample_run1/analysis_summary.json` (which now includes the merged flagged-review run) and the companion notebook `notebooks/horizon_bias_analysis.ipynb`.

## Summary
1. Decide how precise you need the mean (margin of error).
2. Estimate σ (e.g., from the latest sample results).
3. Use `n ≈ (Z * σ / E)^2`, with finite population correction.
4. Draw that many samples randomly (or supplement a prior sample with the shortfall).
5. Compute the sample mean, confidence interval, and (optionally) fit pitch-dependent corrections.

With σ ≈ 1.92° and N = 5 885, a 95 % interval of ±0.2° required ≈ 335 frames—our campaign now exceeds this with 438 measured frames. The updated statistics above confirm the dataset’s pitch bias and the strength of the pitch-dependent trend.
