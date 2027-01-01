# Keeping the largest weights exact: an experimental study of one mixed-precision quantization recipe on Qwen3-0.6B and Qwen3-32B

*Gowtham Kethineedi · Study carried out with the AI coding agents Claude Code and Codex · Experimental study, technical report · 1 January 2027*

## Abstract

This report tests one weight-quantization recipe, Magnitude + Uniform3 fit10, on Qwen3-0.6B and Qwen3-32B. In each row-local group of 128 weights, the recipe keeps the k weights with the largest absolute values as their exact BF16 words. It quantizes the other weights to seven uniform levels.

Three thresholds were fixed before the results. The WikiText-2 perplexity ratio to Original must be at most 1.05. The change in ARC-Easy accuracy must be at least -2 percentage points. The complete package must be smaller.

The recipe missed the perplexity limit at both sizes. At 0.6B the ratio was 1.058 on the laptop GPU, the package was 28.70% smaller, and ARC-Easy accuracy rose. At 32B the ratio was 1.0736, the package was 47.15% smaller, and the ARC-Easy change was -9 items.

An 8-bit HQQ preset at matched storage met all three limits at both sizes. At 32B it holds 8.2500 bits per target weight and 8.6224 package bits per parameter. The recipe holds 8.0773 and 8.4577. The preset's perplexity ratio at 32B was 1.0010, and its ARC-Easy change was 0 items.

The 4-bit HQQ preset met all three limits at 32B, with a ratio of 1.0435. It holds 4.2500 bits per target weight and 4.8124 package bits per parameter there. At 0.6B it was far outside the limits, with a ratio of 1.3332. The study has two sizes of one family and cannot say why.

The label "3-bit" names only the code of the quantized weights. The complete package holds 14.5379 bits per parameter at 0.6B and 8.4577 at 32B. The report makes no claim about speed, memory or novelty.

## 1. Summary of findings

- **The recipe missed the perplexity limit at 0.6B.** The recipe keeps the weights with the largest absolute values exact and quantizes the others. On the laptop GPU, perplexity rose from 18.1766 to 19.2283, a ratio of 1.058 against a limit of 1.05. The complete package was 28.70% smaller than Original.
- **The two quality metrics disagree at 0.6B.** ARC-Easy normalized accuracy rose by +2.69 percentage points on the laptop GPU and by +1.81 points on the cloud GPU. Perplexity became worse in both runs. The fixed-text interval of the cloud ARC-Easy change includes zero. The report keeps both metrics and does not let one replace the other.
- **The selector matters at a fixed count.** Both selectors use the same k in every group. Against the matched Prime + Uniform3 fit10 version, the magnitude selector gave a perplexity ratio of 0.6337 and +13.76 points of ARC-Easy accuracy. The package grew by 285 bytes. This is one control on one model.
- **A standard preset at matched storage met the limits at both sizes.** HQQ8 stores 8.2500 bits per target weight. The recipe stores 8.0746 at 0.6B and 8.0773 at 32B. On the cloud GPU, HQQ8 had a perplexity ratio of 1.0000 at 0.6B and 1.0010 at 32B, and class WITHIN at both sizes. The recipe had ratios of 1.0577 and 1.0736, and class OUTSIDE at both sizes. At 32B, HQQ8 holds 8.6224 package bits per parameter and the recipe holds 8.4577. HQQ8's ARC-Easy change at 32B was 0 items. HQQ8 was not part of the first twelve versions.
- **HQQ4 and the recipe do not have the same storage.** At 0.6B, HQQ4 stores 4.2500 bits per target weight and reduces the package by 42.53%. The recipe reduces it by 28.70%. Their quality alone does not rank the two methods at 0.6B.
- **None of the tested number-based variants met the quality limits.** Prime was tested with the first fitter and with both fit10 templates. Fibonacci and the union of the two were tested with the first fitter only. Golden-ratio level spacing was tested with and without the Prime selector. All of these gave perplexity ratios of 1.6693 or more. Prime scored better than a random selector with the same count and one seed, with ratios of 1.8119 against 2.1542.
- **No arm changed its result on the two quality limits across GPU models at 0.6B.** With identical decoded weights, 79 to 105 of 2,376 ARC-Easy items changed their raw or normalized prediction between two GPU models. The normalized prediction, which the limit uses, changed on 37 to 61 items. Perplexity moved by at most 0.0278%. No arm changed its pass or fail result on the two quality limits; the comparison leaves out the size limit. The largest move of an arm's difference from Original was 21 items. This report uses 21 items as a reporting convention, not as a detection threshold.
- **The recipe missed the perplexity limit at 32B too, by more than at 0.6B.** The perplexity ratio was 1.0736 at 32B, against 1.0577 at 0.6B on the same cloud GPU. The recipe met the ARC-Easy limit and the size limit, and its class is OUTSIDE. The package was 47.15% smaller than Original, at 8.0773 bits per target weight and 8.4577 package bits per parameter.
- **The ARC-Easy rise of 0.6B did not repeat at 32B.** The change was -9 items (-0.38 points). The absolute change is smaller than the 21-item reporting band, so the report draws no conclusion about the direction of the change. The two metrics no longer point in opposite directions. The study has two sizes and cannot say why.
- **At 32B the HQQ 4-bit preset met all three limits, and the recipe did not.** HQQ4 holds 4.2500 bits per target weight and 4.8124 package bits per parameter at 32B, and its package is 69.93% smaller than Original. Its perplexity ratio was 1.0435, against 1.0736 for the recipe at 8.0773 bits per target weight. HQQ4 has less storage and a lower perplexity ratio, so it is not worse on either of these two measures. On ARC-Easy, HQQ4 had 41 fewer correct answers overall and the recipe had 9 fewer, and both are inside the limit. HQQ4's ARC-Easy margin to the limit is about 6.5 items, so its class carries the mark "not robust to near-tie flips".
- **The two arms moved in opposite directions between the sizes.** HQQ4 was far outside the limits at 0.6B (ratio 1.3332, -208 items) and is WITHIN at 32B. The perplexity ratio of the recipe rose from 1.0577 to 1.0736. These are observations of two sizes of one family, and the study cannot say why. The 32B numbers are in Section 5.

## 2. Background and prior work

Post-training quantization stores model weights with fewer bits. GPTQ (Frantar et al. 2022) quantizes large language models to 3 or 4 bits per weight using one-shot post-training quantization with approximate second-order information. HQQ, Half-Quadratic Quantization, needs no calibration data (Badri and Shaji 2023). It is the standard comparison in this study.

Several methods keep a small set of weights at higher precision. GOBO (Zadeh et al. 2020) quantized most parameters of BERT models to low-bit codes. SpQR (Dettmers et al. 2023) isolates error-sensitive outlier weights at higher precision and quantizes the remainder to 3–4 bits. SqueezeLLM (Kim et al. 2024) uses sensitivity-based nonuniform fitted quantization plus dense/sparse decomposition for outliers and sensitive weights. The bit widths in this paragraph are the labels that those papers use.

The recipe of this report belongs to the same broad idea. Low bit width, fitting and protected exceptions are established by prior work, so this study claims no novelty from them. On the evidence inspected, the recipe differs from SpQR and SqueezeLLM in three ways:

- It selects the protected weights by magnitude within each group of 128.
- It takes the protected count per group from a prime-number rule (Section 3.1).
- It uses a fixed uniform template of seven levels, with exactly ten assignment and scale updates.

A targeted review supplied this comparison. It was not an exhaustive novelty or patent search. Neither SpQR nor SqueezeLLM was benchmarked. The study does not show that the recipe is better than either method.

The models are Qwen3-0.6B and Qwen3-32B (Yang et al. 2025). The tests are the WikiText-2 raw test set (Merity et al. 2016) and the ARC-Easy test set (Clark et al. 2018). The scorer of this project follows reference files of lm-evaluation-harness (Biderman et al. 2024) at one pinned revision.

## 3. Method

### 3.1 The recipe

The recipe changes seven matrix families in each transformer layer. Four are the query, key, value and output projections of attention. Three are the gate, up and down projections of the feed-forward block. These are the target matrices. Embeddings, the output head and normalization weights stay as their Original BF16 words.

For each target matrix, the steps are:

- **Step 1.** Divide each row into groups of 128 consecutive weights.
- **Step 2.** In each group, compute k. Scale each absolute value to a whole-number label from 0 to 127 against the largest absolute value of the group. The count k is the number of weights whose label is a prime number.
- **Step 3.** Keep the k weights with the largest absolute value as their exact BF16 words. On equal magnitudes, the lower index goes first.
- **Step 4.** Quantize the other weights of the group to seven levels: the group scale times -1, -2/3, -1/3, 0, 1/3, 2/3 and 1.
- **Step 5.** Start with the largest absolute value among the other weights as the scale. Do exactly ten rounds of assignment and scale update. Score the start and each round on the BF16 values that the decoder rebuilds. Keep the earliest candidate with the smallest squared error.

Step 2 exists for one reason. An earlier version protected the weights whose label was prime. The magnitude selector reuses that count, so the two versions protect the same number of weights in every group. The study did not test other counts. Appendix A gives each step in detail.

No test score enters the fit. The selector itself was chosen after the first results at 0.6B (Section 7).

### 3.2 Comparison arms

The 0.6B local study has twelve versions (Section 4). Table 1 lists the four arms of the later runs.

Table 1. The four arms of the later runs. Each bit-width label has its computed storage at 0.6B beside it.

| Arm | What it is |
|---|---|
| Original | The published BF16 checkpoint, unchanged |
| Magnitude | Magnitude + Uniform3 fit10, the recipe of Section 3.1 |
| HQQ4 | HQQ 0.2.8.post1, one preset with the label 4-bit. At 0.6B it holds 4.2500 bits per target weight and 11.7189 package bits per parameter |
| HQQ8 | The same preset with the label 8-bit. At 0.6B it holds 8.2500 bits per target weight and 14.6744 package bits per parameter |

The HQQ preset quantizes the same target matrices with groups of 128 along each row, with the HQQ optimizer on. Its precision is mixed. The study's wrapper passes float32 weights on the GPU and asks for a float32 reconstruction. Inside the library, the optimizer on a GPU works in float16, and the stored scale and zero of each group are float16 values. Only the code width differs between HQQ4 and HQQ8. Each arm is one preset. It does not stand for every setting of HQQ.

HQQ8 is in the study as a matched-storage comparison. Two arms count as storage-matched when their bits per target weight differ by at most 0.5. HQQ8 also has a plausibility check that was fixed in advance: perplexity ratio at most 1.02 and ARC-Easy change at least -1 point.

### 3.3 Storage accounting

A bit-width label does not describe the stored size. This report uses three computed figures and names the denominator each time.

- **Bits per target weight** = 8 × target payload bytes / target elements. The payload holds codes, masks, protected values, scales and zeros.
- **Package bits per parameter** = 8 × complete bytes / unique parameters. Tied weights count once among parameters.
- **Bits per stored element** = 8 × complete bytes / physical stored elements. Both copies of a tied tensor count.

Complete bytes hold every file of the package: tensor files, the manifest, decoder source, vendored libraries for HQQ, and the configuration and tokenizer files. Original holds weights and those files only. For the 32B Original, the count leaves out the shard index file of 58,330 bytes, which a loader needs. Reduction is the Original complete bytes minus the arm's complete bytes, as a percentage of Original.

In the recipe, the quantized weights carry a nominal "3-bit" code. At 0.6B, 29.42% of the target weights stay as exact BF16 words. The target payload therefore holds 8.0746 bits per target weight, and the complete package holds 14.5379 bits per parameter. Appendix B gives the detail.

### 3.4 The fixed limits

The three thresholds were fixed before any result and were not changed after results. The class uses the point value of each metric. That procedure was set later than the first study.

Table 2. The three fixed limits.

| Limit | Rule |
|---|---|
| Perplexity | Arm perplexity / Original perplexity ≤ 1.05, compared in float64 |
| ARC-Easy | Change in normalized accuracy ≥ -2 percentage points, compared on whole item counts |
| Size | Reduction of complete bytes > 0 |

All limits are inclusive except the size limit.

With 2,376 items, a change of -47 items is inside the ARC-Easy limit and -48 is outside. An arm is WITHIN only when it meets all three limits. Otherwise it is OUTSIDE. An arm with a missing value is INCOMPLETE. The limits classify results. They never stop a run. Every arm that runs is reported, with one exception, the plausibility check of HQQ8. If HQQ8 fails the check at 32B, the rendered report shows its storage and not its quality values. If HQQ8 fails the check at 0.6B, the report is not rendered at all. In both cases the aggregate keeps the measured values. HQQ8 passed the check at both sizes.

### 3.5 Scoring protocol

Each compressed package is decoded to dense BF16 weights before scoring. The scorer then loads an ordinary BF16 model. No packed inference was run.

- **Perplexity.** The WikiText-2 raw test rows are joined with blank lines and tokenized once, without special tokens. That gives 299,078 tokens and 299,077 scored targets. The scorer moves in steps of 512 targets, and each forward pass sees at most 2,048 tokens. Perplexity is the exponential of the mean negative log-likelihood.
- **ARC-Easy.** Each of the 2,376 test items is scored as `Question: <question>\nAnswer:` followed by each choice. The raw score of a choice is the sum of its token log-probabilities. The normalized score divides by the character length of the choice. The report uses normalized accuracy. The first choice wins a tie.
- **Runtime.** One sequence per forward pass, on one GPU, with eager attention, deterministic algorithms on, TF32 off and seed 2129. The stack is Python 3.11, PyTorch 2.8.0+cu128, CUDA 12.8 and cuDNN 91002.

These are the project's own scores under one pinned protocol. They are not leaderboard results.

Two intervals describe sensitivity to the fixed test text. The perplexity interval is a 95% percentile bootstrap over fixed blocks of 4,096 targets, with 10,000 draws and seed 2129. The ARC-Easy interval comes from two exact binomial intervals, each at level 1 − 0.05/6. The first is on the share of items where the arm and Original differ in normalized correctness. The second is on the share of those items that are gains. The two intervals do not have the same coverage. Neither measures uncertainty over models or over new test data.

### 3.6 Pins

Table 3. Pinned inputs, code and environment.

| Item | Pin |
|---|---|
| Qwen/Qwen3-0.6B | revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Qwen/Qwen3-32B | revision `9216db5781bf21249d130ec9da846c4624c16137` |
| Salesforce/wikitext, wikitext-2-raw-v1 | revision `b08601e04326c79dfdd32d625aee71d232d685c3`; test file SHA-256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` |
| allenai/ai2_arc, ARC-Easy | revision `210d026faf9955653af8916fad021475a3f00453`; test file SHA-256 `4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177` |
| lm-evaluation-harness reference files | revision `d6de81643928d653435c431bae19945d41d32520` |
| HQQ and its two dependencies | hqq 0.2.8.post1, termcolor 3.1.0, einops 0.8.1, vendored |
| Source of the 0.6B local study, by study | Initial: commit `754c015f1dbba33b3a00298ab6e80c0bea23963a`. Standard/random control: commit `50c607000cf942c7f51038c6b060ce82b4510e2e`. Golden spacing: commit `136082fe67c5a87c37ad2ac7371e2d6048492c9a`. Magnitude control: commit `c32a58327e706bc886f63a8e4a5163931c4b1611` |
| Source of the later laptop rerun (Section 6) | commit `43929850b96aebd8c946f16ad41de80ce0f17dbd`; code archive SHA-256 `473e28edff2658666d09f904542d70c02f5d8735a4008fde7f3a9d74ec27ce32` |
| Source of the cloud scores | commit `d1ee2af424ea6362bb9b7c8997bc27a1a64fdad1`; code archive SHA-256 `ee1082ce102bb45e170f0a60208719d2341eca1131807e69f24c624341f06b0f` |
| Cloud container image | `sha256:58683a39536f1f4ed2e1dd79cf155edccfb47731aba8964bd0312aac942126cf` |
| Cloud dependency lock | SHA-256 `d242c8518dd91166e5e4dcc493971be4fefaa833dba61859607e73159a3396d1` |

## 4. The 0.6B study

### 4.1 Twelve versions on one laptop GPU

The first study ran on Qwen3-0.6B on one laptop GPU (NVIDIA RTX A4500 Laptop GPU, 16 GB). It has 196 target matrices with 440,401,920 target elements in 3,440,640 groups. Another 311,230,464 stored elements are untouched. The total is 751,632,384 physical stored elements, with both copies of the tied embedding counted.

Table 4 lists all twelve versions that reached a complete score. The values are rounded for display. The file `results/local-study-0.6b.csv` holds the exact values. Some numbers of Sections 4 and 6 are in no published file: the paired intervals of the local study, its gain and loss counts, the weight-error measures and the exact-test results. They come from the study's private run records. The perplexity ratio, the ARC-Easy change, the reduction and the bits per stored element are computed here from the recorded perplexity, accuracy and bytes.

Table 4. Qwen3-0.6B, laptop GPU: all twelve versions. PPL is WikiText-2 perplexity (lower is better). ARC is ARC-Easy normalized accuracy. The class column was computed afterwards with the three limits of Section 3.4. It uses the point values, a procedure set later than this first study.

| Study | Version | PPL | PPL ratio | ARC (%) | ARC change (pp) | Complete bytes | Reduction (%) | Bits per stored element | Class |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Initial | Original BF16 | 18.1766 | 1.0000 | 55.68 | +0.00 | 1,519,182,365 | 0.00 | 16.17 | OUTSIDE (reference) |
| Initial | Prime | 32.9333 | 1.8119 | 44.07 | -11.62 | 1,083,050,140 | 28.71 | 11.53 | OUTSIDE |
| Initial | Fibonacci | 84.6036 | 4.6545 | 33.96 | -21.72 | 982,496,824 | 35.33 | 10.46 | OUTSIDE |
| Initial | Prime OR Fibonacci | 31.0083 | 1.7060 | 44.23 | -11.45 | 1,136,961,078 | 25.16 | 12.10 | OUTSIDE |
| Standard/random control | HQQ3 preset | 248.3874 | 13.6653 | 30.81 | -24.87 | 829,052,696 | 45.43 | 8.82 | OUTSIDE |
| Standard/random control | HQQ4 preset | 24.2271 | 1.3329 | 47.35 | -8.33 | 873,034,928 | 42.53 | 9.29 | OUTSIDE |
| Standard/random control | Random3, seed 2129 | 39.1555 | 2.1542 | 41.08 | -14.60 | 1,083,080,439 | 28.71 | 11.53 | OUTSIDE |
| Golden spacing | Uniform3 fit10 | 165.1617 | 9.0865 | 32.95 | -22.73 | 817,491,573 | 46.19 | 8.70 | OUTSIDE |
| Golden spacing | Golden3 fit10 | 175.6439 | 9.6632 | 30.93 | -24.75 | 817,491,570 | 46.19 | 8.70 | OUTSIDE |
| Golden spacing | Prime + Uniform3 fit10 | 30.3428 | 1.6693 | 44.61 | -11.07 | 1,083,119,942 | 28.70 | 11.53 | OUTSIDE |
| Golden spacing | Prime + Golden3 fit10 | 33.4961 | 1.8428 | 41.67 | -14.02 | 1,083,119,942 | 28.70 | 11.53 | OUTSIDE |
| Magnitude control | Magnitude + Uniform3 fit10 | 19.2283 | 1.0579 | 58.38 | +2.69 | 1,083,120,227 | 28.70 | 11.53 | OUTSIDE |

![Two scatter plots of twelve versions of Qwen3-0.6B against package size. The recipe has a perplexity ratio of 1.058, just above the limit line at 1.05, and an ARC-Easy change of +2.69 points. Every other compressed version has a ratio of 1.33 or more.](figures/figure1.png)

Figure 1. Qwen3-0.6B on the laptop GPU, all twelve versions of Table 4. Left: WikiText-2 perplexity ratio to Original on a log scale. Right: change in ARC-Easy normalized accuracy. Both are drawn against the complete package size. The dashed lines are the fixed limits. The square is Original and the blue point is the recipe.

The first study used the same thresholds with a different decision procedure. Its initial pilot also tested the interval endpoints, named Original the baseline, and could return an inconclusive outcome. Table 4 applies the later procedure to every row.

Original is the reference. Its zero reduction does not meet the size limit, so its class is OUTSIDE by that procedure. Every compressed version is OUTSIDE. Magnitude + Uniform3 fit10 is the only one that meets the ARC-Easy limit, and no compressed version meets the perplexity limit.

The four studies ran in sequence, and each one reused the Original row and some earlier rows. Reused rows are not new measurements.

### 4.2 What each control shows

- **Prime, Fibonacci, and their union.** These selectors protect the weights whose magnitude label is a prime number, a positive Fibonacci number, or either. All three are far outside both quality limits. Fibonacci has the smallest package of the three and the worst quality.
- **Random3, seed 2129.** This control protects the same count as Prime in each group, at random positions. Its perplexity ratio is 2.1542 against 1.8119 for Prime. It uses one seed, so it cannot show how much a random selector varies.
- **Uniform3 fit10 and Golden3 fit10.** These versions protect nothing. Uniform spacing puts the inner levels at 1/3 and 2/3 of the scale. Golden spacing puts them at about 0.382 and 0.618. Uniform spacing gave the lower perplexity with and without protection. This tests one fixed template with ten updates, not every golden-ratio method.
- **Prime + Uniform3 fit10.** This is the matched control for the recipe. The first Prime version and this one differ in more than the level spacing, so their contrast does not isolate spacing.
- **HQQ3 and HQQ4 presets.** HQQ4 has the smallest package of the four primary rows of the last study, and its quality is between Prime + Uniform3 fit10 and Magnitude. HQQ3 was poor in this one setup. Each is one preset on one small model.
- **Magnitude + Uniform3 fit10.** Both matched selectors protect exactly 129,565,858 target elements and quantize 310,836,062. Magnitude against the matched Prime version gave a perplexity ratio of 0.6337, with a fixed-text interval of 0.6265 to 0.6412. The ARC-Easy change was +13.76 points, with 474 gains and 147 losses. The package is 285 bytes larger: 277 bytes of decoder and 8 bytes of manifest.

The mean squared error on the quantized weights is 6.16e-6 for Magnitude and 3.36e-5 for the matched Prime version. A lower weight error is a diagnostic. It does not prove a better score.

### 4.3 The recipe against Original

Magnitude against Original gave a perplexity ratio of 1.057862, with a fixed-text interval of 1.0545 to 1.0613. The whole interval is above 1.05. The recipe missed the perplexity limit.

ARC-Easy normalized accuracy rose by +2.69 percentage points, with 175 gains and 111 losses. The Magnitude follow-up set no significance test for ARC-Easy, so this is a description. Section 5.2 gives an interval for the same contrast on the cloud GPU, and that interval includes zero.

The two metrics disagree. The ARC-Easy result does not offset the perplexity result, and the class is OUTSIDE.

### 4.4 Runs that did not complete

Three early pilot attempts did not complete: one failed configuration validation, one stopped with partial packages, and one reached a resource cap. One comparison attempt exhausted host memory and gave no full result. The next attempt of each study completed and is the source of Table 4. Scores from smoke and development runs use smaller counts and are not in Table 4.

## 5. The 32B study

### 5.1 Design

The 32B study asks one question: does the 0.6B result transfer to a larger model of the same family? It keeps the recipe, the scorer and the limits unchanged. It has four arms: Original, Magnitude, HQQ4 and HQQ8.

Qwen3-32B has 64 layers and 65,524,246,528 bytes of BF16 weights in 17 files. By the layer shapes it has 448 target matrices with 31,205,621,760 target elements. Qwen3-0.6B has 28 layers.

All arms of one model size are scored on one GPU model, in one software environment. Each size is compared only with its own Original. The 0.6B arms were therefore scored again on the cloud GPU (NVIDIA RTX PRO 6000 Blackwell Server Edition), and HQQ8 was added at both sizes. Section 6 compares the laptop and cloud scores of the same weights.

The recipe encodes on CPU in float64. At 0.6B its decoded weights were the same in the cloud and in a later rerun on the laptop. That rerun is not the first study of Section 4. HQQ encodes on the GPU in the mixed precision of Section 3.2. At 0.6B the decoded HQQ weights of the rerun and of the cloud were also equal, and that equality was observed, not required. The equality is of the hash of the decoded weights. The published files do not hold the package hashes of the laptop rerun, so this report makes no claim about equal package bytes.

Before the 32B encode, two probes ran on 32B tensors. One encoded 64 tensors with 32 worker processes, and the other encoded 32 tensors with 16. The 32 tensors common to both had equal outputs. Each probe job ended with a failure status, because one job holds one configuration and cannot show agreement alone. The comparison came afterwards from the two records. Thread-based execution was not tested at 32B.

### 5.2 The four arms at 0.6B on the cloud GPU

Table 5. Qwen3-0.6B, cloud GPU: four arms. Each quality cell has its storage beside it. Values are rounded for display.

| Arm | PPL | PPL ratio | ARC correct / 2,376 | ARC change (items; pp) | Complete bytes | Reduction (%) | Bits per target weight | Package bits per parameter | Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Original | 18.1736 | 1.0000 | 1,335 | 0; +0.00 | 1,519,182,365 | 0.00 | 16.0000 | 20.3900 | OUTSIDE (reference; zero reduction) |
| Magnitude | 19.2229 | 1.0577 | 1,378 | +43; +1.81 | 1,083,167,713 | 28.70 | 8.0746 | 14.5379 | OUTSIDE |
| HQQ4 | 24.2295 | 1.3332 | 1,127 | -208; -8.75 | 873,131,481 | 42.53 | 4.2500 | 11.7189 | OUTSIDE |
| HQQ8 | 18.1730 | 1.0000 | 1,331 | -4; -0.17 | 1,093,332,553 | 28.03 | 8.2500 | 14.6744 | WITHIN |

Table 6. Qwen3-0.6B, cloud GPU: fixed-text sensitivity and margins. A positive margin is inside the limit.

| Arm | PPL ratio interval | PPL margin | ARC change interval (pp) | Gains | Losses | ARC margin (pp) | Bits per target weight | Complete bytes |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Magnitude | 1.0544 to 1.0612 | -0.0077 | -0.01 to +4.14 | 150 | 107 | +3.81 | 8.0746 | 1,083,167,713 |
| HQQ4 | 1.3213 to 1.3448 | -0.2832 | -12.03 to -5.82 | 120 | 328 | -6.75 | 4.2500 | 873,131,481 |
| HQQ8 | 0.9995 to 1.0005 | +0.0500 | -1.40 to +0.98 | 27 | 31 | +1.83 | 8.2500 | 1,093,332,553 |

![Two plots against bits per target weight on the cloud GPU. The recipe sits at 8.07 bits with a perplexity ratio of 1.0577, above the limit of 1.05. HQQ8 sits at 8.25 bits with a ratio of 1.0000. HQQ4 sits at 4.25 bits with a ratio of 1.3332.](figures/figure2.png)

Figure 2. Qwen3-0.6B on the cloud GPU, the four arms of Table 5 against bits per target weight. The vertical bars are the fixed-text intervals of Table 6. They show sensitivity to the fixed test text, not population uncertainty. The dashed lines are the fixed limits.

On the cloud GPU the recipe has a perplexity ratio of 1.057739 and stays OUTSIDE. Its ARC-Easy change is +43 items (+1.81 points), and the interval runs from -0.01 to +4.14 points, which includes zero.

HQQ8 and the recipe are storage-matched: their bits per target weight differ by 0.1754. HQQ8 is WITHIN, with a perplexity ratio of 1.0000. Its ARC-Easy change of -4 items is smaller in absolute value than the 21-item reporting band of Section 6, so the report draws no conclusion about the direction of the change. HQQ8 passed its plausibility check.

HQQ4 is OUTSIDE on perplexity and on ARC-Easy at 4.2500 bits per target weight. HQQ4 and the recipe have different storage.

The complete bytes in Table 5 differ a little from Table 4 for the same arms. Magnitude is 1,083,167,713 here and 1,083,120,227 there. HQQ4 is 873,131,481 here and 873,034,928 there. The weight streams are equal in size. The differences are file headers and non-weight files. For Magnitude, a level template is also stored with each target tensor: 10,976 bytes in total, against 56 bytes stored once before.

### 5.3 Results at 32B

Table 7. Qwen3-32B, cloud GPU: four arms. The last column says, in the order perplexity, ARC-Easy and size, whether the arm met each limit.

| Arm | PPL | PPL ratio | ARC normalized accuracy | ARC change (items; pp) | Package bytes | Reduction (%) | Class per limit (PPL / ARC / size) |
|---|---:|---:|---:|---:|---:|---:|---|
| Original | 6.7149 | 1.0000 | 83.25% (1,978 of 2,376) | 0; +0.00 | 65,540,210,599 | 0.00 | reference |
| Magnitude + Uniform3 fit10 | 7.2090 | 1.0736 | 82.87% (1,969 of 2,376) | -9; -0.38 | 34,636,678,646 | 47.15 | missed / met / met |
| HQQ4 | 7.0070 | 1.0435 | 81.52% (1,937 of 2,376) | -41; -1.73 | 19,708,077,370 | 69.93 | met / met / met |
| HQQ8 | 6.7216 | 1.0010 | 83.25% (1,978 of 2,376) | 0; +0.00 | 35,310,890,170 | 46.12 | met / met / met |

![Two plots against bits per target weight for Qwen3-32B on the cloud GPU. The recipe sits at 8.08 bits with a perplexity ratio of 1.0736, above the limit of 1.05. HQQ8 sits at 8.25 bits with a ratio of 1.0010. HQQ4 sits at 4.25 bits with a ratio of 1.0435.](figures/figure4.png)

Figure 4. Qwen3-32B on the cloud GPU, the four arms of Table 7 against bits per target weight. The vertical bars are the fixed-text intervals given in the text below. They show sensitivity to the fixed test text, not population uncertainty. The dashed lines are the fixed limits.

Storage at 32B, as bits per target weight and package bits per parameter: Original 16.0000 and 16.0039, Magnitude 8.0773 and 8.4577, HQQ4 4.2500 and 4.8124, HQQ8 8.2500 and 8.6224.

The recipe is OUTSIDE at 32B. Its perplexity ratio is 1.073582, with a fixed-text interval of 1.0702 to 1.0771. The whole interval is above the limit of 1.05. The recipe met the ARC-Easy limit and the size limit. Its ARC-Easy change is -9 items (-0.38 points), with 69 gains and 78 losses. The fixed-text interval of that change runs from -2.13 to +1.23 points. It includes zero, and its lower end is below -2 points. The class uses the point value. The package holds 34,636,678,646 bytes against 65,540,210,599 for Original.

HQQ4 is WITHIN at 32B. Its perplexity ratio is 1.043499, with a fixed-text interval of 1.0408 to 1.0464, and its margin to the limit is 0.0065. Its ARC-Easy change is -41 items (-1.73 points), with 60 gains and 101 losses. The fixed-text interval of that change runs from -3.72 to -0.23 points. The whole interval is below zero, and its lower end is below -2 points. The class uses the point value. The ARC-Easy margin to the limit is 0.27 points, about 6.5 items. The package holds 19,708,077,370 bytes.

HQQ8 is WITHIN at 32B. Its perplexity ratio is 1.000985, with a fixed-text interval of 1.0007 to 1.0012, and its margin to the limit is 0.0490. The whole interval is above 1. At 0.6B the interval of HQQ8 was 0.9995 to 1.0005. Its ARC-Easy change is 0 items (0.00 points), with 10 gains and 10 losses. The fixed-text interval of that change runs from -0.85 to +0.85 points. The ARC-Easy margin to the limit is 2.00 points. The package holds 35,310,890,170 bytes.

HQQ8 and the recipe differ by 0.1727 bits per target weight at 32B, so they are storage-matched. HQQ8 passed its plausibility check at 32B. At matched storage, HQQ8 met all three limits and the recipe missed the perplexity limit. HQQ8 had the lower perplexity ratio at both sizes: 1.0000 against 1.0577 at 0.6B, and 1.0010 against 1.0736 at 32B.

**The Original score and the GPU driver.** Original was first scored at 32B on 2026-11-02, on GPU driver 580.178.04. On 2026-12-31 the provider's driver was 620.73.04. Original was scored again on 2027-01-01, on driver 620.73.04. Magnitude, HQQ4 and HQQ8 were scored on that driver too.

The aggregate code refuses scores of one size whose drivers differ. It has one exception. Two 32B Original scores with different drivers are accepted when their other environment fields, their loaded-weights hash, their hash of per-token values and their hash of per-item values are all equal.

The published aggregate did not use that exception. It took only the second Original score, the run whose identifier ends in `e18d2159`, on driver 620.73.04. All four 32B scores in it have one driver. Its field `driver_drift` is therefore false, and its driver list is empty. This is a departure from the first-score rule of Section 6.

The two Original scores were compared outside the aggregate, and they were bit-identical. Both have perplexity 6.714937745131427 and 1,978 correct items. Both have the same SHA-256 of the per-token values and the same SHA-256 of the per-item values. No number changes with the choice of score. The two score records are not published. Their hashes are below.

```text
per-token values, first score:  29663fbf0f094aab5bac9b5d5eeb65afefb53aebced02937a49b37b0457f0b71
per-token values, second score: 29663fbf0f094aab5bac9b5d5eeb65afefb53aebced02937a49b37b0457f0b71
per-item values, first score:   60a9dfff07e009f842d1b46be8c485d170920789189d7775a88cb04343f73c91
per-item values, second score:  60a9dfff07e009f842d1b46be8c485d170920789189d7775a88cb04343f73c91
```

### 5.4 Reading the 32B result

These sentences describe the results at 32B.

- The result is one model of one family at one larger size. It shows whether the 0.6B pattern repeats there. It does not rank quantizers.
- Read each quality value with its storage. At 32B, HQQ4 stores fewer bits than the recipe and also has the lower perplexity ratio, 1.0435 against 1.0736. On these two measures HQQ4 is not worse on either. On ARC-Easy, HQQ4 had 41 fewer correct answers overall and the recipe had 9 fewer, and both are inside the limit. These numbers compare two presets on one model. They do not rank the methods in general.
- The cross-device bands of Section 6 were measured at 0.6B and are unmeasured at 32B. The marks of Section 6.3 apply at 32B by the same rules. An ARC-Easy change whose absolute value is smaller than 21 items gets a note that its sign is inside the band. The 21 items are a reporting convention, not a detection threshold. The class does not change in any of these cases.
- Neither mark applies to Magnitude at 32B. Its ARC-Easy margin to the limit is 1.62 points, which is more than 21 items (0.88 points). Its perplexity ratio is 0.0236 above the limit, which is far more than 0.000349. The note applies: the absolute change was 9 items, which is less than 21, so its sign is inside the band.
- One mark applies to HQQ4 at 32B. Its class is WITHIN, and its ARC-Easy margin to the limit is about 6.5 items, which is smaller than 21 items. It carries the mark "not robust to near-tie flips". The band behind that mark was measured at 0.6B and is unmeasured at 32B. Its perplexity margin of 0.0065 is larger than 0.000349, so the perplexity warning does not apply. The absolute change was 41 items, which is more than 21, so the sign note does not apply.
- Neither mark applies to HQQ8 at 32B. Its ARC-Easy margin to the limit is 2.00 points (47.52 items), which is more than 21 items. Its perplexity margin of 0.0490 is larger than 0.000349. The note applies: the change of 0 items is smaller than 21 items, so its sign is inside the band.
- HQQ8 is the matched comparison for the recipe at 32B, as at 0.6B. At 8.2500 bits per target weight against 8.0773, HQQ8 met all three limits and the recipe missed the perplexity limit. This compares one preset with one recipe on two sizes of one family.
- HQQ4 was far outside the limits at 0.6B (ratio 1.3332, -208 items) and is WITHIN at 32B. The recipe went the other way on perplexity, from 1.0577 to 1.0736. Both are observations of two sizes of one family. The study cannot say why.
- The recipe missed the perplexity limit at both sizes. The ratio was 1.0736 at 32B and 1.0577 at 0.6B on the same cloud GPU. The study has two sizes, so it cannot say why the ratio is larger at 32B.
- The two metrics no longer point in opposite directions at 32B. Perplexity became worse. ARC-Easy did not rise: the change was -9 items, and the report draws no conclusion about the direction of the change. The ARC-Easy rise of 0.6B did not repeat.

## 6. Cross-device reproducibility

The 0.6B arms were scored on two GPU models with identical weights. The local reference is a later rerun on the laptop GPU (NVIDIA RTX A4500 Laptop GPU), not the first study of Section 4. The cloud run is on the cloud GPU (NVIDIA RTX PRO 6000 Blackwell Server Edition). The two runs used different code archives (Table 3). Their recorded environment fields were equal except for the device, the driver and the machine type. Each column of results in this report comes from one GPU model.

**The claim is agreement of aggregate metrics across GPU models. It is not agreement item by item.**

On one GPU model, repeat scores were byte-identical. This was measured for Original and HQQ4 at 0.6B on the cloud GPU. The per-token and per-item files of the repeat were equal to those of the first score. For the 0.6B arms, the first completed score enters the results, and a repeat is evidence only. The 32B Original is an exception, which Section 5.3 describes.

Table 8. Cloud minus laptop, same weights, Qwen3-0.6B. An item counts as changed when its raw or normalized prediction differs.

| Arm | Items changed of 2,376 | Raw correct, difference | Normalized correct, difference | PPL relative difference, absolute (%) | Bits per target weight | Complete bytes |
|---|---:|---:|---:|---:|---:|---:|
| Original | 102 | +2 | +12 | 0.0161 | 16.0000 | 1,519,182,365 |
| Magnitude | 103 | +4 | -9 | 0.0278 | 8.0746 | 1,083,167,713 |
| HQQ4 | 105 | -4 | +2 | 0.0101 | 4.2500 | 873,131,481 |
| HQQ8 | 79 | -6 | -3 | 0.0034 | 8.2500 | 1,093,332,553 |

Table 9. Movement of each arm's difference from Original. Delta is the arm's normalized correct count minus Original's. The class here covers perplexity and ARC-Easy only.

| Arm | Delta, laptop | Delta, cloud | Delta move | Raw delta move | PPL ratio, laptop | PPL ratio, cloud | Ratio change | Class, laptop | Class, cloud | Bits per target weight | Complete bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| Magnitude | +64 | +43 | -21 | +2 | 1.05786 | 1.05774 | -0.000123 | OUTSIDE | OUTSIDE | 8.0746 | 1,083,167,713 |
| HQQ4 | -198 | -208 | -10 | -6 | 1.33287 | 1.33322 | +0.000349 | OUTSIDE | OUTSIDE | 4.2500 | 873,131,481 |
| HQQ8 | +11 | -4 | -15 | -8 | 0.99977 | 0.99997 | +0.000196 | WITHIN | WITHIN | 8.2500 | 1,093,332,553 |

![Two bar charts. Between 79 and 105 of 2,376 items changed their raw or normalized prediction across GPU models, below the limit of 237. The differences from Original moved by -21, -10 and -15 items, inside the limit of 24.](figures/figure3.png)

Figure 3. Qwen3-0.6B, identical weights on two GPU models. Left: ARC-Easy items whose raw or normalized prediction changed, per arm (Table 8). Counting normalized predictions only, 37 to 61 items changed per arm (Table 11). Right: the move of each arm's difference from Original (Table 9), with the 21-item band in grey and the limit of 24 items of the final rule. The band comes from one Original score and three arm scores. It is not an upper bound.

No arm changed its pass or fail result on the two quality limits. HQQ8's delta changed sign, from +11 to -4 items, so its sign is not a finding.

### 6.1 The tolerance and its history

The cross-device tolerance changed during the study. The full sequence is:

- **2026-10-22, study design.** The design text was: "PPL is within 0.1% relative and ARC within 4 items (0.17 pp)". The design let a later review confirm or tighten these values, not loosen them.
- **2026-10-23, registered check.** At most 4 ARC-Easy items may change. This check failed on HQQ4 on 2026-11-01: 105 items changed, while the correct counts moved by only -4 raw and +2 normalized.
- **2026-11-01 17:36 UTC.** The study's owner approved 12 correct items per arm. This was an engineering allowance, a quarter of the study's 2-point limit. It was not a measured noise bound. A later check showed that a per-arm allowance does not bound the movement of an arm's difference from Original.
- **2026-11-01 23:18 UTC.** The study's owner approved the final rule.

The final rule has five tolerances:

- Perplexity is within 0.1% relative.
- Raw and normalized correct counts are within 24 items per arm.
- Each arm's normalized difference from Original moves by at most 24 items.
- At most 237 items change per arm.
- The recorded environment fields are equal except device, driver and machine type.

The acceptance check has four more conditions outside these tolerances. The scoring inputs are equal. The decoded weights of Original and Magnitude are equal on both machines. Repeat encodes of each HQQ arm are equal. HQQ8 passes its plausibility check. All four were met.

The final rule loosens the approved design. It is a decision by the study's owner, not a result.

HQQ4's cloud score (2026-11-01T17:03:37Z) was known when the rule was set, so its row is not a test of the rule. No cloud score of Original existed then, so no across-device delta had been seen when the delta check was set. The rule was fixed at commit `fd3f3a184130a2a9246e57f1ae3965c8e89e18cc` and dated by a server-side record at 2026-11-01T23:48:46Z. The other three first scores were submitted after that: Original at 2026-11-01T23:48:59Z, Magnitude at 2026-11-01T23:58:30Z and HQQ8 at 2026-11-02T00:09:03Z.

Table 10. Result of each arm at each cross-device limit.

| Arm | Design text: counts within 4 | Registered: at most 4 items changed | 12 per arm | Final rule | Bits per target weight | Complete bytes |
|---|---|---|---|---|---:|---:|
| Original | stop | stop | pass | pass | 16.0000 | 1,519,182,365 |
| Magnitude | stop | stop | pass | pass | 8.0746 | 1,083,167,713 |
| HQQ4 | pass | stop | pass | pass | 4.2500 | 873,131,481 |
| HQQ8 | stop | stop | pass | pass | 8.2500 | 1,093,332,553 |

The registered comparison still reports a stop, because every arm changed more than 4 items. The final rule reports no stop. Both records are kept. Original met the limit of 12 at its boundary. Magnitude's delta move of -21 items passed the limit of 24 by 3 items.

### 6.2 Noise estimates

Two estimates motivated the wider allowance. Neither is a measured risk, and neither is a bound.

- A centered normal approximation used HQQ4's correctness changes and assumed independence. It estimated a stop in at least one of the three remaining arms at about 22% with a limit of 12 and 0.05% with 24.
- A resampling model on each arm's laptop item scores gave about 82% and 6%. It assumes that the other arms have HQQ4-sized noise, which was unmeasured, and that the arms are independent. This model failed its own check. It predicted about 159 changed items for HQQ4 against the measured 105, and every arm's real count fell below its first percentile.

### 6.3 What the measured band means

The largest measured delta move is 21 items (0.88 points). As a reporting convention, this report draws no conclusion about the direction of an ARC-Easy delta whose absolute value is smaller than that. The 21 items are the largest move seen, not a detection threshold. A smaller effect can be real.

- The band comes from one Original score plus three arm scores on one pair of GPU models. The moves of -21, -10 and -15 all include Original's +12. They are not three independent observations.
- The band is not an upper bound on noise.
- The band comes from 0.6B. It is unmeasured at 32B.
- The largest measured change of a perplexity ratio is 0.000349.

Two marks can stand beside a WITHIN or OUTSIDE label. The mark "not robust to near-tie flips" applies when the absolute ARC-Easy margin to the limit is smaller than 21 items. The warning "PPL margin inside the 0.6B device change" applies when the absolute perplexity margin is smaller than 0.0003492116823782254, the unrounded value of 0.000349. An arm gets a mark only when such a movement could change its overall class. An OUTSIDE arm that misses the size limit, or misses another limit by more than the band, gets no mark. Both are defined labels of this report. They do not change the class.

### 6.4 The cause

The cause was tested in part. The two runs differed in GPU model, driver, machine type and code archive, and the study did not separate these. The items whose normalized prediction changed had smaller median margins than all items: 0.0053 to 0.0064 against 0.1386 to 0.1472. The margin of an item is the difference between its two highest normalized scores on the laptop.

Table 11. Normalized margins of the items whose prediction changed across GPU models.

| Arm | Items with changed normalized prediction | Median normalized margin, changed items | Median normalized margin, all items |
|---|---:|---:|---:|
| Original | 61 | 0.0058 | 0.1403 |
| Magnitude | 61 | 0.0053 | 0.1472 |
| HQQ4 | 48 | 0.0064 | 0.1386 |
| HQQ8 | 37 | 0.0060 | 0.1415 |

A smaller median margin fits a difference in numerics. It does not prove the cause. The largest margin of a changed item was 0.0990, for Magnitude. The study set no cutoff that makes an item a near-tie. BF16 spacing is a possible reason and was not tested. Across arms, the normalized correctness changes show no detected direction. In total 76 arm-item changes went up and 74 went down. One item can count in more than one arm. The smallest of eight paired exact p-values is 0.12.

HQQ8 changed its normalized prediction across GPU models on 37 items, and Original on 61. They changed on 13 of the same items. This count does not test what the weight differences between the two models do.

### 6.5 What a reproducer on another GPU should expect

These points come from one pair of GPU models at 0.6B. They are measurements, not bounds, and they are unmeasured at 32B.

- **Weights.** The decoded weights of all four arms were equal on the laptop and in the cloud. For Original and Magnitude the study treats a difference as an error. For the HQQ arms it reports the comparison.
- **Repeats.** On the cloud GPU, a repeat score was byte-identical to the first score for Original and for HQQ4. Repeats of the other arms were not measured.
- **Across GPU models.** Between 79 and 105 of 2,376 ARC-Easy items changed their raw or normalized prediction per arm. The normalized prediction changed on 37 to 61 items. Correct counts moved by up to 12 items per arm. Perplexity moved by up to 0.0278% relative. A different pair of GPU models can give other values.
- **The stop.** The registered comparison reports a stop on its own, because of its limit of 4 changed items. Run `scripts/check_cross_device.py` after it to apply the final rule. That script needs the two receipts named in Section 8, Step 7.
- **Later device moves.** The final rule gives planning tolerances. They are perplexity 0.0556% relative, 24 items per arm and a delta move of 42 items. The same ceiling and environment check apply. The 42-item allowance is about 88% of the study's ARC-Easy limit. It checks little and never validates a class.

## 7. Limitations

- **One model family.** Both models are Qwen3. The result shows same-family scale transfer only. There is no general ranking of quantizers.
- **The selector was chosen after results.** Magnitude was selected after the first local outcomes at 0.6B. The count k comes from the prime rule and was not compared with any other count.
- **Exposed tasks, no holdout.** The model and both test sets were used through the whole sequence of studies, and the same test sets are used at 32B. There is no independent-holdout claim.
- **Reused rows.** The Original row and several reference rows of Table 4 were reused across the follow-up studies. They are not independent measurements.
- **One seed.** The random selector ran with one seed. Its variability is unknown.
- **One preset per HQQ arm.** HQQ3, HQQ4 and HQQ8 are each one preset of one library version. They do not stand for every commercial or open quantizer.
- **Storage of HQQ4 and the recipe is not matched.** HQQ4 stores 4.2500 bits per target weight at both sizes. The recipe stores 8.0746 at 0.6B and 8.0773 at 32B. Only HQQ8 is a matched comparison, at 8.2500 at both sizes.
- **No runtime claim.** Quality was scored after dense BF16 reconstruction. The study did not benchmark packed inference, speed or memory savings.
- **No benchmark of the closest methods.** SpQR and SqueezeLLM were not run.
- **Intervals are fixed-text.** The intervals describe sensitivity to the fixed test text. They do not measure population uncertainty, and the study has no repeated runs with different seeds or models.
- **Two metrics, two answers at 0.6B.** Perplexity became worse while ARC-Easy accuracy rose. The study does not explain the disagreement.
- **The small model is unusual.** At 0.6B, 311,230,464 of 751,632,384 stored elements are untouched. This large share limits how far the storage figures transfer.
- **Device effects.** The band of Section 6 comes from one pair of GPU models at 0.6B. The tolerance was loosened during the study, after one arm's result was known. HQQ4's WITHIN class at 32B has an ARC-Easy margin smaller than that band.
- **Not a leaderboard result.** The scores use the project's own pinned scorer.

## 8. Reproducing the results

The code is at [github.com/gtm-k/protected-weights](https://github.com/gtm-k/protected-weights). The 0.6B Magnitude package and its decoder are at [huggingface.co/gtm-k/Qwen3-0.6B-magnitude-uniform3-fit10](https://huggingface.co/gtm-k/Qwen3-0.6B-magnitude-uniform3-fit10). The 32B Magnitude package and its decoder are at [huggingface.co/gtm-k/Qwen3-32B-magnitude-uniform3-fit10](https://huggingface.co/gtm-k/Qwen3-32B-magnitude-uniform3-fit10). Each repository holds one package. The HQQ packages are not published.

- **Step 1.** Use Python 3.11 and the pinned dependency lock of the jobs, `cloudrun/requirements-job.lock`. The cloud runs used the container image and lock of Section 3.6.
- **Step 2.** Fetch the model and the two datasets at the revisions of Section 3.6. The code checks the file hashes and refuses other inputs. Also fetch the four lm-evaluation-harness reference files to `artifacts/reference/`, as the README section "Reference files and tests" describes. They are not in the repository. The same README section tells how to restore one vendored test file that the repository leaves out. The scorer checks the hashes of the reference files and executes selected code extracted from them. It does not run the whole harness.
- **Step 3.** Encode and validate each arm with the first command below. Magnitude encodes on CPU and also takes `--workers <n> --executor process`. HQQ needs a CUDA GPU. Each compressed encode also needs `--abort-after-projected-seconds <seconds>`, a bound on the projected run time.
- **Step 4.** Decode, score and publish each arm with the second command. Original at 32B has no package. Its job ran `score publish` without the `input-run` input.
- **Step 5.** Build the aggregate with the third command. Give one `--input-run` for each encode output and each score output, with one score for each size and arm. Leave out repeat scores. The aggregate needs the variable `CLOUDRUN_SOURCE_SHA` or a file `ARCHIVE.json`. It refuses a score whose job had no bootstrap record (`--bootstrap-record`).
- **Step 6.** Compare your weights and scores with `results/aggregate.json`. For each arm it holds `manifest_sha256`, `loaded_state_anchor` and `file_inventory`. The file `results/README.md` describes the fields. The 32B Original is score-only and has no package. Its `manifest_sha256` is null, and five of its inventory entries have no hash. Compare its model revision and its `loaded_state_anchor` instead.
- **Step 7, optional, 0.6B only.** On a different GPU model, read Section 6.5 first. The fourth command applies the final cross-device rule. It accepts only the 0.6B profile. It needs a laptop parity receipt and a cross-device report, and this release publishes neither. A reproducer must first make both on their own two machines. The step is archival: the code that makes them also needs the earlier item records of the study and repeat HQQ encodes, so two new machines alone are not enough.

The commands below show the form of each step. They are not complete templates. They are the command lines of the cloud jobs, with each path replaced by a name in angle brackets and some arguments left out. The profile is `qwen3-0.6b` or `qwen3-32b`. The arm is `original`, `magnitude`, `hqq4` or `hqq8`. The jobs also passed a machine name, a bootstrap record, the abort bound of Step 3 and time limits. The launcher in `cloudrun/launcher` builds the full command lines of the first three commands. To submit a job, the launcher also needs a Windows host, an upload record of the code archive, a credit ledger, submitted producer records for the input runs and, for jobs other than the aggregate that take inputs, authenticated producer receipts. The launcher takes the vendored files from the commit, so it refuses to upload the public commit, which lacks one vendored test file. To submit jobs, commit the restored file in your own copy and upload that revision (README, "Reference files and tests"). The fourth command is a separate check. It runs on the laptop, outside the cloud jobs.

```text
python -m cloudrun encode validate publish --arm <arm> --profile <profile> --final --allow-test <profile> --run-id <run-id> --out <work-dir> --publish-to <run-dir> --inputs model=<model-dir> reference=artifacts/reference
python -m cloudrun decode score publish --arm <arm> --profile <profile> --final --allow-test <profile> --run-id <run-id> --out <work-dir> --publish-to <run-dir> --data-layout hub --device cuda:0 --inputs model=<model-dir> wikitext=<wikitext-dir> arc=<arc-dir> reference=artifacts/reference input-run=<encode-run-dir>
python -m cloudrun.aggregate --out <aggregate.json> --input-run <run-dir> --input-run <run-dir>
python -m scripts.check_cross_device --report <cross-device-report.json> --l1-parity <parity-v3.json> --out <new-file.json>
```

The 32B per-item scores stay with the job outputs. The published aggregate holds aggregate values only. A custom package needs the decoder that ships with it. It is not a standard Transformers checkpoint.

The code of this repository is under the Apache License 2.0. This paper and the documents are under CC BY 4.0. Qwen3 models are published under Apache 2.0 (Yang et al. 2025). The vendored HQQ library is under the Apache License 2.0. The file `NOTICE.md` of the repository lists the terms of the other third-party material, the models and the datasets.

Figures 1 and 3 are built from the data files in `paper/figures-data`. Figures 2 and 4 are built from `results/aggregate.json`. All four are built by `paper/figures/make_figures.py`.

## 9. Compute and cost

The 0.6B local study ran on one laptop. The Magnitude run took 3,534 seconds in total. Conversion and validation took 2,561 seconds (42.7 minutes) of CPU work, and scoring took 776 seconds (12.9 minutes) on the GPU.

The cloud runs used Hugging Face Jobs. GPU jobs ran on one 96 GB GPU with 23 vCPU and 256 GB of RAM, at 2.75 USD per hour. The Magnitude encode ran on a CPU machine with 32 vCPU and 256 GB of RAM, at 1.90 USD per hour. At 32B it used 32 worker processes, as the resolved configuration of that job records. The default of the published launcher file is 16. Small jobs ran on a basic CPU machine at 0.01 USD per hour.

Table 12. Compute by run, from the billing record of the cloud jobs. Hours are billed job time. Each row is rounded by itself, so the rounded hours sum to 14.35.

| Run | Machine | Hours | Cost (USD) |
|---|---|---:|---:|
| 0.6B, four arms: encodes, scores and repeats, 12 jobs | CPU and GPU | 1.17 | 3.16 |
| 32B Original, two scores | GPU | 2.35 | 6.46 |
| 32B Magnitude, encode and score | CPU, then GPU | 3.17 | 7.22 |
| 32B HQQ4, two encode attempts and score | GPU | 2.14 | 5.90 |
| 32B HQQ8, encode and score | GPU | 1.98 | 5.46 |
| Checks, probes, development scores, other failed jobs and aggregates, 24 jobs | CPU and GPU | 3.54 | 8.40 |
| Total | | 14.34 | 36.60 |

The project used more compute than the reported runs. The 45 billed jobs cost 36.60 USD in total. The first HQQ4 encode attempt at 32B ran 801 seconds and cost 0.62 USD. The relaunch took 2,408 seconds, and the score job took 4,495 seconds. The HQQ8 encode at 32B took 2,503 seconds, and its score job took 4,625 seconds. Table 13 lists the cloud jobs that did not complete.

Table 13. Cloud jobs that failed or timed out, over all 45 billed jobs.

| Job | Date | Outcome | Completed run followed |
|---|---|---|---|
| Infrastructure check on a CPU machine | 2026-11-01 | failed | yes |
| Development score of 32B Original | 2026-11-01 | timeout | yes |
| Infrastructure check on the GPU machine | 2026-11-01 | failed | yes |
| Large-file transfer check on a basic CPU machine | 2026-11-01 | failed | yes, on a larger CPU machine |
| HQQ4 encode at 0.6B | 2026-11-01 | failed | yes |
| Probe of the 32B Magnitude encode, 32 workers | 2026-11-01 | failure status by design (Section 5.1) | no rerun; its record was used |
| Probe of the 32B Magnitude encode, 16 workers | 2026-11-01 | failure status by design (Section 5.1) | no rerun; its record was used |
| HQQ4 encode at 32B | 2027-01-01 | stopped by the job's own time projection after 13 minutes; the projection counted the start-up time as work | yes, a relaunch with a wider bound |

## References

Table 14 lists the works that this report cites. The file `references.md` records what was read for each work.

Table 14. Works cited. Each entry was read on its linked page on 2026-12-31.

| Work | Title and location |
|---|---|
| Badri and Shaji (2023) | [Half-Quadratic Quantization of Large Machine Learning Models](https://dropbox.tech/machine-learning/halfquadratic-quantization-of-large-machine-learning-models), technical blog report of 2023, republished by Dropbox Tech in 2025 |
| Biderman et al. (2024) | [Lessons from the Trenches on Reproducible Evaluation of Language Models](https://arxiv.org/abs/2405.14782), arXiv:2405.14782 |
| Clark et al. (2018) | [Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge](https://arxiv.org/abs/1803.05457), arXiv:1803.05457 |
| Dettmers et al. (2023) | [SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression](https://arxiv.org/abs/2306.03078), arXiv:2306.03078 |
| Frantar et al. (2022) | [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323), arXiv:2210.17323, ICLR 2023 |
| Kim et al. (2024) | [SqueezeLLM: Dense-and-Sparse Quantization](https://proceedings.mlr.press/v235/kim24f.html), International Conference on Machine Learning, PMLR 235, pages 23901–23923, [arXiv:2306.07629](https://arxiv.org/abs/2306.07629) |
| Merity et al. (2016) | [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843), arXiv:1609.07843 |
| Yang et al. (2025) | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), arXiv:2505.09388 |
| Zadeh et al. (2020) | [GOBO: Quantizing Attention-Based NLP Models for Low Latency and Energy Efficient Inference](https://arxiv.org/abs/2005.03842), arXiv:2005.03842, MICRO 2020 |

## Appendix A. The algorithm step by step

Input: one target matrix as BF16 words. Each row length is a multiple of 128.

### A.1. Groups

Split each row into groups of 128 consecutive weights. Convert each BF16 word to its exact float64 value.

### A.2. The count k

Let m be the largest absolute value of the group. For each weight w, the label is floor(|w| / (m / 127) + 0.5) in float64, limited to 0 through 127. A half therefore rounds up. If m is zero, every label is 0 and k is 0. The count k is the number of weights whose label is a prime number.

### A.3. Selection

Sort the weights by absolute value, largest first, with a stable sort so that the lower index wins a tie. The first k weights are protected. The mask has one bit per weight. The other weights are eligible.

### A.4. Levels

The level template is c = (-1, -2/3, -1/3, 0, 1/3, 2/3, 1), stored as float64. For a scale s, the seven level values are the products s × c in float64. Each product passes through float32 and is then rounded to the nearest BF16 word.

### A.5. Assignment

Each eligible weight takes the code of the nearest level value, measured on the rounded BF16 values. On equal distance, the earlier code in the order 3, 2, 4, 1, 5, 0, 6 wins. Code 3 is the zero level.

### A.6. Fit

- **Step 1.** Set s to the largest absolute eligible value, stored as float32.
- **Step 2.** Assign codes. Compute the squared error between the eligible weights and their BF16 level values, summed in index order in float64. This is candidate 0.
- **Step 3.** Compute the next scale: the sum of w × c over the eligible weights, divided by the sum of c × c, stored as float32. Keep the previous scale if the sum of c × c is zero, if the result is not a positive finite number, or if a level of the new scale is not finite.
- **Step 4.** Repeat steps 2 and 3 for exactly ten updates. That gives 11 candidates.
- **Step 5.** Keep the earliest candidate with the smallest squared error.

A group with no eligible weight, or with only zero eligible weights, needs no fit. It stores scale 1, and each eligible zero takes code 3.

### A.7. Output

For each target matrix the package stores: one code per eligible weight, one mask bit per weight, the protected BF16 words, one float32 scale per group, and the seven template values. The first local study stored the template once per package. The code has the nominal label "3-bit". The complete package holds 14.5379 bits per parameter at 0.6B. The decoder rebuilds each eligible weight as the BF16 word of its level and copies each protected word.

### A.8. Validation

An independent implementation of steps A.2 to A.6 checks every group against the source weights. The decoded model state is hashed and compared before any score.

The code performs the sums as separate products and additions in a fixed order. The decoded Magnitude weights were equal on the two machines of Section 5.1. No other machine was tested.

### A.9. Scoring details

Each ARC-Easy choice follows the prompt with one space before it. The character length that normalizes the score does not count that space. The ARC-Easy interval is the smallest and the largest of the four products 100 × p × (2t − 1), where p and t are the endpoints of the two binomial intervals. The perplexity bootstrap resamples 74 blocks, 73 of 4,096 targets and a last one of 69, and weights each block by its target count.

## Appendix B. Storage accounting detail

### B.1. Bits per target weight of the recipe

Let f be the share of target weights that are protected. Per target weight the payload holds the streams of Table B1.

Table B1. Streams of the recipe's target payload, as logical rates before byte padding.

| Stream | Bits per target weight |
|---|---|
| Codes | 3 × (1 − f) |
| Mask | 1 |
| Protected BF16 words | 16 × f |
| Group scales | 32 / 128 = 0.25 |

At 0.6B, f is 129,565,858 / 440,401,920 = 29.42%. The target payload is 444,508,126 bytes, which is 8.0746 bits per target weight. The first study reported about 8.0758 bits per target element for the same streams, counted on the target files with their headers.

The rates of Table B1 give 444,508,039.25 bytes at 0.6B. The recorded payload is 694 bits larger, because the code stream of each tensor is rounded up to whole bytes. The 10,976 bytes of level templates are not in the target payload. They are in the complete package.

### B.2. HQQ

The HQQ payload holds the packed codes plus a scale and a zero value per group of 128. The group values add 0.25 bits per target weight: 4.2500 for HQQ4 (233,963,520 bytes) and 8.2500 for HQQ8 (454,164,480 bytes). Original holds 16.0000 bits per target weight (880,803,840 bytes).

### B.3. The three denominators at 0.6B, for the recipe

Table B2. The three storage figures of the recipe at 0.6B.

| Figure | Denominator | Value |
|---|---|---:|
| Bits per target weight, cloud run | 440,401,920 target elements | 8.0746 |
| Package bits per parameter, cloud run | 596,049,920 unique parameters | 14.5379 |
| Bits per stored element, local study | 751,632,384 physical stored elements | 11.5282 |

The same figures for Original are 16.0000, 20.3900 and 16.17. Original is above 16.0000 bits per parameter because the complete package also holds the tokenizer and configuration files, and because the tied embedding is stored twice and counted once among parameters.

### B.4. What is not counted

Dense BF16 models that are rebuilt for scoring are not part of a package. Score outputs and logs are not part of a package.
