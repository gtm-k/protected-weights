<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.svg">
    <img src="docs/img/hero-light.svg" alt="Protected Weights. A schematic picture: a row of bars stands for one group of model weights. The largest bars keep their exact height. The other bars are snapped to seven levels." width="100%">
  </picture>
</p>

# Protected Weights

**An experimental study project: one weight-quantization recipe, tested on Qwen3-0.6B and Qwen3-32B against limits that were fixed before the results. The recipe missed the perplexity limit at both sizes. This repository keeps the code, the numbers and the paper, so that the result can be checked.**

The recipe keeps the weights with the largest absolute values in each small group as exact 16-bit values and sends the other weights to seven levels.
It is an experimental study, done as a holiday side project with AI coding agents. It is not a product and not a maintained library. It makes no claim about novelty, speed or memory.

[Paper](paper/paper.md) · [Results page](report/index.html) (open it offline) · [Numbers](results/README.md) · [0.6B package](https://huggingface.co/gtm-k/Qwen3-0.6B-magnitude-uniform3-fit10) and [32B package](https://huggingface.co/gtm-k/Qwen3-32B-magnitude-uniform3-fit10) on Hugging Face · [Side-by-side demo](https://huggingface.co/spaces/gtm-k/protected-weights-demo) (Qwen3-0.6B, on Hugging Face Spaces)

## In plain words

A language model is a very large table of numbers, called weights. Quantization stores those numbers with fewer bits, so the file becomes smaller. The risk is that the model becomes worse.

This project tested its own custom quantization recipe, named Protected Weights here and Magnitude + Uniform3 fit10 in the paper. The pages below call it "the recipe". In every small group of weights, it keeps the few with the largest absolute values exact, and it stores the others coarsely. The project fixed three limits before it saw any result. Then it measured the recipe on a small model and on a large model, beside HQQ, a standard method made by other people.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/scorecard-dark.svg">
    <img src="docs/img/scorecard-light.svg" alt="Scorecard. Our method, Protected Weights, missed a limit at both model sizes: perplexity rose by 5.8% at Qwen3-0.6B and by 7.4% at Qwen3-32B, against a limit of 5%. The standard HQQ 8-bit preset met all three limits at both sizes. The standard HQQ 4-bit preset missed two limits at Qwen3-0.6B and met all three at Qwen3-32B." width="100%">
  </picture>
</p>

Our method did not pass. The file became smaller, but the score for predicting text (perplexity) became worse by more than the 5% that the limits allow, at both sizes. The standard method passed with a file of almost the same size. So this is a negative result. It is published so that other people can check it and need not repeat it.

## The short version

| | What came out |
|---|---|
| 🎯 **The limits** | Three thresholds, fixed before any result: perplexity at most 5% above the Original model, ARC-Easy accuracy at most 2 points below it, and a smaller package. The class of an arm uses the measured point value. That rule was set after the first study (paper, Sections 3.4 and 4.1). |
| 📉 **Qwen3-0.6B** | Package 28.70% smaller. Perplexity ratio 1.058, so the recipe **missed** the limit of 1.05. ARC-Easy accuracy rose by 1.81 points on the cloud GPU, and the interval of that change includes zero. |
| 📉 **Qwen3-32B** | Package 47.15% smaller. Perplexity ratio 1.074, so the recipe **missed** the limit again, by more. ARC-Easy changed by -9 of 2,376 items, inside its limit. |
| ⚖️ **A standard method at almost the same storage** | An 8-bit HQQ preset with almost the same storage (8.25 against about 8.07 bits per target weight) met all three limits at both sizes. At 32B its perplexity ratio was 1.001 and its ARC-Easy count did not change. |
| 🪶 **A standard method at about half the bits per weight** | At 32B, a 4-bit HQQ preset also met all three limits, with a package 69.93% smaller and a perplexity ratio of 1.043. Its ARC-Easy margin to the limit is about 6.5 items. At 0.6B the same preset was far outside the limits. |
| 🔢 **Primes and Fibonacci numbers** | The study began with selectors that protect weights by a prime or Fibonacci rule. None of the tested versions met the quality limits. A selector by size did much better at the same count. |
| 🖥️ **Two GPUs, one set of weights** | With identical decoded weights, 79 to 105 of 2,376 ARC-Easy items changed their raw or normalized answer between the laptop GPU and the cloud GPU. 37 to 61 items changed the normalized answer, which the limit uses. No arm changed its pass or fail result on the two quality limits. The registered check (at most 4 changed items) failed, and the author loosened the tolerance during the study (paper, Section 6.1). |
| 🔁 **Repeatable** | Code, pins, hashes and the aggregate numbers are stored. The 0.6B package decodes on a laptop in about half a minute. |

The label "3-bit" names only the code of the quantized weights. About 29% of the target weights stay as 16-bit values, so the target matrices hold about 8.07 bits per weight.

## How the recipe works

```mermaid
flowchart LR
    accTitle: How the recipe handles one group of weights
    accDescr: Each row of a weight matrix is cut into groups of 128 weights. In each group a fixed rule gives a count k. The k weights with the largest absolute values stay exact. The other weights go to seven levels after ten scale updates. The package stores codes, a mask, the exact values and one scale per group.
    G["One group:<br/>128 weights of a row"] --> K["A fixed rule<br/>gives the count k"]
    K --> P["The k weights with the largest<br/>absolute values stay as exact BF16"]
    K --> Q["The other weights go to<br/>7 uniform levels<br/>(10 fixed scale updates)"]
    P --> S["Package: codes, mask,<br/>exact values, one scale per group"]
    Q --> S
```

The recipe changes the attention and feed-forward matrices. Embeddings, the output head and normalization weights stay unchanged.
The count k comes from an earlier version of the study, which protected the weights whose size label was a prime number. The size-based selector reuses that count, so the two versions store almost the same number of bytes. The study did not test other counts.
[Appendix A of the paper](paper/paper.md#appendix-a-the-algorithm-step-by-step) gives each step.

## Results

Each size is compared with its own Original model on the same GPU. Quality was scored after the package was decoded back to dense BF16 weights.

**Qwen3-0.6B, cloud GPU**

| Arm | Perplexity ratio | ARC-Easy change | Package smaller by | Bits per target weight | All three limits |
|---|---:|---:|---:|---:|---|
| Recipe (Magnitude + Uniform3 fit10) | 1.0577 | +43 items, +1.81 points | 28.70% | 8.07 | Missed (perplexity) |
| HQQ, 8-bit preset | 1.0000 | -4 items, -0.17 points | 28.03% | 8.25 | Met |
| HQQ, 4-bit preset | 1.3332 | -208 items, -8.75 points | 42.53% | 4.25 | Missed (perplexity, ARC-Easy) |

**Qwen3-32B, cloud GPU**

| Arm | Perplexity ratio | ARC-Easy change | Package smaller by | Bits per target weight | All three limits |
|---|---:|---:|---:|---:|---|
| Recipe (Magnitude + Uniform3 fit10) | 1.0736 | -9 items, -0.38 points | 47.15% | 8.08 | Missed (perplexity) |
| HQQ, 8-bit preset | 1.0010 | 0 items, 0.00 points | 46.12% | 8.25 | Met |
| HQQ, 4-bit preset | 1.0435 | -41 items, -1.73 points | 69.93% | 4.25 | Met |

<p align="center">
  <img src="paper/figures/figure4.png" alt="Two plots for Qwen3-32B against bits per target weight. The recipe at 8.08 bits has a perplexity ratio of 1.0736, above the limit of 1.05. HQQ8 at 8.25 bits has 1.0010 and HQQ4 at 4.25 bits has 1.0435, both below the limit. All three ARC-Easy changes are above the limit of -2 points." width="92%">
</p>

At 32B both HQQ presets met the limits and the recipe did not. The 4-bit preset did so with about half the bits per target weight of the recipe. Its complete package is 57% of the size of the recipe's package. Its ARC-Easy margin to the limit is about 6.5 items. Between the two GPU setups at 0.6B, the ARC-Easy change of one arm moved by up to 21 items, so the paper marks the class of the 4-bit preset as not robust. The 21 items are a reporting convention from one comparison, not a measured threshold, and the study has no such comparison at 32B.
At 0.6B the picture differs: the 4-bit preset was far outside the limits, and the recipe was the closest of the first study's versions (the 8-bit preset was not in that study). These are two sizes of one model family, and the study cannot say why they differ.
Perplexity and ARC-Easy are the study's own scores under one pinned protocol. They are not leaderboard results.

## The road to the recipe

The first study ran twelve versions of Qwen3-0.6B on one laptop GPU.

<p align="center">
  <img src="paper/figures/figure1.png" alt="Two scatter plots of twelve versions of Qwen3-0.6B against package size. The recipe has a perplexity ratio of 1.058, just above the limit line at 1.05. Every other compressed version has a ratio of 1.33 or more." width="92%">
</p>

| Step | Question | Outcome |
|---|---|---|
| **Prime, Fibonacci, both** | Does a number rule on the size labels pick weights that are worth protecting? | Perplexity ratios of 1.71 to 4.65. Far outside the limits. |
| **Random, same count** | Is the prime rule better than chance? | Random gave 2.15 against 1.81 for Prime, with one seed. |
| **Golden-ratio levels** | Do levels at golden-ratio positions beat uniform levels? | Uniform levels gave the lower perplexity, with and without protection. |
| **Size-based selector** | At the same count, what if the weights with the largest absolute values are protected? | Perplexity ratio 1.058 against 1.669 for the matched prime version. This became the recipe. |
| **HQQ presets** | How does a standard method compare? | The 4-bit preset is smaller and worse. The 8-bit preset, added later, met the limits at the recipe's storage. |

The selector was chosen after the first results, on the same test sets. The paper lists this among its limits.

## What this project does not show

- It does not show that the recipe is new. SpQR and SqueezeLLM kept selected weights at higher precision before this study, and neither was run here.
- It does not rank quantizers in general. It has one model family, one preset per HQQ arm and one random seed.
- It does not measure speed or memory savings. Scoring used dense BF16 weights.
- It does not show a general effect of scale. Two sizes of one family give two points.
- The test sets were in use through the whole study. There is no held-out test.

## Try it

The two packages of the recipe are on Hugging Face, one for each model size. The commands below use the 0.6B package. The decoder needs Python 3.11 and NumPy. The commands are for Bash or another POSIX shell.

```text
hf download gtm-k/Qwen3-0.6B-magnitude-uniform3-fit10 --local-dir package
mkdir package-licence
mv package/README.md package/LICENSE package-licence/
rm -rf package/.cache package/.gitattributes
python package/hf32_decoder.py package dense cd03351e47a32acc9d536685173eb98cf439268a1228455ed618800c929999f1 qwen3-0.6b
```

The decoder accepts only the files that the manifest lists. So the third line moves the model card and the licence file into the sibling folder `package-licence`, and the fourth line deletes the download cache and the file `.gitattributes`. In Windows PowerShell these two lines fail as written: move `README.md` and `LICENSE` out of `package`, and delete `package/.cache` and `package/.gitattributes`, by hand.
The decoder writes one dense BF16 file per tensor and checks the hash of the decoded state. It prints the hash on success.
For the 32B package, use the repository name `gtm-k/Qwen3-32B-magnitude-uniform3-fit10`, the hash `ee26b8d54fd98c4fe892085456652e2d727a42ee4a94009efeabd3be2b41f49e` and the profile `qwen3-32b`. Its download is about 35 GB, and the decoded files need about 66 GB more. The study decoded it in cloud jobs. On a cloud machine with 16 vCPU and 124 GB of RAM, the commands above took about 14 minutes for the decode and printed this hash. The HQQ packages of the study are not published. It runs the Python file from the package, so read that file first, as you would any code from the Hub.

To rebuild the figures and the offline paper from the stored numbers (the figure script needs Matplotlib):

```text
python -IB paper/figures/make_figures.py
python -IB paper/build_html.py
```

### Reference files and tests

The scorer follows four files of lm-evaluation-harness at one pinned commit. The repository does not hold them. The scorer checks their hashes (`quantlab/evaluate.py`) and executes selected code that it extracts from them. It does not run the whole harness. Fetch them into `artifacts/reference/`, which git ignores (the commands of this section are for Bash):

```text
mkdir -p artifacts/reference
base=https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/d6de81643928d653435c431bae19945d41d32520/lm_eval
curl -L -o artifacts/reference/model.py $base/api/model.py
curl -L -o artifacts/reference/task.py $base/api/task.py
curl -L -o artifacts/reference/huggingface.py $base/models/huggingface.py
curl -L -o artifacts/reference/arc_easy.yaml $base/tasks/arc/arc_easy.yaml
```

The repository also leaves out one vendored test file of einops, for a licence reason ([NOTICE.md](NOTICE.md)). The launcher tests check the vendored tree against its recorded hashes, so restore that file from PyPI first. Git ignores it:

```text
python -m pip download einops==0.8.1 --no-deps -d ../einops-wheel
python -c "import zipfile,glob; zipfile.ZipFile(glob.glob('../einops-wheel/einops-0.8.1-*.whl')[0]).extract('einops/tests/test_examples.py', 'vendor/hqq-0.2.8.post1')"
```

The SHA-256 of the restored file must be `a6c77ffc258e717d89e403d7c6c151bd79692a6f728a84d012711e6c44ad3ca7`.

On Windows, clone with `git clone -c core.autocrlf=false <url>`. The code checks the byte hashes of some of its own files when it loads, and a conversion of line endings breaks those checks.

The tests of the job launcher then run with no model and no dataset. They need Python 3.11, pytest, NumPy, PyYAML and the packages of `cloudrun/requirements-launcher.lock`:

```text
python -m pytest tests/cloudrun/launcher
```

In a fresh Windows clone with both fetch steps done, 312 of the 313 tests pass. One test (`test_real_archive_and_protected_coverage`) builds the code archive from the files of the commit, so it fails while the repository leaves the einops file out.
The restore repairs the checks of the working tree only. For the same reason the launcher refuses to upload this commit as the code of a job: its uploader takes the vendored files from the commit. To submit jobs, commit the restored file in your own copy first. The code archive of that copy then has the same file list as the archive of the study.

The other tests need the pinned models and datasets, a GPU for some, and in part the author's sealed inputs. They are kept as the record of what the study checked, and most of them do not run from this checkout alone.

### About the code

The code is the frozen code of the study. The files that produced the scores are byte-for-byte the files in this repository, so the file hashes in the results still match. There is one exception: one vendored test file of einops is left out, for a licence reason ([NOTICE.md](NOTICE.md)). The study never ran that file. The hash of the whole code archive in the results includes that file, so this commit alone does not reproduce the archive hash.
For that reason the code keeps some marks of the machine and the account it ran on:

- `cloudrun/launcher/jobs.toml` names the author's private Hugging Face repository and storage bucket. Put your own names there to run a job.
- Code and tests hold paths on the author's laptop, for example in `quantlab/evaluate.py` and `tests/hf32/test_hqq.py`. Test fixtures repeat the private repository and bucket names.
- Many code comments cite planning documents ("PLAN.md", "DESIGN.md", a decision log) and a `.review/` folder. Those are private and are not published.
- `quantlab/` and `scripts/run_*.py` are the 0.6B laptop study. They are an archive: they check for the author's project folder, sealed data and earlier run records, so they do not run elsewhere unchanged.
- `cloudrun/` is the runner for Hugging Face Jobs that both sizes used later. Its inputs and names are configurable.
- To score an HQQ package, the runner executes decoder and library files from the package folder after it checks their hashes. Treat a package from another person as code.
- The requirement files pin the library versions that the study was scored with, and they stay as they are. Several of these versions have published security advisories. Install them in an isolated environment, and do not use them to load models or datasets from a source that you do not trust.

The 32B jobs ran on one GPU with 96 GB of memory (NVIDIA RTX PRO 6000); the study did not find the smallest GPU that works. All jobs of the study cost about 37 USD of rented compute here, for both sizes and all checks. [Section 8 of the paper](paper/paper.md#8-reproducing-the-results) gives the steps.

## Read more

| | |
|---|---|
| [paper/paper.md](paper/paper.md) | The paper: method, all twelve versions, the 32B runs, the cross-device record and the limits. An [offline HTML form](paper/paper.html) is beside it. |
| [report/index.html](report/index.html) | The results page that the study's own code renders from the aggregate, with one block of correction notes added at its top. Open it offline in a checkout. |
| [results/README.md](results/README.md) | The aggregate numbers as JSON, with the hashes of the inputs, and notes on the results page. |
| [NOTICE.md](NOTICE.md) | Licences, third-party code, and the pinned models and datasets. |

The records name run identifiers and commits of the development history. That history is private, and this repository omits it.

## Licence and citation

The code is under the [Apache 2.0 licence](LICENSE). The paper, the documents and the results are under
[CC BY 4.0](LICENSE-CC-BY-4.0). Material from other sources keeps its own terms, and [NOTICE.md](NOTICE.md) lists it.
[CITATION.cff](CITATION.cff) gives the citation.

Qwen3 is the work of the Qwen team at Alibaba Cloud. HQQ is the work of Hicham Badri and Appu Shaji. This repository includes no model weights and no dataset rows.
