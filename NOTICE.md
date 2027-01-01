# Licences and material from other sources

Copyright (c) 2026 Gowtham Kethineedi.

## This project

| Part | Licence |
|---|---|
| Code: `quantlab/`, `cloudrun/`, `scripts/`, `tests/`, `configs/`, and the scripts in `paper/` | [Apache 2.0](LICENSE) |
| Paper, figures, documents and results (excluding code): `paper/`, `report/`, `results/`, `docs/`, `README.md` | [CC BY 4.0](LICENSE-CC-BY-4.0) |

These licences cover our work only. Third-party material keeps its own terms.

## Material from other sources

| Material | Place | Terms |
|---|---|---|
| HQQ (Half-Quadratic Quantization) 0.2.8.post1, the comparison quantizer | `vendor/hqq-0.2.8.post1/hqq/` | Apache 2.0. The licence text is in `vendor/hqq-0.2.8.post1/hqq-0.2.8.post1.dist-info/licenses/LICENSE`. Source: https://github.com/mobiusml/hqq |
| Code inside HQQ that its authors took from gpt-fast (`hqq/backends/torchao.py`, packing logic; `hqq/utils/generation_hf.py`, three sampling functions, copied through a gist that credits gpt-fast) and from TorchAO (`hqq/utils/patching.py`, one function) | `vendor/hqq-0.2.8.post1/hqq/` | BSD 3-Clause, Copyright 2023 Meta. The notice is in [licenses/BSD-3-Clause-Meta.txt](licenses/BSD-3-Clause-Meta.txt). Sources: https://github.com/pytorch-labs/gpt-fast and https://github.com/pytorch/ao |
| einops 0.8.1, a dependency of HQQ | `vendor/hqq-0.2.8.post1/einops/` | MIT. `vendor/hqq-0.2.8.post1/einops-0.8.1.dist-info/licenses/LICENSE` |
| termcolor 3.1.0, a dependency of HQQ | `vendor/hqq-0.2.8.post1/termcolor/` | MIT. `vendor/hqq-0.2.8.post1/termcolor-3.1.0.dist-info/licenses/COPYING.txt` |

The repository does not hold files of lm-evaluation-harness (MIT, https://github.com/EleutherAI/lm-evaluation-harness). The scorer follows four of its files at commit `d6de81643928d653435c431bae19945d41d32520`. A user fetches them (README, "Reference files and tests"). The scorer checks their hashes and executes selected code that it extracts from them; it does not run the whole harness.

The vendored trees are unchanged copies, with one file left out. `scripts/export_vendor.py` and `cloudrun/hqq-deps.json` record how they were exported, with their hashes.

The file left out is `vendor/hqq-0.2.8.post1/einops/tests/test_examples.py` (11,538 bytes, SHA-256 `a6c77ffc258e717d89e403d7c6c151bd79692a6f728a84d012711e6c44ad3ca7`). It is a test of einops, and the study never ran it. It holds excerpts from a third-party repository for which we found no licence, so this repository does not distribute it. A user can restore it from the einops 0.8.1 wheel on PyPI (README, "Reference files and tests"); git ignores the restored file. Until then, the checks of the vendor tree against `cloudrun/hqq-deps.json` fail, and so do 8 of the 313 launcher tests (measured on Windows). After the restore, one test still fails, and the launcher refuses to upload this commit, because both build the code archive from the files of the commit.

## Models and data

The repository holds no model weights and no dataset rows. The study reads these pinned items from the Hugging Face Hub:

| Item | Revision | Licence on its page |
|---|---|---|
| `Qwen/Qwen3-0.6B` | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache 2.0 |
| `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` | Apache 2.0 |
| `Salesforce/wikitext`, configuration `wikitext-2-raw-v1` | `b08601e04326c79dfdd32d625aee71d232d685c3` | CC BY-SA 3.0 and GFDL in the page metadata. The licensing section of the same page says CC BY-SA 4.0. |
| `allenai/ai2_arc`, configuration `ARC-Easy` | `210d026faf9955653af8916fad021475a3f00453` | CC BY-SA 4.0 |

Read each page for the licence in force before you reuse a model or a dataset.

## Earlier work

Keeping selected weights at higher precision while the other weights take a low-bit code is not new. SpQR and SqueezeLLM did it before this study, and the paper cites both. This study did not run those methods.
