# References and checks for statements about other work

**Reading notes made on 31 December 2026.** Each entry below was read on its own page on that date. For an arXiv entry, the title, the authors, the date and the abstract were read from the abstract page. The full text of the papers was not read. Page text was treated as data. Searches used the paper titles only.

Status words at the end of each line: [opened] = the passage that matters was read in the source; [partly] = part of the source was read; [not opened] = the source could not be read.

## Reference list (alphabetical)

- **Badri, H. and Shaji, A.** 2023. Half-Quadratic Quantization of Large Machine Learning Models. Technical blog report, republished by Dropbox Tech on 22 Oct 2025. https://dropbox.tech/machine-learning/halfquadratic-quantization-of-large-machine-learning-models . Read on the republication: the title, both authors, the editor note "originally published in 2023" and the words "requiring no calibration data". The original 2023 page was not opened. No arXiv or proceedings page was found. Accessed 2026-12-31. [partly]
- **Biderman, S., Schoelkopf, H., Sutawika, L., Gao, L., Tow, J., Abbasi, B. et al.** 2024. Lessons from the Trenches on Reproducible Evaluation of Language Models. arXiv:2405.14782, 23 May 2024. https://arxiv.org/abs/2405.14782 . Read: the title, the first six authors, the date and the abstract, which names the Language Model Evaluation Harness (lm-eval). The software repository was not opened. Accessed 2026-12-31. [partly]
- **Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C. and Tafjord, O.** 2018. Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. arXiv:1803.05457, 14 Mar 2018. https://arxiv.org/abs/1803.05457 . Read: the title, the authors, the date and the abstract, which describes the Challenge Set and the Easy Set. No venue was checked, so none is given. Accessed 2026-12-31. [partly]
- **Dettmers, T., Svirschevski, R., Egiazarian, V., Kuznedelev, D., Frantar, E., Ashkboos, S., Borzunov, A., Hoefler, T. and Alistarh, D.** 2023. SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression. arXiv:2306.03078, 5 Jun 2023. https://arxiv.org/abs/2306.03078 . Read: the title, the authors, the date and the abstract: "identifying and isolating outlier weights ... storing them in higher precision, while compressing all other weights to 3-4 bits". Accessed 2026-12-31. [partly]
- **Frantar, E., Ashkboos, S., Hoefler, T. and Alistarh, D.** 2022. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. arXiv:2210.17323, 31 Oct 2022; the arXiv comment reads "ICLR 2023". https://arxiv.org/abs/2210.17323 . Read: the title, the authors, the date, the comment and the abstract. The proceedings page was not opened. Accessed 2026-12-31. [partly]
- **Kim, S., Hooper, C., Gholami, A., Dong, Z., Li, X., Shen, S., Mahoney, M. W. and Keutzer, K.** 2024. SqueezeLLM: Dense-and-Sparse Quantization. International Conference on Machine Learning (ICML), PMLR 235, pages 23901-23923. https://proceedings.mlr.press/v235/kim24f.html ; arXiv:2306.07629, https://arxiv.org/abs/2306.07629 . Read: the title, the authors, the pages, the date (8 Jul 2024) and the conference title on the proceedings page, and the arXiv abstract. Accessed 2026-12-31. [partly]
- **Merity, S., Xiong, C., Bradbury, J. and Socher, R.** 2016. Pointer Sentinel Mixture Models. arXiv:1609.07843, 26 Sep 2016. https://arxiv.org/abs/1609.07843 . Read: the title, the authors, the date and the abstract, which introduces the WikiText corpus. No venue was checked, so none is given. Accessed 2026-12-31. [partly]
- **Yang, A. et al.** 2025. Qwen3 Technical Report. arXiv:2505.09388, 14 May 2025. https://arxiv.org/abs/2505.09388 . Read: the title, the first author, the date and the abstract, which states "all Qwen3 models are publicly accessible under Apache 2.0". Accessed 2026-12-31. [partly]
- **Zadeh, A. H., Edo, I., Awad, O. M. and Moshovos, A.** 2020. GOBO: Quantizing Attention-Based NLP Models for Low Latency and Energy Efficient Inference. arXiv:2005.03842, 8 May 2020; the arXiv comment reads "Accepted at the 53rd IEEE/ACM International Symposium on Microarchitecture - MICRO 2020". https://arxiv.org/abs/2005.03842 . Read: the title, the authors, the date, the comment and the abstract. The proceedings page was not opened. Accessed 2026-12-31. [partly]

## Sources that the paper does not cite

- **PyTorch documentation, note on reproducibility.** https://docs.pytorch.org/docs/stable/notes/randomness.html . Considered as an outside reference for score differences across devices. The request returned a redirect page without the text, so the paper does not cite it. Accessed 2026-12-31. [not opened]
- **NeurIPS paper checklist.** https://neurips.cc/public/guides/PaperChecklist . Items 1 to 16 were read and used as a structure check for the draft. The paper does not cite it. Accessed 2026-12-31. [opened]

## How the paper uses each work

| Work | Statement in the paper | Place in the paper | Words in the source | Verdict |
|---|---|---|---|---|
| Frantar et al. (2022) | GPTQ quantizes large language models to 3 or 4 bits per weight using one-shot post-training quantization with approximate second-order information. | Section 2 | "a new one-shot weight quantization method based on approximate second-order information"; "3 or 4 bits per weight" | supported |
| Badri and Shaji (2023) | HQQ needs no calibration data. | Section 2 | "requiring no calibration data" | supported |
| Zadeh et al. (2020) | GOBO quantized most parameters of BERT models to low-bit codes. | Section 2 | abstract of arXiv:2005.03842 | supported by the abstract |
| Dettmers et al. (2023) | SpQR isolates error-sensitive outlier weights at higher precision and quantizes the remainder to 3-4 bits. | Section 2 | "identifying and isolating outlier weights ... storing them in higher precision, while compressing all other weights to 3-4 bits" | supported |
| Kim et al. (2024) | SqueezeLLM uses sensitivity-based nonuniform fitted quantization plus dense/sparse decomposition for outliers and sensitive weights. | Section 2 | abstract of arXiv:2306.07629 | supported by the abstract |
| Yang et al. (2025) | Qwen3 models are published under Apache 2.0. | Section 8 | "all Qwen3 models are publicly accessible under Apache 2.0" | supported |
| Merity et al. (2016) | Source of the WikiText corpus. | Section 2 | abstract of arXiv:1609.07843 | supported by the abstract |
| Clark et al. (2018) | Source of the ARC test sets. | Section 2 | abstract of arXiv:1803.05457 | supported by the abstract |
| Biderman et al. (2024) | Source of lm-evaluation-harness, whose reference files the scorer follows. | Section 2 | abstract of arXiv:2405.14782 | supported by the abstract |

