# NusaLingo: Zero-Shot Transfer from Indonesian to Local Languages

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jekyz-zzz/nusalingo/blob/main/notebooks/nusalingo.ipynb)

How well does a classifier trained only on Indonesian work on Indonesian local languages it has never seen? This project compares three approaches on the NusaX sentiment subset (Winata et al., 2023) for five languages: Indonesian, Javanese, Sundanese, Buginese, and Toba Batak.

- **TF-IDF + logistic regression** (word 1–2 grams and character 2–5 grams)
- **IndoBERT** (`indobenchmark/indobert-base-p1`)
- **XLM-R** (`FacebookAI/xlm-roberta-base`)

Each model is evaluated in two scenarios: *in-language* (train and test on the same language) and *zero-shot* (train on Indonesian, test on a local language). Transformer results are averaged over five seeds.

## Key Findings

| Zero-shot from Indonesian (macro-F1) | TF-IDF (char) | IndoBERT | XLM-R |
|---|---|---|---|
| Javanese | 61.3 | 73.6 | **81.0** |
| Sundanese | 52.9 | 62.6 | **71.9** |
| Buginese | **38.6** | 21.3 | 29.0 |
| Toba Batak | **49.6** | 34.3 | 30.8 |

*Majority baseline: 18.4. In-language Indonesian: IndoBERT 89.8, XLM-R 87.8, TF-IDF 77.1.*

1. **The ranking reverses.** Transformers win on Javanese and Sundanese. TF-IDF wins on Buginese and Toba Batak. The differences are significant under a paired bootstrap test with Holm correction.
2. **Transformers collapse to the neutral class.** On Buginese, IndoBERT predicts 90.5% of sentences as neutral, and recall for the positive class is only 2–7% across models.
3. **IndoBERT depends on lexical overlap.** At the sentence level, a +0.1 increase in word overlap with the Indonesian source raises the odds of a correct IndoBERT prediction by 1.46× (significant). TF-IDF shows no effect (1.00).
4. **Robustness checks.** A wider regularization grid raises TF-IDF on Buginese to 51.6. Training XLM-R for 15 epochs improves in-language scores on local languages by 7.6–10.3 points but does not improve zero-shot transfer.

![Transfer matrices](figures/gambar_4_1_heatmap.png)

## Repository Structure

```
nusalingo/
├── notebooks/nusalingo.ipynb   # all experiments, in report order
├── results/                    # metrics, significance tests, predictions (CSV)
├── figures/                    # figures used in the report
├── requirements.txt
└── README.md
```

## How to Run

Open the notebook in Google Colab (badge above) and select **Runtime → Run all**. The data is downloaded automatically from the official NusaX repository. Training cells are resumable: finished runs are saved and skipped on re-run. Full transformer training (50 runs) needs a GPU, while every other section runs on CPU.

Main environment: Python 3.13, PyTorch 2.14, Transformers 5.22.1, scikit-learn 1.6.1.

## Data

This repository does not redistribute the dataset. Please refer to the [NusaX repository](https://github.com/IndoNLP/nusax) for the data and its license.

> Winata, G. I., Aji, A. F., Cahyawijaya, S., Mahendra, R., Koto, F., Romadhony, A., Kurniawan, K., Moeljadi, D., Prasojo, R. E., Fung, P., Baldwin, T., Lau, J. H., Sennrich, R., & Ruder, S. (2023). NusaX: Multilingual parallel sentiment dataset for 10 Indonesian local languages. In *Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics* (pp. 815–834).

## Author

Muhammad Zahy Riza, Informatics Engineering, Universitas Sriwijaya.
Originally developed as a research project for the Research Methodology course.
