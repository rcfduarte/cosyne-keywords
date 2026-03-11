# Cosyne Keyword Evolution (2004--2026)

Analysis of keyword frequency trends across 22 years of [Cosyne](https://www.cosyne.org/) (Computational and Systems Neuroscience) conference abstracts.

## What is this?

This repository tracks how the vocabulary of computational and systems neuroscience has evolved over two decades, as reflected in the abstracts submitted to the Cosyne conference. It quantifies the rise and fall of key terms --- from the dominance of Bayesian inference and information theory in the early years, through the optogenetics and calcium imaging revolution, to the recent surge of deep learning, transformers, and mechanistic interpretability.

The analysis covers **39 keywords** organized into five categories:

- **AI/ML Methods**: deep learning, RNN, transformer, LLM, self-supervised, foundation model, generative model, reinforcement learning, backpropagation
- **Core Concepts**: Bayesian, population, circuit, plasticity, decision, latent, manifold, dimensionality, recurrence, predictive coding, information theory, oscillation, working memory, navigation, compositionality
- **Experimental Tech**: optogenetics, Neuropixels, calcium imaging, connectomics, fMRI
- **Model Systems**: mouse, primate, Drosophila, behavior
- **Emerging Topics**: interpretability, neuromodulation, dendritic, naturalistic, sequence, embodiment

## Methodology

1. **Data collection**: Program books (containing all accepted abstracts) were downloaded from [cosyne.org](https://www.cosyne.org/) for 2014--2026. Earlier years (2004--2013) were sourced from archived copies on Yumpu and the Wayback Machine.
2. **Text extraction**: PDF program books were converted to plain text using `pdftotext`.
3. **Keyword counting**: Each keyword is matched using a set of synonyms (e.g., "deep learning" also matches "deep neural network" and "deep network"). Short terms (4 characters or fewer) use word-boundary matching to avoid false positives.
4. **Normalization**: Raw counts are normalized to frequency per 10,000 words to account for variation in program book size across years.

## Data sources

- **2014--2026**: Official program books from [cosyne.org/archive](https://www.cosyne.org/archive)
- **2004--2013**: Archived program books from [Yumpu](https://www.yumpu.com/) and the [Wayback Machine](https://web.archive.org/)

Only the extracted text files are included in this repository. The original PDF program books are copyrighted and not redistributed.

## How to run

```bash
pip install -r requirements.txt
python analyze.py
```

By default, the script reads text files from `data/` and writes figures to `figures/`. These can be changed:

```bash
python analyze.py --data-dir /path/to/data --out-dir /path/to/output
```

## Requirements

- Python 3.10+
- numpy
- matplotlib
- plotly
- kaleido

## Figures

The analysis produces eight visualizations (both static PNG and interactive HTML):

| Figure | Description |
|--------|-------------|
| `heatmap` | Full keyword evolution heatmap, normalized by row maximum |
| `ai_rise` | Rise of AI/ML terminology with milestone annotations |
| `paradigm_shifts` | Declining vs. emerging analytical frameworks |
| `enduring_themes` | Stable themes across the full conference history |
| `experimental_tech` | Experimental technology adoption curves |
| `topic_share` | Stacked area chart of category share over time |
| `conference_growth` | Conference size by year and location |
| `emerging_prediction` | Emerging topics with linear trend projections |

All figures are in the `figures/` directory.

## License

[MIT](LICENSE)

## Citation

If you use this data or code, please cite:

> Duarte, R. (2026). Cosyne Keyword Evolution Analysis. GitHub repository: https://github.com/rcfduarte/cosyne-keywords

## Related

<!-- Link to Substack article will be added here -->
