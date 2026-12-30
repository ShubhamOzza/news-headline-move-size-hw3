# HW3: Do news headlines tell us how much a stock will move?

This is my third NLP homework. It pulls the story together from HW1 (a sentiment lexicon) and HW2 (topic modeling on the same news headlines), and changes three things on purpose: **the target, the tokenizer, and the ML approach**.

**Full write-up with every table and chart: [`HW3_Headline_Story.ipynb`](HW3_Headline_Story.ipynb)** (all code output is saved inside the notebook, so it is readable without running anything).

## The story in one minute

1. In HW1 I tried to predict whether a stock goes **up or down** from its news headlines. On months the model had never seen, it was a coin flip. That is still true here, even with fancier tokens and models (score about 0.50).
2. So I changed the question to **how much** the stock moves: a "big move" (absolute return above 1.23%, the train median) or a quiet day.
3. There is some real signal on unseen months (score 0.60 to 0.64, where 0.50 is guessing).
4. But almost all of it is **which company it is**. A table of "how often does this company have big days" with no text at all scores 0.616 and 0.614 on the two unseen periods. The headlines add very little on top.
5. The text models look great on the data they trained on (0.74) and drop to 0.55 on the newest data. Looking inside them, they mostly learned the **calendar**: *coronavirus*, *march*, *april* mean big moves because that is when the COVID crash happened.

In plain terms: headlines cannot call the direction of a stock, and what looks like text power is mostly the company and the COVID crash.

## What I changed from HW1 and HW2

| | HW1 / HW2 | HW3 |
|---|---|---|
| **Target** | up or down | big move or quiet day |
| **Tokenization** | letters-only words, stopwords removed | BPE subword tokens (Hugging Face `tokenizers`, 8,000 pieces) |
| **ML approach** | word list (lexicon) and unsupervised topics (NMF) | supervised: logistic regression on TF-IDF, and gradient boosting on a feature table |

The HW1 lexicon and HW2 topics are reused as ingredients, and I test whether each one actually helps.

## Results (ROC-AUC, target = big move)

ROC-AUC: pick a random big-move row and a random quiet row, and this is how often the model ranks the big-move one higher. 0.50 is a coin flip. Train numbers are on data the model learned from, so only test and inference are honest.

| model | train | test | inference |
|---|---|---|---|
| Constant guess (no information) | 0.500 | 0.500 | 0.500 |
| Company average only (no text) | 0.600 | 0.616 | 0.614 |
| Logistic regression, word tokens (HW2 style) | 0.734 | 0.618 | 0.553 |
| Logistic regression, BPE tokens (HW3) | 0.741 | 0.606 | 0.554 |
| **Boosting: company + headline stats (final model)** | 0.622 | 0.636 | 0.604 |
| Boosting: + topics (HW2) | 0.629 | 0.637 | 0.602 |
| Boosting: + lexicon (HW1) | 0.630 | 0.638 | 0.601 |
| Boosting: + BPE text score (HW3) | 0.664 | 0.626 | 0.587 |

Same idea for the old question, **up or down**:

| model | train | test | inference |
|---|---|---|---|
| Logistic regression, BPE tokens | 0.669 | 0.501 | 0.484 |
| Boosting: stats + topics + lexicon | 0.573 | 0.505 | 0.503 |

Final model (picked on a validation slice of train, not on test or inference), with accuracy and F1 for the "big move" class at a 0.5 cutoff:

| split | rows | share big moves | ROC-AUC (95% range) | accuracy | F1 |
|---|---|---|---|---|---|
| train | 84,988 | 0.500 | 0.622 | 0.586 | 0.575 |
| test (July 2019) | 4,466 | 0.323 | 0.636 (0.619 to 0.653) | 0.601 | 0.491 |
| inference (Oct 2020) | 2,397 | 0.500 | 0.604 (0.584 to 0.624) | 0.570 | 0.557 |

Accuracy is hard to compare across splits because the share of big moves changes so much (the test month was calm), which is why the headline score is AUC.

### A few charts

The market mood swings a lot and the model cannot see it (real share of big moves in red, model's average prediction in blue):

![monthly](figures/07_monthly_actual_vs_predicted.png)

Same models, two questions. Direction (green) is a coin flip on unseen data, size (red) is not:

![direction vs size](figures/05_direction_vs_size.png)

What the text model reads. It learned the COVID calendar, not the news:

![tokens](figures/08_top_tokens.png)

What each ingredient adds (topics, lexicon, BPE text score all add close to nothing on unseen data):

![ablation](figures/06_ablation.png)

## Token and headline stats (short version)

* Each row is all the headlines for one stock on one day, glued together (median 25 words, mean 59).
* Big moves swing from **24% of rows in December 2019 to 89% in March 2020**, then back to about 50%.
* BPE has a vocabulary of 8,000 pieces instead of 106,148 words, and **0.00% unknown tokens** on the inference period versus 2.46% for word tokens. It keeps numbers, `$` and punctuation that the HW2 cleaning threw away. It did not improve the prediction scores.
* Topics (NMF, 15 of them, refit on train only) separate the outcomes weakly: big-move share only ranges from 46% (credit ratings) to 54% (analyst price target raises, SEC filings).

## Splits

To avoid look-ahead problems, everything that learns (tokenizer, topics, lexicon, models) is fit on **train only**.

* **train**: 2019-08-01 up to 2020-09-30 (84,988 rows)
* **test**: before 2019-08-01 (4,466 rows, July 2019). This follows the course split, so test sits *before* train in time.
* **inference**: 2020-10-01 onward (2,397 rows)

Model settings (logistic regression `C`, number of boosting trees) are chosen on the last 15% of train by date. If models are within 0.005 validation AUC of each other, I take the simplest.

## What is in this repo

```
HW3_Headline_Story.ipynb        the full analysis with all outputs saved
figures/                        every chart from the notebook (PNG)
results/metrics.json            all metrics, final model choice, error bars
results/metrics_long.csv        metrics as a flat table
```

The trained tokenizer and the two models (`artifacts/`) and the test and inference predictions stay in the [Hugging Face repo](https://huggingface.co/ShubhamOza/news-headline-move-size-hw3), because the predictions file repeats course headlines. Load the tokenizer from there:

```python
from tokenizers import Tokenizer
# after downloading artifacts/bpe_tokenizer.json from the Hugging Face repo
tok = Tokenizer.from_file("artifacts/bpe_tokenizer.json")
print(tok.encode("HALLIBURTON CUTS PRICE TARGET TO $13.5 FROM $14").tokens)
```

The `.joblib` files were saved with scikit-learn 1.8.0.

## Reproducing it

The notebook expects the course file `labeled_data.csv` at `../data/labeled_data.csv` (not included here, it is the course dataset). Then `pip install scikit-learn tokenizers pandas matplotlib seaborn joblib` and run all cells. A run takes about 2 minutes. Seeds are fixed and boosting is single-threaded, so results repeat exactly. The one exception is BPE training: the trainer breaks ties between equally common pairs randomly, so a freshly trained tokenizer can move scores by about 0.001. To avoid that, the notebook trains the tokenizer once, saves it to `artifacts/bpe_tokenizer.json`, and reloads that exact file on later runs (delete the file to retrain).

## Limits, honestly

* Test is one month and inference is two weeks, so the error bars are wide and neither covers a full market cycle.
* "Big move" uses one cutoff, and market volatility changed a lot over the period.
* I do not know exactly how the return in the file is timed relative to the headline.
* The company average is the honest benchmark, and I did not beat it convincingly.

## Earlier homeworks

* HW1 (sentiment lexicon) and HW2 (RBM and NMF topics): [ShubhamOza/sentiment-headline-lexicon](https://huggingface.co/ShubhamOza/sentiment-headline-lexicon)
