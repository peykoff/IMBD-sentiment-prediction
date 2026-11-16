# IMDB Sentiment Classification

Predicting whether a movie review is positive or negative on the [IMDB dataset](https://huggingface.co/datasets/stanfordnlp/imdb) (25,000 training and 25,000 test reviews), with PyTorch.

Midterm project for the *Advanced Machine Learning and Deep Learning* course at SUPSI (2026). Everything is in one notebook: [`IMDB_sentiment.ipynb`](IMDB_sentiment.ipynb).

## What is in the notebook

1. **Data**: checks (duplicates, HTML tags, class balance), tokenization, vocabulary of 10,000 words, padding to 500 tokens, and a TF-IDF + logistic regression baseline.
2. **Feed-forward networks** on word indices and on bag of words.
3. **Word embeddings**: Flatten vs. average of the embeddings.
4. **1D convolutions**.
5. **Recurrent networks**: SimpleRNN, LSTM, Conv1D + LSTM, and the effect of pre- vs. post-padding.
6. **Improvements**: Dropout, Batch Norm, Layer Norm, MC Dropout, ensemble of 3 seeds.
7. **Final evaluation** on the test set, ROC / precision-recall curves, PCA / t-SNE / UMAP of the LSTM hidden state, and error analysis.

## Results (test set, 25,000 reviews)

| Model | Test accuracy |
|---|---|
| TF-IDF + logistic regression (baseline) | **0.9050** |
| FFN on bag of words | 0.8808 |
| Embedding + average | 0.8600 |
| Embedding + Conv1D | 0.8503 |
| SimpleRNN / LSTM / Conv1D + LSTM | 0.8086 / 0.8580 / 0.8616 |
| Conv1D + LSTM + Dropout, ensemble of 3 seeds | 0.8937 |

The best network does not beat the linear baseline: on IMDB the sentiment is mostly given by which words appear, and a well-regularized linear model on all words and bigrams is hard to beat with ~20,000 training reviews.

![Test accuracy of all models](figures/test_accuracy.png)

## Running it

```bash
pip install -r requirements.txt
jupyter notebook IMDB_sentiment.ipynb
```

The dataset is downloaded automatically from Hugging Face. The notebook uses `device = "mps"` (Apple silicon); change it to `"cuda"` or `"cpu"` in the setup cell on other machines.
