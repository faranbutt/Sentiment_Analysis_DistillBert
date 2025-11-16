# DistilBERT Sentiment Analysis

A sentiment analysis classifier using DistilBERT, a distilled version of BERT that is faster and lighter while maintaining competitive performance. This project demonstrates how to use DistilBERT as a feature extractor for binary sentiment classification tasks.

## Architecture

The project uses DistilBERT to extract contextual embeddings from text, which are then fed into a Logistic Regression classifier for sentiment prediction.

<img src="https://jalammar.github.io/images/distilBERT/distilbert-bert-sentiment-classifier.png" alt="DistilBERT Architecture" width="800"/>

## Overview

This project implements two sentiment analysis tasks:

1. **SST-2 Sentiment Classification**: Binary sentiment classification on the Stanford Sentiment Treebank v2 dataset
2. **Comment Toxicity Detection**: Binary classification to detect toxic comments

The approach uses DistilBERT as a feature extractor, taking the `[CLS]` token embedding from the final hidden state and training a Logistic Regression classifier on top of these features.

## Features

- ✅ Pre-trained DistilBERT model (`distilbert-base-uncased`)
- ✅ Tokenization and text preprocessing
- ✅ Feature extraction using DistilBERT embeddings
- ✅ Hyperparameter tuning with GridSearchCV
- ✅ ROC-AUC evaluation metric
- ✅ Visualization of model performance (ROC curves)
- ✅ Support for GPU acceleration

## Installation

### Prerequisites

- Python 3.7+
- CUDA-capable GPU (optional, but recommended for faster training)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd distillbert
```

2. Install dependencies:
```bash
pip install transformers torch scikit-learn pandas numpy matplotlib
```

Or install using the requirements:
```bash
pip install -r requirements.txt
```

Note: If you have CUDA installed, PyTorch will automatically use GPU acceleration.

## Usage

### Running the Notebook

Open and run the Jupyter notebook:
```bash
jupyter notebook Sentiment_Analysis_BERT.ipynb
```

The notebook contains the complete implementation with the following workflow:

1. **Install Dependencies**: Install the `transformers` library
2. **Load Model**: Load pre-trained DistilBERT model and tokenizer
3. **Data Preprocessing**: Load and tokenize the dataset
4. **Feature Extraction**: Extract embeddings using DistilBERT
5. **Model Training**: Train Logistic Regression with hyperparameter tuning
6. **Evaluation**: Evaluate model performance using ROC-AUC

### Key Components

#### 1. Tokenization
```python
from transformers import DistilBertTokenizer

tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
tokenized_text = tokenizer(texts, return_tensors='pt', padding=True, truncation=True)
```

#### 2. Feature Extraction
```python
from transformers import DistilBertModel

model = DistilBertModel.from_pretrained('distilbert-base-uncased')
output = model(input_ids=tokenized_texts['input_ids'], 
               attention_mask=tokenized_texts['attention_mask'])
# Extract [CLS] token embedding (first token)
features = output.last_hidden_state[:, 0, :]
```

#### 3. Classification
```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

log_reg = LogisticRegression()
grid = GridSearchCV(log_reg, param_grid, scoring='roc_auc', cv=5)
grid.fit(train_features, train_labels)
```

## Datasets

### SST-2 Dataset
- **Source**: Stanford Sentiment Treebank v2
- **Task**: Binary sentiment classification (positive/negative)
- **Samples Used**: 2000 (subset of full dataset)
- **Download**: Automatically downloaded from GitHub in the notebook

### Comments Toxicity Dataset
- **Task**: Binary classification (toxic/non-toxic comments)
- **Feature**: `comment_text` - the comment content
- **Label**: `should_ban` - binary label indicating toxicity
- **Download**: Automatically downloaded from GitHub in the notebook

## Results

### SST-2 Sentiment Classification
- **Best Hyperparameters**:
  - C: 0.1
  - penalty: l2
  - solver: liblinear
  - max_iter: 100
- **Cross-Validation ROC-AUC**: 0.917
- **Test ROC-AUC**: 0.889

### Comment Toxicity Detection
- **Best Hyperparameters**:
  - C: 1
  - penalty: l2
  - solver: liblinear
  - max_iter: 100
- **Cross-Validation ROC-AUC**: 0.950
- **Test ROC-AUC**: 0.938

## Project Structure

```
distillbert/
├── README.md
└── Sentiment_Analysis_BERT.ipynb
```

## Dependencies

- `transformers` - Hugging Face Transformers library for DistilBERT
- `torch` - PyTorch for deep learning operations
- `scikit-learn` - Machine learning utilities (LogisticRegression, GridSearchCV, metrics)
- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `matplotlib` - Visualization

## How It Works

1. **Text Tokenization**: Input text is tokenized using DistilBERT's tokenizer, which splits text into subword tokens and adds special tokens (`[CLS]`, `[SEP]`).

2. **Embedding Extraction**: The tokenized text is passed through DistilBERT, which generates contextual embeddings for each token. The `[CLS]` token embedding (first token) captures the overall sentence representation.

3. **Classification**: The extracted `[CLS]` embeddings are used as features for a Logistic Regression classifier, which is trained to predict sentiment labels.

4. **Hyperparameter Tuning**: GridSearchCV is used to find optimal hyperparameters for the Logistic Regression model using cross-validation.

5. **Evaluation**: Model performance is evaluated using ROC-AUC score, which measures the model's ability to distinguish between positive and negative classes.

## Why DistilBERT?

DistilBERT is a distilled version of BERT that offers:
- **60% faster inference** compared to BERT
- **40% smaller model size** (66M parameters vs 110M)
- **97% of BERT's performance** on the GLUE benchmark

This makes it ideal for applications where speed and resource efficiency are important while maintaining competitive accuracy.

## References

- [DistilBERT Paper](https://arxiv.org/abs/1910.01108)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [DistilBERT Model Card](https://huggingface.co/distilbert-base-uncased)
- [Jay Alammar's Visual Guide to DistilBERT](https://jalammar.github.io/illustrated-distilbert/)

## License

This project is open source and available for educational purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

