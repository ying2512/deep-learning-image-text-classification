# Deep Learning for Image & Text Classification

Two deep learning projects built with TensorFlow/Keras: a CNN that classifies handwritten letters, and recurrent neural networks that predict sentiment from English and Malay pizza reviews. Both start with checking and cleaning the data before any modelling.

> Coursework project: ST1504 Deep Learning (CA1), Diploma in Applied AI & Analytics, Singapore Polytechnic. Individual work.

## Part A: CNN for handwritten letter classification

**Notebook:** `PartA_CNN_EMNIST_Letters.ipynb`
**Data:** EMNIST Letters, 88,799 greyscale 28×28 images of letters A–Z

**Data checks and preparation**
- Removed invalid label rows and checked shape, label range and missing values
- Confirmed the 26 classes are balanced (about 3,400 images each), so no reweighting was needed
- Found that EMNIST stores images transposed and corrected this during preprocessing
- Split into training, validation and test sets

**Modelling**
- **Baseline CNN:** 2 convolution blocks
- **Improved CNN:** 3 convolution blocks (32 → 64 → 128 filters), batch normalisation and data augmentation (small rotations, shifts and zoom)
- **Ablation test:** trained the improved model with and without augmentation to confirm augmentation actually helped

| Model | Test accuracy |
|---|---:|
| Baseline CNN | 92.9% |
| Improved CNN (no augmentation) | 94.7% |
| Improved CNN (with augmentation) | **95.2%** |

![CNN results](cnn_results.png)

Error analysis with a confusion matrix showed that most remaining mistakes are between letters with similar handwritten shapes.

## Part B: RNNs for pizza review sentiment

**Notebook:** `PartB_RNN_Pizza_Reviews.ipynb`
**Data:** pizza reviews with a score from 0 to 10, mostly in English (~55%) and Malay (~44%)

**Data checks and preparation**
- Removed rows with invalid scores, leaving 879 usable reviews
- Kept both English and Malay reviews, because dropping Malay would lose 44% of an already small dataset; removed the few reviews in other languages
- Expanded the training data by splitting multi-sentence reviews and swapping in synonyms, then removed duplicates created by the augmentation

![Review scores by language](review_scores_by_language.png)

**Modelling**
- **Model 1:** LSTM classifier (Negative / Neutral / Positive)
- **Model 2:** Bidirectional LSTM regressor (predicts the 0–10 score)
- **Model 3:** stacked GRU classifier with dropout and batch normalisation

The simpler LSTM (Model 1) performed best, with **89.9% accuracy** and a **weighted F1-score of 0.899**, slightly ahead of the more complex GRU.

![Classifier comparison](rnn_results.png)

## How to run

1. Install the requirements: `pip install tensorflow pandas numpy scikit-learn matplotlib seaborn jupyter`
2. Put the data files in the same folder as the notebooks:
   - `emnist-letters.csv`: the public [EMNIST Letters](https://www.nist.gov/itl/products-and-services/emnist-dataset) dataset in CSV form (about 200MB, so not included here)
   - `Pizza reviews.csv`: provided by Singapore Polytechnic for coursework and not included here
3. Open each notebook and run all cells from top to bottom.

## Tools

Python, TensorFlow/Keras, pandas, NumPy, scikit-learn, Matplotlib, Seaborn
