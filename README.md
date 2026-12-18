# Tunisian Sentiment Analysis

Binary sentiment classification (positive / negative) of Tunisian dialect comments. A TF-IDF + logistic regression baseline is compared with a fine-tuned XLM-RoBERTa model. A FastAPI endpoint and a Streamlit page provide a demo.

## Scope
- Languages and scripts: Tunisian Arabic in Arabic script, and Tunisian Arabizi (Latin script with digits). French is not a target language.
- Task: binary classification. Metric: macro F1.

## Data
- TSAC (Medhaffar et al., WANLP 2017): about 17,000 Facebook comments labeled positive or negative. License: LGPL-3.0 (LICENSE file in the original repository). The raw files mix scripts: about 54% Latin, 43% Arabic, 2% mixed.
- TUNIZI (Fourati et al., AfricaNLP 2020): 3,000 YouTube comments in Arabizi, 1,500 per class. The repository has no license file, so check the terms before any reuse.
- The data is not included in this repository.

## Data preparation (src/prepare_data.py)
- Removed the "_x000D_" artifacts, shortened repeated characters (3 or more become 2), normalized whitespace.
- Dropped lines with fewer than 2 letters or digits.
- Dropped texts that appear with both labels (train 12, test 1, TUNIZI 6).
- Removed duplicates (case-insensitive) and 336 training rows that also appear in the test set.
- Validation set: 10% of the training data, stratified, seed 42.
- Final sizes: train 10,522, validation 1,170, TSAC test 3,160, TUNIZI 2,929.

## Models
- Baseline (src/baseline.py): word 1-2 grams and character 2-5 grams (TF-IDF) with logistic regression (C = 3, chosen on validation, balanced class weights).
- XLM-RoBERTa base (src/train_transformer.py): fine-tuned for 6 epochs, learning rate 2e-5, batch size 32, max length 128, seed 42, best epoch chosen on validation macro F1. Trained on a free cloud GPU (Colab and Kaggle).
- Training uses TSAC only. TUNIZI is used only as an out-of-domain test.

## Results (macro F1, single run)
- TSAC test (n = 3,160): baseline 0.9525, XLM-R 0.9341.
- TSAC test without near-duplicates of training texts (n = 2,895): baseline 0.9488, XLM-R 0.9291.
- TUNIZI, out of domain (n = 2,929): baseline 0.7277, XLM-R 0.7185.
- The simple baseline scores higher than XLM-R on all three sets. Both models lose about 21 to 23 points on TUNIZI, which is Arabizi only and was annotated by a different team.
- The 3-epoch XLM-R scored 0.9199 on TSAC test and 0.7047 on TUNIZI.
- Details: results/comparison.md and the JSON files in results/.

## Error analysis
- TSAC test: 208 errors (119 positive predicted as negative, 89 negative predicted as positive). 62 are 1 to 2 words long.
- TUNIZI: 817 errors (527 positive predicted as negative).
- Patterns seen in a manual reading of 25 sampled errors per set: very short comments, ambiguous intensifiers, affectionate or prayer phrases whose literal words sound negative, sarcasm, and some labels that look doubtful.

## Demo
- API: `uvicorn app.api:app --port 8000` (endpoint `POST /predict`, body `{"text": "..."}`).
- Dashboard: `streamlit run app\dashboard.py`.
- The demo runs the 3-epoch XLM-R model, not the 6-epoch model used for the reported results.

![Positive example](docs/demo_positive.png)
![Negative example](docs/demo_negative.png)

The demo also loads the TF-IDF baseline as a second opinion. It shows "Uncertain" when the XLM-R confidence is below 0.70 or when the two models disagree. The 0.70 threshold was fixed in advance and not tuned. Measured with the 3-epoch model (src/find_uncertain.py, single run): on TSAC test, 10.9% of comments are flagged, with accuracy 0.980 on the others and 0.431 on the flagged ones (0.920 overall). On TUNIZI, 30.1% are flagged, with accuracy 0.801 on the others and 0.485 on the flagged ones (0.706 overall). Known weak case: the word "mhleh", which the author considers positive, is not classified firmly and appears as uncertain, leaning negative.

![Failure case](docs/demo_failure.png)

## Reproduce
```
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
git clone https://github.com/fbougares/TSAC.git data/raw/TSAC
git clone https://github.com/chaymafourati/TUNIZI-Sentiment-Analysis-Tunisian-Arabizi-Dataset.git data/raw/TUNIZI
python src\prepare_data.py
python src\baseline.py
```
For XLM-R, run src/train_transformer.py on a GPU with the four CSV files from data/processed in the same folder, then copy the saved `model` folder to `models/transformer`. Finally run `python src\compare.py`. Model weights are not stored in this repository.

## Limitations
- One run per model, no confidence intervals.
- Some labels look noisy, and the test set still contains near-duplicates of training texts (see the no-near-duplicates result).
- Only positive and negative classes. No neutral class and no French.
- 49 TUNIZI texts also appear in TSAC (26 in train, 23 in test).
- The TUNIZI license is unclear.
- Experiment (src/augment_data.py): training with spelling-variant augmentation (3 epochs, single run) gave TSAC test 0.9149 and TUNIZI 0.7096, against 0.9199 and 0.7047 without augmentation. No clear gain. Robustness to spelling variants was not measured. The augmented model weights are not stored in this repository.


