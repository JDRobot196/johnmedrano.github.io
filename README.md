# John Medrano — Machine Learning Projects

Python, LLMs, computer vision and forecasting. Four complete projects, each built end to end: data preparation, model comparison, evaluation on data the model never saw, and a written result.

**Live project pages:** https://jdrobot196.github.io/johnmedrano.github.io/

---

## 1. Medical Assistant (retrieval-augmented question answering)

**Tools:** Python, LangChain, ChromaDB, SentenceTransformers, Mistral-7B

A question-answering assistant that answers from a medical reference book instead of from the model's memory, so every answer can be traced to a page.

- Split a 4,114-page reference book into 18,020 searchable text pieces.
- Stored the pieces in ChromaDB and used a local Mistral-7B model that must answer from the fetched text only.
- Tested 5 retrieval settings, from 2 to 6 pieces per answer, and scored source support and relevance with a second AI model on 5 clinical questions.

**Points of interest:** grounding, prompt control, LLM-as-a-judge evaluation, local model limits.

---

## 2. HelmNet (safety helmet detection)

**Tools:** Python, TensorFlow/Keras, VGG-16, transfer learning, augmentation

A tool that flags workers who are not wearing a safety helmet.

- 4,125 photos at 200x200: 3,161 with a helmet and 964 without.
- Compared 4 models: a simple CNN and three VGG-16 versions, one trained on altered copies of the training photos.
- Test result on 619 unseen photos: **91% accuracy**, 94% of helmeted workers found, **83% of workers without a helmet found**.

**Points of interest:** class imbalance, augmentation, early stopping, honest model selection.

---

## 3. ReneWind (wind turbine failure prediction)

**Tools:** Python, TensorFlow/Keras, class weights, dropout

A model that predicts turbine failure from sensor readings, where failures are rare and the cost of a miss is high.

- 40 sensor features: 20,000 training records and 5,000 test records.
- Compared 6 neural networks, gave extra weight to the rare failure class, and added dropout to reduce memorising.
- Test result: **88% of real failures found**, **98% of all answers correct**.

**Points of interest:** imbalanced classification, recall over accuracy, model comparison.

---

## 4. SuperKart (sales forecasting)

**Tools:** Python, scikit-learn, XGBoost, Random Forest, joblib

A model that predicts total sales for a product in a store, for planning stock and promotions.

- 8,763 product-store records, with added inputs such as store age and product category.
- Compared Random Forest and XGBoost, then tuned both.
- Tuned XGBoost: **R² 0.932**, RMSE 277.8, MAE 111.2.
- Saved with joblib and scored a batch file for repeatable use.

**Points of interest:** feature engineering, tuning, batch scoring.

---

## Notes

- Each project notebook runs in Google Colab. Data files are not stored in this repository.
- The medical project uses a licensed reference book. The book is not shared here, and the notebook expects the book to be supplied by the person running it.
