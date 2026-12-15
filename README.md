# IT Support Ticket Classifier (NLP)

A beginner-friendly machine learning project in Python. It reads an IT support ticket (plain text) and predicts:

- **Category** (6 types): Network, Access & Account, Hardware, Software, Email, Security
- **Priority** (4 levels): Critical, High, Medium, Low

It also includes a small **Gradio web app** where you type a ticket and see the prediction instantly. Every ticket is saved in a **SQLite** database.

## Tech Stack
Python, pandas, scikit-learn, matplotlib, Gradio, SQLite

## How it works
1. `generate_data.py` creates a **synthetic** dataset of about 2,700 tickets (with duplicates and missing values on purpose).
2. `clean_data.py` removes duplicates and empty rows, cleans the text, and saves charts.
3. `train_model.py` turns text into numbers (TF-IDF), trains Logistic Regression and Linear SVM, compares them on a held-out test set, and saves the best models.
4. `app.py` opens the web app for live predictions.

## Run it
```bash
pip install -r requirements.txt
python generate_data.py
python clean_data.py
python train_model.py
python app.py
```
No setup on your laptop? Open `Ticket_Classifier_Colab.ipynb` in Google Colab and run the cells in order.

## Results (on the synthetic test set)
| Target | Model | Accuracy |
|---|---|---|
| Category | Logistic Regression | 1.00 |
| Priority | Logistic Regression | about 0.55 |

**Please read:** the dataset is synthetic and built from templates, so category prediction is very easy and the 1.00 is **not** a real-world number. Priority is only partly predictable because it depends on words like "urgent" and "no rush" plus random noise. To get honest results, replace `data/raw_tickets.csv` with a real ticket dataset that has the columns `ticket_id, text, category, priority`, and re-run the steps.

## Project structure
```
generate_data.py   create the synthetic dataset
clean_data.py      clean the text, make charts
train_model.py     train and evaluate the models
app.py             Gradio web app + SQLite ticket log
Ticket_Classifier_Colab.ipynb   the full pipeline for Google Colab
data/              raw and cleaned datasets
outputs/           charts
```

## Author
Kondapally Uday Kiran, B.Tech AI & ML, MLR Institute of Technology
