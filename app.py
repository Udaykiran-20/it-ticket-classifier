"""Gradio web app: type an IT support ticket and see the predicted category and priority.
Run order: python generate_data.py -> python clean_data.py -> python train_model.py -> python app.py"""
import re
import sqlite3
import joblib
import gradio as gr

# Same cleaning as clean_data.py (negations like "not" and "unable" are kept on purpose)
STOP = {"a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of",
        "with", "from", "by", "as", "is", "are", "was", "were", "be", "been", "am",
        "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "its", "they",
        "them", "their", "this", "that", "these", "those", "there", "here", "when",
        "where", "why", "how", "what", "which", "who", "will", "would", "can", "could",
        "should", "do", "does", "did", "have", "has", "had", "so", "than", "too",
        "very", "just", "also", "into", "out", "up", "down", "over", "after", "before",
        "again", "every", "some", "any", "all", "few", "more", "most", "other", "such",
        "only", "own", "same", "then", "once", "now", "even", "since", "while", "about"}

def clean_text(t):
    t = re.sub(r"[^a-z\s]", " ", t.lower())
    return " ".join(w for w in t.split() if w not in STOP and len(w) > 1)

bundle = joblib.load("outputs/ticket_model.joblib")
tfidf, cat_model, pri_model = bundle["tfidf"], bundle["category_model"], bundle["priority_model"]

conn = sqlite3.connect("outputs/ticket_log.db", check_same_thread=False)
conn.execute("""CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    text TEXT, category TEXT, priority TEXT, confidence REAL)""")
conn.commit()

def predict(ticket_text):
    if not ticket_text or not ticket_text.strip():
        return {}, {}
    X = tfidf.transform([clean_text(ticket_text)])
    cat_probs = dict(zip(cat_model.classes_, cat_model.predict_proba(X)[0]))
    pri_probs = dict(zip(pri_model.classes_, pri_model.predict_proba(X)[0]))
    cat, pri = max(cat_probs, key=cat_probs.get), max(pri_probs, key=pri_probs.get)
    conn.execute("INSERT INTO tickets (text, category, priority, confidence) VALUES (?,?,?,?)",
                 (ticket_text, cat, pri, float(cat_probs[cat])))
    conn.commit()
    return cat_probs, pri_probs

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=3, label="Describe your IT issue"),
    outputs=[gr.Label(label="Predicted Category", num_top_classes=3),
             gr.Label(label="Predicted Priority", num_top_classes=4)],
    examples=["urgent my laptop screen is black and client meeting in 10 minutes",
              "i forgot my sap password please reset when possible",
              "received a suspicious phishing email asking for my password",
              "vpn is not working in the 3rd floor, entire team affected"],
    title="IT Support Ticket Classifier",
    description="Type a support ticket. The model predicts its category and priority.",
    flagging_mode="never")

if __name__ == "__main__":
    demo.launch()
