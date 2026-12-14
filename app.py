
import os
import re
import gradio as gr
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

data_path = os.path.join(BASE_DIR, "plagiarism_dataset.csv")

df = pd.read_csv(data_path)

def normalize_text(text):

    text = str(text).lower()

    text = re.sub(r'[^a-z0-9\s]', ' ', text)

    text = re.sub(r'\s+', ' ', text)

    return text.strip()


df['clean_text'] = df['text'].apply(normalize_text)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words='english'
)

tfidf_matrix = vectorizer.fit_transform(
    df['clean_text']
)


def check_plagiarism(user_text, threshold):

    if not user_text or not user_text.strip():

        return "Please enter text.", pd.DataFrame()

    clean_text = normalize_text(user_text)

    query_vector = vectorizer.transform([clean_text])

    scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    )[0]

    output = []

    for idx, score in enumerate(scores):

        percentage = round(score * 100, 2)

        status = (
            "Potential Similarity"
            if percentage >= threshold
            else "Low Similarity"
        )

        output.append({

            "Document ID": df.iloc[idx]['document_id'],

            "Source": df.iloc[idx]['source'],

            "Similarity (%)": percentage,

            "Status": status

        })

    result_df = pd.DataFrame(output)

    result_df = result_df.sort_values(
        by='Similarity (%)',
        ascending=False
    )

    highest = result_df.iloc[0]

    summary = (
        f"Highest matching document: {highest['Document ID']}\n"
        f"Similarity: {highest['Similarity (%)']}%\n"
        f"Status: {highest['Status']}\n"
        "Manual review is required."
    )

    return summary, result_df


demo = gr.Interface(

    fn=check_plagiarism,

    inputs=[

        gr.Textbox(
            lines=8,
            label="Enter Document Text"
        ),

        gr.Slider(
            minimum=10,
            maximum=100,
            value=30,
            step=5,
            label="Similarity Threshold (%)"
        )

    ],

    outputs=[

        gr.Textbox(label="Analysis"),

        gr.Dataframe(label="Similarity Results")

    ],

    title="AI Plagiarism Detection System",

    description="NLP-based document similarity checker."

)

if __name__ == "__main__":

    demo.launch()
