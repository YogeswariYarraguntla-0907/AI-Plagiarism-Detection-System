
# AI Plagiarism Detection System

## Project Overview

An NLP-based application that identifies similar or duplicated
text across multiple documents using TF-IDF and Cosine Similarity.

## Technologies Used

- Python
- Natural Language Processing
- Scikit-learn
- TF-IDF Vectorization
- N-gram Features
- Cosine Similarity
- Pandas
- Gradio

## Dataset

A sample document dataset containing original,
similar and unrelated text documents.

## Project Workflow

1. Dataset creation
2. Text normalization
3. N-gram feature extraction
4. TF-IDF vectorization
5. Cosine similarity calculation
6. Similarity thresholding
7. Report generation
8. Gradio application

## Features

- Text input and comparison
- Similarity percentage calculation
- Potential similarity detection
- Multiple document comparison
- CSV report generation
- Interactive web application

## How to Run

Install dependencies:

pip install -r requirements.txt

Run application:

python app.py

## Limitations

- Lexical similarity may not detect all paraphrased content.
- Similarity does not prove plagiarism.
- Results depend on the available document collection.
- Manual review is required before making plagiarism decisions.

## Conclusion

This project demonstrates NLP-based text similarity
detection using TF-IDF, N-gram features and Cosine Similarity.
