# Customer Support Intent Classification
## 📌 Project Overview

This project is an end-to-end NLP text classification workflow designed to automatically analyze and route incoming customer support tickets by their specific intent. It simulates a real-world chatbot decision engine capable of routing tickets to automated responses or escalating them to human agents.

## ✨ Key Features

Data Pipeline: Loads the Bitext Customer Support dataset from Hugging Face and processes unstructured text using a custom cleaning pipeline and TF-IDF feature extraction.


Model Benchmarking: Compares a classical TF-IDF combined with Logistic Regression baseline against a deep learning LSTM neural network.


Adversarial Stress Testing: Evaluates the models against custom edge-case sentences containing sarcasm, double negatives, and mixed emotions to test robustness.


Zero-Shot Classification: Integrates a pre-trained Hugging Face Transformer (facebook/bart-large-mnli) to benchmark against a multi-billion parameter model.

## 🏗️ Project Architecture & Workflow

Phase 1: Data Preparation

Standardizes text to remove noise, typos, and punctuation to improve training speed and accuracy.

Successfully encodes 27 distinct customer intent categories.

Phase 2: Model Comparison

The Logistic Regression model achieved over 99% accuracy in under four seconds, outperforming the LSTM in both speed and accuracy for standard structured text.

Phase 3: Real-World Testing & Benchmarking

Stress testing revealed that while the lightweight keyword-based model handled standard requests well, the pre-trained Hugging Face Transformer was significantly superior at understanding messy human nuances and underlying frustration.

## Tech Stack

Data Processing: Python, Pandas 


Machine Learning: Scikit-learn (TF-IDF, Logistic Regression) 


Deep Learning: TensorFlow / Keras (LSTM) 


State-of-the-Art NLP: Hugging Face datasets & transformers (bart-large-mnli)
