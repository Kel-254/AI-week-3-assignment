# =============================================
# Task 3: NLP with spaCy
# Dataset: Amazon-style User Reviews
# Goal:
#   - Named Entity Recognition (NER)
#   - Sentiment Analysis (rule-based)
#   - CSV Import/Export + Visualization
# =============================================

import os
import pandas as pd
import spacy
from textblob import TextBlob
import matplotlib.pyplot as plt

# ----------------------------
# 1. Load spaCy model
# ----------------------------
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    os.system("python -m spacy download en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# ----------------------------
# 2. Load / create dataset
# ----------------------------
os.makedirs("data", exist_ok=True)
csv_path = os.path.join("data", "amazon_reviews.csv")

if not os.path.exists(csv_path):
    sample_reviews = [
        "I absolutely love the new Apple iPhone 15! The camera quality is amazing.",
        "The Samsung Galaxy Watch battery life is disappointing.",
        "Sony headphones are super comfortable and sound fantastic.",
        "The Lenovo laptop overheats quickly. Not recommended.",
        "Amazon Echo has great sound but sometimes doesn’t respond to voice commands.",
        "I hate how slow this Dell Inspiron laptop is.",
        "The Bose speakers provide crystal clear audio quality.",
        "Google Pixel 8 is the best Android phone I've ever used.",
        "The HP printer stopped working after a week.",
        "Fitbit tracker helps me stay active every day!"
    ]
    pd.DataFrame({"review": sample_reviews}).to_csv(csv_path, index=False)
    print(f"✅ Created sample dataset at {csv_path}")

df = pd.read_csv(csv_path)

# ----------------------------
# 3. NER Extraction + Sentiment Analysis
# ----------------------------
print("Processing reviews...")

results = []
for review in df["review"]:
    doc = nlp(review)

    # Extract entities related to products or organizations
    entities = [(ent.text, ent.label_) for ent in doc.ents if ent.label_ in ["PRODUCT", "ORG"]]
    entity_texts = [ent[0] for ent in entities]

    # Rule-based sentiment with TextBlob
    sentiment_score = TextBlob(review).sentiment.polarity
    sentiment_label = (
        "Positive" if sentiment_score > 0.1 else
        "Negative" if sentiment_score < -0.1 else
        "Neutral"
    )

    results.append({
        "review": review,
        "entities": ", ".join(entity_texts) if entity_texts else "None",
        "sentiment_score": round(sentiment_score, 3),
        "sentiment_label": sentiment_label
    })

# Convert results to DataFrame
results_df = pd.DataFrame(results)

# ----------------------------
# 4. Save results
# ----------------------------
os.makedirs("output", exist_ok=True)
output_csv = os.path.join("output", "nlp_results.csv")
results_df.to_csv(output_csv, index=False)
print(f"✅ Results saved to: {output_csv}")

# ----------------------------
# 5. Display summary
# ----------------------------
print("\n=== Sample Output ===")
print(results_df.head(5))
print("\nSentiment distribution:")
print(results_df["sentiment_label"].value_counts())

# ----------------------------
# 6. Visualization
# ----------------------------
plt.figure(figsize=(6, 4))
results_df["sentiment_label"].value_counts().plot(kind="bar", color=["green", "red", "gray"])
plt.title("Sentiment Distribution of Amazon Reviews")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.tight_layout()

output_plot = os.path.join("output", "sentiment_distribution.png")
plt.savefig(output_plot)
plt.show()
print(f"✅ Sentiment plot saved to: {output_plot}")
