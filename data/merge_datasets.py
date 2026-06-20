"""
Merges the English UCI SMS Spam Collection dataset and the Bangla seed
dataset into a single clean CSV: data/combined.csv with columns
[text, label] where label is 0 (ham) or 1 (spam).
"""
import pandas as pd

# --- English dataset ---
en = pd.read_csv("spam_en_raw.csv", encoding="latin-1")
en = en[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
en = en.dropna(subset=["text"])
en["lang"] = "en"

# --- Bangla seed dataset ---
bn = pd.read_csv("bangla_seed.csv")
bn = bn.dropna(subset=["text"])
bn["lang"] = "bn"

combined = pd.concat([en, bn], ignore_index=True)
combined["label"] = combined["label"].str.strip().str.lower()
combined = combined[combined["label"].isin(["spam", "ham"])]
combined["label_id"] = (combined["label"] == "spam").astype(int)

# Drop exact duplicate texts
combined = combined.drop_duplicates(subset=["text"]).reset_index(drop=True)

combined.to_csv("combined.csv", index=False)

print("Total rows:", len(combined))
print(combined["label"].value_counts())
print(combined["lang"].value_counts())
