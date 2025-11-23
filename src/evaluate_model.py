import csv
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

model_path = "../models/distilbert-sentiment"
test_path = "../data/test_data.csv"

label2id = {"negative": 0, "neutral": 1, "positive": 2}
id2label = {v: k for k, v in label2id.items()}

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(model_path)


def predict_label(text):
    inputs = tokenizer(text, return_tensors="pt",
                       truncation=True, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    pred_id = logits.argmax(dim=1).item()
    return id2label[pred_id]


correct = 0
total = 0
GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"

with open(test_path, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        text = row["text"]
        expected = row["label_text"]
        predicted = predict_label(text)

        print(f"Text: {text}")
        print(f"Expected:  {expected}")
        if predicted == expected:
            print(f"{GREEN}Predicted: {predicted}{RESET}")
        else:
            print(f"{RED}Predicted: {predicted}{RESET}")
        print("-" * 40)

        total += 1
        if predicted == expected:
            correct += 1

accuracy = correct / total if total > 0 else 0.0
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
