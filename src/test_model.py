from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

model_path = "../models/distilbert-sentiment"

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(model_path)

id2label = {
    0: "negative",
    1: "neutral",
    2: "positive"
}


def predict(text):
    inputs = tokenizer(text, return_tensors="pt",
                       truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predicted_class_id = logits.argmax(dim=1).item()
    return id2label[predicted_class_id]


while True:
    text = input("Enter text (or 'quit'): ")
    if text.lower() == "quit":
        break

    pred_id = predict(text)
    print("Predicted label ID:", pred_id)
