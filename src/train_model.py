from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

# Load dataset
dataset = load_dataset(
    "csv", data_files={"train": "../data/training_data.csv"})


# Tokenize text
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")


def tokenize_batch(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=64,
    )


tokenized = dataset["train"].map(tokenize_batch, batched=True)


# Encode labels
label2id = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

id2label = {v: k for k, v in label2id.items()}


def encode_labels(batch):
    batch["labels"] = [label2id[x] for x in batch["label_text"]]
    return batch


tokenized = tokenized.map(encode_labels, batched=True)
tokenized = tokenized.remove_columns(["text", "label_text"])


# Train model
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=3,
    id2label=id2label,
    label2id=label2id
)

training_args = TrainingArguments(
    output_dir="../models/distilbert-sentiment",
    per_device_train_batch_size=8,
    num_train_epochs=3,
    logging_steps=10,
    save_strategy="no",
    learning_rate=5e-5
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
)

trainer.train()

trainer.save_model("../models/distilbert-sentiment")


# Print
print("Training complete.")
