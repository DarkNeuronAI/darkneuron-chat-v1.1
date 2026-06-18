# Step 1: Imports
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, pipeline
from datasets import load_dataset, Dataset
import os

# Step 2: Load base model and tokenizer
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Fix padding issue
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

# Step 3A: Load Persona-Chat dataset (first 1500 conversations)
persona_dataset = load_dataset("Cynaptics/persona-chat", split="train[:1500]")

# Step 3B: Load Bot-Dialog dataset (~1500 samples, single 'text' column)
bot_dataset = load_dataset("rizalHidayat/bot-dialog", split="train")

# Step 4A: Extract and clean Persona-Chat data
persona_texts = []
for conv in persona_dataset:
    dialogue = conv['dialogue']
    for i in range(len(dialogue) - 1):
        user_text = dialogue[i]
        bot_text = dialogue[i + 1]
        bot_text = bot_text.replace("Persona B :", "").replace("Persona B:", "").strip()
        persona_texts.append(f"User: {user_text}\nBot (answer clearly and briefly): {bot_text}")

persona_texts = persona_texts[:500]  # safe subset for Colab

# Step 4B: Use Bot-Dialog dataset directly (it already has combined chat text)
bot_texts = [row["text"].strip() for row in bot_dataset]

# Combine both datasets
combined_texts = persona_texts + bot_texts
dataset_combined = Dataset.from_dict({"text": combined_texts})

# Step 5: Tokenization
def tokenize(batch):
    tokens = tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = dataset_combined.map(tokenize, batched=True)

# Step 6: Disable WandB logging
os.environ["WANDB_DISABLED"] = "true"

# Step 7: Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,
    num_train_epochs=5,
    logging_dir="./logs",
    logging_steps=10,
    save_strategy="no"
)

# Step 8: Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

# Step 9: Train
trainer.train()

# Step 10: Save fine-tuned model
trainer.save_model("./fine_tuned_model")
tokenizer.save_pretrained("./fine_tuned_model")

# Step 11: Test chatbot
generator = pipeline("text-generation", model="./fine_tuned_model", tokenizer=tokenizer)

prompt = "User: Hello, do you know me?\nBot (answer clearly and briefly):"
result = generator(
    prompt,
    max_length=50,
    do_sample=False,
    temperature=0.0,
    repetition_penalty=1.2,
    num_return_sequences=1
)

print(result[0]["generated_text"])
