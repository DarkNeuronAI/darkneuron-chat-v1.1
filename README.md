# ✨Chat - Fine-tuned LLM Model (v1.1)
**DarkNeuron-Chat v1.1** is a chatbot designed for basic, friendly conversations. It provides clear and concise responses and is suitable for general use.

---

## 👍Model Overview
- **Model type:** GPT-based causal language model  
- **Purpose:** Basic conversational chatbot  
- **Training data:** Fine-tuned on [Persona-Chat](https://huggingface.co/datasets/Cynaptics/persona-chat) and [Bot-Dialog](https://huggingface.co/datasets/rizalHidayat/bot-dialog) datasets  
- **Intended audience:** General users, students, hobbyists, and researchers interested in chatbot interactions  

---

## 🌟Installation
Install the latest version of Transformers:

```bash
!pip install --upgrade transformers
```

--- 

## 👽Example Usage
```python
# Step 1: Imports
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Step 2: Set path to your fine-tuned model
model_path = "./fine_tuned_model"  # Or "/content/drive/MyDrive/fine_tuned_model" if on Google Drive

# Step 3: Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

# Fix padding token
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

# Step 4: Create text-generation pipeline
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Step 5: Define a simple chat function
def chat(user_input, max_length=50):
    """
    Simple function to interact with the fine-tuned chatbot.
    """
    prompt = f"User: {user_input}\nBot (answer clearly and briefly):"
    result = generator(
        prompt,
        max_length=max_length,
        do_sample=False,       # deterministic output
        temperature=0.0,       # reduce randomness
        repetition_penalty=1.2,
        num_return_sequences=1
    )
    # Extract bot response after 'Bot:'
    generated_text = result[0]["generated_text"]
    # Optional: remove the user part from output
    bot_response = generated_text.split("Bot (answer clearly and briefly):")[-1].strip()
    return bot_response

# Step 6: Test the chat function
print(chat("Hii!"))
```

# Developed With ❤️ By DarkNeuronAI
