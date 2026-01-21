"""
Quick examples of using the LFM2.5 model with transformers.

Shows both the easy way (pipeline) and the manual way (direct loading).
"""

# Method 1: Use a pipeline as a high-level helper
from transformers import pipeline

def use_pipeline():
    """Easy way - just use the pipeline."""
    print("=" * 60)
    print("Method 1: Pipeline (Easy)")
    print("=" * 60)
    
    pipe = pipeline("text-generation", model="LiquidAI/LFM2.5-1.2B-Instruct")
    messages = [
        {"role": "user", "content": "Who are you?"},
    ]
    result = pipe(messages)
    print(result)
    print()


# Method 2: Load model directly for more control
from transformers import AutoTokenizer, AutoModelForCausalLM

def use_direct_model():
    """Manual way - more control but more code."""
    print("=" * 60)
    print("Method 2: Direct Loading (Manual)")
    print("=" * 60)
    
    tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM2.5-1.2B-Instruct")
    model = AutoModelForCausalLM.from_pretrained("LiquidAI/LFM2.5-1.2B-Instruct")
    
    messages = [
        {"role": "user", "content": "Who are you?"},
    ]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    
    outputs = model.generate(**inputs, max_new_tokens=40)
    decoded_output = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])
    print(decoded_output)
    print()


if __name__ == "__main__":
    # Run both methods
    use_pipeline()
    use_direct_model()
