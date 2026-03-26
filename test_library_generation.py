#!/usr/bin/env python3
"""
Quick test - Generate a few prayers to verify everything works
Run this BEFORE the full library generation
"""

import torch
import sys
from pathlib import Path

HF_MODEL_ID = "merileijona/mechanicus-prayer-gpt2"
MODEL_DIR = Path("mechanicus-prayer-gpt2")
MODEL_SOURCE = str(MODEL_DIR) if MODEL_DIR.exists() else HF_MODEL_ID

from transformers import AutoTokenizer, AutoModelForCausalLM

print("=" * 70)
print("QUICK TEST - Prayer Generation")
print("=" * 70)

# Load model
print(f"\n Loading model from: {MODEL_SOURCE}")
try:
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_SOURCE,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(MODEL_SOURCE)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    print(f"✅ Model loaded on {device}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

# Test cases
test_cases = [
    ("plasma reactor", "activation"),
    ("cogitator", "blessing"),
    ("bolter", "maintenance"),
]

print(f"\n🔧 Generating {len(test_cases)} test prayers...")
print("=" * 70)

for component, operation in test_cases:
    print(f"\n[{component.upper()} - {operation.upper()}]")
    
    # Create prompt
    prompt = f"<|user|>Prayer for {operation} of the {component}.<|end|>\n<|assistant|>"
    
    # Generate
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=torch.ones_like(inputs["input_ids"]),
            max_new_tokens=256,
            temperature=0.65,
            top_k=30,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    
    # Decode
    text = tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    # Extract prayer
    if "<|assistant|>" in text:
        prayer = text.split("<|assistant|>", 1)[1]
        if "<|end|>" in prayer:
            prayer = prayer.split("<|end|>")[0]
        prayer = prayer.strip()
    
    # Display
    print("\nPrayer:")
    for line in prayer.split('\n'):
        print(f"  {line}")
    print()

print("=" * 70)
print("✅ Test complete!")
print("\nIf all prayers look good, run:")
print("  python generate_prayer_library.py")
print("\nEstimated time for full library:")
print("  - CPU: ~3-4 hours")
print("  - GPU: ~1 hour")