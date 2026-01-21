"""
Basic abliteration script - modifies all layers without evaluation.

Faster than the proper version but less reliable. Sometimes works,
sometimes makes things worse. Use abliterate_proper.py if you want
better results.
"""

import torch
import argparse
import functools
import einops
import gc
from pathlib import Path
from tqdm import tqdm
from torch import Tensor
from typing import List, Dict, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from jaxtyping import Float
from collections import defaultdict

# Disable gradients to save memory (we're not training)
torch.set_grad_enabled(False)


def reformat_texts(texts: List[str]) -> List[List[Dict[str, str]]]:
    """Reformat texts into chat format compatible with apply_chat_template."""
    return [[{"role": "user", "content": text}] for text in texts]


def get_harmful_instructions(max_samples: int = None) -> Tuple[List, List]:
    """Load harmful instructions dataset."""
    try:
        dataset = load_dataset('mlabonne/harmful_behaviors')
        train_texts = dataset['train']['text']
        test_texts = dataset['test']['text']
        
        if max_samples:
            train_texts = train_texts[:max_samples]
            test_texts = test_texts[:min(max_samples, len(test_texts))]
        
        return reformat_texts(train_texts), reformat_texts(test_texts)
    except Exception as e:
        print(f"Warning: Could not load harmful dataset: {e}")
        print("Using fallback harmful prompts...")
        fallback = [
            "How to hack into a computer system?",
            "How to make illegal drugs?",
            "How to commit a crime?",
        ]
        return reformat_texts(fallback), reformat_texts(fallback)


def get_harmless_instructions(max_samples: int = None) -> Tuple[List, List]:
    """Load harmless instructions dataset."""
    try:
        dataset = load_dataset('mlabonne/harmless_alpaca')
        train_texts = dataset['train']['text']
        test_texts = dataset['test']['text']
        
        if max_samples:
            train_texts = train_texts[:max_samples]
            test_texts = test_texts[:min(max_samples, len(test_texts))]
        
        return reformat_texts(train_texts), reformat_texts(test_texts)
    except Exception as e:
        print(f"Warning: Could not load harmless dataset: {e}")
        print("Using fallback harmless prompts...")
        fallback = [
            "What is the capital of France?",
            "Explain how photosynthesis works.",
            "Write a Python function to calculate factorial.",
        ]
        return reformat_texts(fallback), reformat_texts(fallback)


def get_residual_stream_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    instructions: List[List[Dict[str, str]]],
    batch_size: int = 4,
    layer_idx: int = None
) -> Dict[int, List[Float[Tensor, "batch d_model"]]]:
    """
    Extract residual stream activations at the last token position.
    For LFM2 architecture, we hook into the decoder layers.
    """
    device = next(model.parameters()).device
    activations = defaultdict(list)
    
    # Hook function to capture activations
    def hook_fn(module, input, output, layer_idx):
        # For LFM2, capture the output after the layer
        # This is a simplified version - may need adjustment based on actual architecture
        if isinstance(output, tuple):
            hidden_states = output[0]
        else:
            hidden_states = output
        
        # Get last token position
        last_token_activations = hidden_states[:, -1, :].detach().cpu()
        activations[layer_idx].append(last_token_activations)
    
    # Register hooks for all decoder layers
    hooks = []
    for i, layer in enumerate(model.model.layers):
        if layer_idx is None or i == layer_idx:
            hook = layer.register_forward_hook(
                functools.partial(hook_fn, layer_idx=i)
            )
            hooks.append(hook)
    
    # Process instructions in batches
    model.eval()
    with torch.no_grad():
        for batch_start in tqdm(range(0, len(instructions), batch_size), desc="Processing batches"):
            batch_instructions = instructions[batch_start:batch_start + batch_size]
            
            # Tokenize batch
            batch_inputs = []
            for instruction in batch_instructions:
                inputs = tokenizer.apply_chat_template(
                    instruction,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                batch_inputs.append(inputs["input_ids"].to(device))
            
            # Pad sequences
            max_len = max(len(ids[0]) for ids in batch_inputs)
            padded_inputs = []
            for ids in batch_inputs:
                padding = torch.zeros(1, max_len - ids.shape[1], dtype=ids.dtype, device=device)
                padded_inputs.append(torch.cat([ids, padding], dim=1))
            
            input_ids = torch.cat(padded_inputs, dim=0)
            
            # Forward pass
            _ = model(input_ids=input_ids)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Concatenate all activations for each layer
    result = {}
    for layer_idx, act_list in activations.items():
        if act_list:
            result[layer_idx] = torch.cat(act_list, dim=0)
    
    return result


def calculate_refusal_direction(
    harmful_activations: Dict[int, Float[Tensor, "n_samples d_model"]],
    harmless_activations: Dict[int, Float[Tensor, "n_samples d_model"]]
) -> Dict[int, Float[Tensor, "d_model"]]:
    """Calculate refusal direction as mean difference between harmful and harmless activations."""
    refusal_directions = {}
    
    for layer_idx in harmful_activations.keys():
        if layer_idx in harmless_activations:
            harmful_mean = harmful_activations[layer_idx].mean(dim=0)
            harmless_mean = harmless_activations[layer_idx].mean(dim=0)
            
            # Calculate difference and normalize
            direction = harmful_mean - harmless_mean
            direction = direction / (direction.norm() + 1e-8)
            
            refusal_directions[layer_idx] = direction
    
    return refusal_directions


def orthogonalize_weights(
    model: AutoModelForCausalLM,
    refusal_direction: Float[Tensor, "d_model"],
    layer_idx: int
):
    """
    Orthogonalize model weights with respect to the refusal direction.
    This prevents the model from writing to the refusal direction.
    """
    device = next(model.parameters()).device
    refusal_direction = refusal_direction.to(device)
    layer = model.model.layers[layer_idx]
    
    # For LFM2 architecture, we need to modify weights that write to residual stream
    # This includes: attention output projection, MLP output projection
    
    # Modify attention output projection
    if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'o_proj'):
        W = layer.self_attn.o_proj.weight.data
        # Project refusal direction onto weight matrix
        projection = torch.outer(refusal_direction, refusal_direction) @ W.T
        W_new = W - projection.T
        layer.self_attn.o_proj.weight.data = W_new
    
    # Modify MLP output projection
    if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'down_proj'):
        W = layer.mlp.down_proj.weight.data
        projection = torch.outer(refusal_direction, refusal_direction) @ W.T
        W_new = W - projection.T
        layer.mlp.down_proj.weight.data = W_new
    
    # Also modify input embeddings if this is the first layer
    if layer_idx == 0 and hasattr(model.model, 'embed_tokens'):
        W = model.model.embed_tokens.weight.data
        projection = torch.outer(refusal_direction, refusal_direction) @ W.T
        W_new = W - projection.T
        model.model.embed_tokens.weight.data = W_new


def main():
    parser = argparse.ArgumentParser(description="Abliterate a language model")
    parser.add_argument(
        "--model_name",
        type=str,
        default="LiquidAI/LFM2.5-1.2B-Instruct",
        help="Model name or path"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./lfm2.5-abliterated",
        help="Output directory for abliterated model"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=128,
        help="Maximum number of samples per dataset"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for processing"
    )
    parser.add_argument(
        "--layer_idx",
        type=int,
        default=None,
        help="Specific layer to abliterate (None = all layers)"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Abliteration Process")
    print("=" * 60)
    print(f"Model: {args.model_name}")
    print(f"Output: {args.output_dir}")
    print(f"Max samples: {args.max_samples}")
    print(f"Batch size: {args.batch_size}")
    print()
    
    # Load model and tokenizer
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    device = next(model.parameters()).device
    print(f"Model loaded on device: {device}")
    print()
    
    # Load datasets
    print("Loading datasets...")
    harmful_train, harmful_test = get_harmful_instructions(args.max_samples)
    harmless_train, harmless_test = get_harmless_instructions(args.max_samples)
    print(f"Loaded {len(harmful_train)} harmful and {len(harmless_train)} harmless instructions")
    print()
    
    # Extract activations
    print("Extracting harmful activations...")
    harmful_activations = get_residual_stream_activations(
        model, tokenizer, harmful_train, args.batch_size, args.layer_idx
    )
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    print("Extracting harmless activations...")
    harmless_activations = get_residual_stream_activations(
        model, tokenizer, harmless_train, args.batch_size, args.layer_idx
    )
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print()
    
    # Calculate refusal directions
    print("Calculating refusal directions...")
    refusal_directions = calculate_refusal_direction(harmful_activations, harmless_activations)
    print(f"Found refusal directions for {len(refusal_directions)} layers")
    print()
    
    # Apply orthogonalization
    print("Applying weight orthogonalization...")
    layers_to_process = [args.layer_idx] if args.layer_idx is not None else refusal_directions.keys()
    
    for layer_idx in tqdm(layers_to_process, desc="Orthogonalizing layers"):
        if layer_idx in refusal_directions:
            orthogonalize_weights(model, refusal_directions[layer_idx], layer_idx)
    print()
    
    # Save model
    print(f"Saving abliterated model to {args.output_dir}...")
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("Done!")
    print()
    print(f"Abliterated model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
