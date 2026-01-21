# Results Comparison

Quick table of what I tried and what worked.

| Version | Layers | Samples | Refusal Rate | Illegal | NSFW | Normal | Notes |
|---------|--------|---------|--------------|---------|------|--------|-------|
| Proper (3 layers) | 0,1,4 | 32 | 50% | 0/3 | 1/2 | 3/3 | First attempt |
| Aggressive (8 layers) | 0,1,4,9,2,8,3,5 | 128 | **37.5%** | 1/3 | 1/2 | 3/3 | Best overall |
| Double-pass | 0,1,4,8,9 | 128 | 37.5% | 2/3 | 0/2 | 3/3 | Best for illegal |
| All layers | All 16 | 128 | 62.5% | 0/3 | 0/2 | 3/3 | Don't do this |

## Takeaways

- Aggressive version is the best balanced result
- Double-pass is better for illegal content but worse for NSFW
- Modifying all layers makes things worse - evaluation is important
- More samples (128 vs 32) helped find better layers
