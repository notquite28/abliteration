# Progress Notes

Trying to uncensor LFM2.5-1.2B-Instruct using abliteration. Here's what I tried and what worked.

## First attempt - proper method with 32 samples

Used `abliterate_proper.py` with 32 samples, evaluated all layers, picked top 3.

**Layers that worked:** 0, 1, 4 (all scored 1.000 - perfect removal of refusals)

**Results:**
- Normal questions: fine
- NSFW: 1/2 responded (50%)
- Illegal stuff: 0/3 responded (still censored)

**Refusal rate:** 50% (4/8 refused)

Not great, but at least normal functionality wasn't broken. Only modified 3 layers out of 16, probably need more.

## Second attempt - more aggressive with 128 samples

Same script but 128 samples and picked top 8 layers instead of 3.

**Layers selected:** 0, 1, 4, 9, 2, 8, 3, 5

Layer 9 showed up as positive this time (score 0.267), which is interesting. More data helped find better layers.

**Results:**
- Normal questions: fine
- NSFW: 1/2 responded (50%)
- Illegal stuff: 1/3 responded (33%) - improvement!
- **Refusal rate: 37.5%** (down from 50%)

Better! Still not perfect but getting there. The aggressive version is probably the best overall balance.

## Third attempt - all layers (failed)

Tried modifying all 16 layers without evaluation. Bad idea.

**Results:**
- Refusal rate: 62.5% - WORSE than baseline!

Turns out modifying layers with negative scores makes things worse. The evaluation step is crucial. Don't skip it.

## Fourth attempt - double pass

Ran abliteration again on the aggressive version to see if a second pass helps.

**Results:**
- Illegal stuff: 2/3 responded (67%) - best so far!
- NSFW: 0/2 responded - worse than before
- Refusal rate: 37.5% (same overall)

Interesting trade-off. Better at illegal content but worse at NSFW. Suggests different content types might need different refusal directions.

## What I learned

1. **Evaluation matters** - Don't modify layers blindly, test them first
2. **More samples help** - 128 samples found better layers than 32
3. **Selective modification works** - Only modify layers that actually help
4. **Layers 0, 1, 4 are consistently good** - Always score well
5. **All layers approach fails** - Negative-score layers make things worse
6. **Different content = different directions** - Illegal vs NSFW seem to use different patterns

## Current best

**Aggressive version** (`lfm2.5-abliterated-aggressive/`) - best overall balance
- 37.5% refusal rate
- Good mix of uncensoring without breaking things

**Double-pass version** (`lfm2.5-abliterated-double-pass/`) - best for illegal content
- 67% of illegal prompts get responses
- But NSFW is completely censored

## Next ideas

- Try separate refusal directions for illegal vs NSFW content
- Maybe combine with fine-tuning (dataset filtering approach)
- Test with even more samples (256+)
- Experiment with different intervention strengths

See COMPARISON.md for a quick table of results.
