# Design notes

## Why v2
An audit of v1 found: calibration baseline pooled across tiers (a tier-average forecaster still earned credit), public episode seeds, short stems that could spell English words, and too few language features.

## v2 changes
- Episodes generated from seed + secret salt (METANOVA_SALT). Without the salt the run warns and uses a public default.
- Calibration baseline = within-tier variance, bias-corrected, floored at 0.01.
- Stems at least 2 syllables, blocklisted example stems, no stem equal to a shifted form of another.
- New features: reduplication plural, vowel-shift past tense, conflicting dictionary entries (answer is [UNKNOWN]).
- 64 episodes: 8 per tier per part, 3 of 8 with a trap word.

## Testing
tests/test_v2.py: perfect answer = 1.0 (6,000 episodes), abstain-all = 0 in Part 1, guessing on a trap word loses points, salt determinism, stem constraints, tier-aware calibration.
tests/run_fake_v2.py: end-to-end with scripted fake models.

## Known limits
Single or few runs per model; calibration clipped at 0; privacy depends on keeping the salt secret; toy-language task.
