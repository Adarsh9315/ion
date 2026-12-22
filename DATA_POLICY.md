# ION Data Policy & Provenance

## Principles
1. **No Hidden Substitutions**: ION Base is trained from scratch exclusively on datasets prepared and logged by the repository pipeline.
2. **Licensing & Provenance**: Every prepared dataset directory must contain a `provenance.json` file recording source identifiers, licenses, document counts, token counts, and split statistics.
3. **Synthetic vs. Real Pretraining**:
   - Synthetic datasets (`Phase 5`) are strictly for validating forward/backward passes, loss convergence, checkpointing, and generation mechanics.
   - Real pretraining (`Phase 7-8`) uses properly licensed general-purpose text covering education, science/math, general knowledge, programming/technical docs, reasoning, and multilingual text.
4. **Cleaning & Deduplication**: All ingested records undergo Unicode NFC normalization, control-character filtering, and exact SHA-256 deduplication prior to train/validation splitting.
