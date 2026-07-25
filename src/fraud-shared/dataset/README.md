# dataset

Shared benchmark data for every approach.

- `raw/` — put the source CSV here (`ecommerce_fraud.csv`).
- `splits/` — generated `train.jsonl`, `val.jsonl`, `test.jsonl`.

Build the splits:

```bash
uv run python -m fraud_shared.dataset --from-csv dataset/raw/ecommerce_fraud.csv
```

The splits are the shared benchmark: stratified 50/25/25, each row a flat record
with all columns (matched system features, `m_` for the rest) and the label kept separate.

Use `--max-rows N` for a smaller run. The sample is stratified on the fraud label,
so the subset keeps the real fraud ratio instead of a random draw that could
distort the imbalance.