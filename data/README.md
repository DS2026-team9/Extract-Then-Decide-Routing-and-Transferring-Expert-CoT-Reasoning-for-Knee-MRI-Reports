# KneeCoT data (local only, not committed)

Place the downloaded KneeCoT dataset here:

```text
data/kneecot/
├── train_data/
│   └── GJBxxxxxT/
│       └── *.json
└── test_data/
    └── GJBxxxxx/
        └── *.json
```

Processed rows are written to `data/processed/` by `python3 -m code.prepare_data`.
