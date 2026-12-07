# Test fixtures (labelled synthetic)

These files are **synthetic labelled test inputs** for M1A/M1B/M1C unit and smoke tests.

They are **not** original experiment artifacts, Natural Instructions partitions,
or Electricity Maps production exports. Do not treat them as paper datasets.

M1B/M1C also construct a tiny offline Llama+LoRA model in `tests/tiny_causal.py`
(no foundation-model downloads). M1C smoke uses `model.backend=tiny_local` with
this fixture tree via the config API.
