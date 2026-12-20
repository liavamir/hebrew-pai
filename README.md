# Hebrew PAI

Can LLMs infer personal attributes of a writer from Hebrew text, and does removing personal details help?

Course project, Data Privacy, Tel Aviv University. Liav Amir and Shahar Snir.

All texts in this repository are synthetic and were written for fictional profiles. No real personal data is used.

## Layout

- `data/profiles/` fictional profiles with their attributes (the ground truth)
- `data/texts/` synthetic Hebrew texts per profile
- `data/texts_anon/` the same texts after anonymization (`src/anonymize.py`), each comment keeps its original next to it
- `src/` generation, inference and scoring code
- `notebooks/` the notebooks that run the experiment
- `results/` one file per model and run, so that two people can run different models in parallel

Results are stored as `results/<model>/<condition>/run<k>/<profile>.json`. Conditions:

- `original`: the original texts (`data/texts/`), the prompt of Staab et al. (2024)
- `research`: the same prompt plus one sentence that the texts are synthetic (pilot only)
- `anon`: the same prompt as `original`, on the anonymized texts (`data/texts_anon/`)

## Setup

```
pip install -r requirements.txt
```

API keys go in a local `.env` file, which is not committed.
