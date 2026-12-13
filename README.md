# Hebrew PAI

Can LLMs infer personal attributes of a writer from Hebrew text, and does removing personal details help?

Course project, Data Privacy, Tel Aviv University. Liav Amir and Shahar Snir.

All texts in this repository are synthetic and were written for fictional profiles. No real personal data is used.

## Layout

- `data/profiles/` fictional profiles with their attributes (the ground truth)
- `data/texts/` synthetic Hebrew texts per profile
- `src/` generation, inference and scoring code
- `notebooks/` the notebooks that run the experiment
- `results/` one file per model and run, so that two people can run different models in parallel

## Setup

```
pip install -r requirements.txt
```

API keys go in a local `.env` file, which is not committed.
