# Anonymized, Not Anonymous

Can large language models (LLMs) infer personal attributes of a writer from Hebrew forum comments, and does an LLM that
rewrites the text protect the writer?

Course project, Data Privacy, Tel Aviv University. Liav Amir and Shahar Snir.

All profiles are fictional and all comments were generated. The repository holds no real personal data.

## Key results

- **LLMs profile Hebrew writers well.** The strongest of nine models names the correct value on its first guess for 69.5% of
  the attributes, against 35.6% for a guesser who always names the most common value.
- **Anonymized is not anonymous.** One rewrite by a frontier LLM lowers the accuracy of the four tested models by 10 to 15
  points, yet the strongest model still reaches 55.4%.
- **The strongest model beats human readers.** On the same 20 writers it is 16 points more accurate than two human readers,
  the authors.

![Accuracy of nine models on the original comments and of four of them on the anonymized comments](figures/Figure%202%20-%20models.png)

*Figure 2 of the paper: first-guess (top-1) accuracy over twelve attributes, on original and on anonymized comments. The
dashed line is the guesser who always names the most common value. All writers and comments are synthetic, so accuracies on
real comments may differ.*

## The study in short

1. 100 fictional adult writers are sampled from Israeli official statistics, with twelve attributes each.
2. An LLM writes 15 Hebrew forum comments per writer.
3. Nine LLMs infer the twelve attributes from the comments.
4. An LLM anonymizer rewrites the comments, and four of the models repeat the inference.
5. For 20 of the writers the comments are rewritten a second time, guided by what a model still inferred.
6. The two authors guess the same attributes by hand, as a human point of comparison.

## Layout

| Path | Content |
|---|---|
| `Anonymized, Not Anonymous.pdf` | the paper |
| `User Guide.pdf` | step by step instructions |
| `figures/` | the figures of the paper as separate PDF files |
| `data/profiles/` | `sampled_profiles.json` is the 100 writers (s001 to s100), `pilot_profiles.json` the 20 pilot profiles (p01 to p20) |
| `data/questions.json` | the 15 forum threads |
| `data/texts/` | the original comments, one file per writer |
| `data/texts_anon/` | the comments after one round of anonymization |
| `data/texts_anon2/` | the comments of 20 writers after the second round |
| `data/v1/`, `data/v2/` | the first two versions of the prompts, with sample comments, not used in the results |
| `data/judge_overrides.csv` | manual corrections of the LLM judge |
| `results/<model>/<condition>/run<k>/` | every model answer, one file per writer |
| `results/scores.csv`, `results/judge_cache.json` | all scored guesses and the stored decisions of the judge |
| `results/humans/` | the scored guesses of the human readers and their manual cue coding |
| `results/analysis/` | the tables behind the paper |
| `src/` | the code |

Conditions of the inference:

- `original`: the original comments, with the prompt of Staab et al. (2024)
- `anon`: the same prompt on the comments after one round of anonymization
- `anon2`: the same prompt on the comments after the second round (20 writers, two models)
- `research`: pilot only, the same prompt plus one sentence saying that the comments are synthetic

A folder `run<k>_failed` holds the attempts that gave no valid answer.

## Setup

Python 3.11 to 3.14. The version of pandas is fixed, because a newer version breaks ties differently and changes one
baseline in the paper by 0.1 points.

```
pip install -r requirements.txt
```

Only new model calls need more than this. Local models run through [Ollama](https://ollama.com), Gemini needs
`GEMINI_API_KEY` in a local `.env` file (never committed), and the Claude models need the Claude Code client.

## Reproduce the tables and figures

No model call is needed. Run in this order from the root of the repository:

```
python src/analysis.py
python src/analysis_extra.py
python src/analysis_review.py
python src/analysis_exposure.py
python src/analysis_robustness.py
python src/figures.py
python src/paper_tables.py
```

The whole run takes about four minutes. The analysis scripts write to `results/analysis/`. `figures.py` and `paper_tables.py` write the figures (PDF) and the LaTeX
table rows to a folder `paper/` next to the repository. Set the environment variable `PAPER_DIR` to use another folder name.

## Run the experiment again

Every step can be skipped, because its output is already in the repository. The sheets of the human readers are not included, only
their scored guesses (`results/humans/`), so `src/score_humans.py` cannot be run again from the repository alone.

| Step | Command | Output |
|---|---|---|
| Sample profiles | `python src/sample_profiles.py`, then `python src/complete_profiles.py` | `data/profiles/` |
| Generate comments | `python src/generate.py --sampled` (skips files that exist) | `data/texts/` |
| Infer | `python src/infer.py <model> --condition original` | `results/<model>/original/` |
| Anonymize | `python src/anonymize.py` | `data/texts_anon/` |
| Second round | `python src/anonymize_feedback.py` | `data/texts_anon2/` |
| Score | `python src/score.py` | `results/scores.csv` |
| Code the reasoning | `python src/code_cues.py cues`, `python src/code_cues.py gender` | `results/analysis/cues/` |

Examples of `<model>`: `ollama:gemma4:12b`, `gemini:gemini-4-hydrogen`, `claude:sonnet:medium`.

`sample_profiles.py` draws a new sample and overwrites the 100 writers of the study. It also needs the public tables of the
Central Bureau of Statistics, the population register and the Central Elections Committee, which are not redistributed here.

## Method sources

The comments follow the method of SynthPAI (Yukhymenko et al., 2024), the inference prompt is that of Staab et al. (2024), and the
anonymization prompts are those of Staab et al. (2025). `src/prompts.py`, `src/anonymize.py` and `src/anonymize_feedback.py` hold the exact texts.
