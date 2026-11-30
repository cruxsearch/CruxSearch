# CruxSearch

**CruxSearch: Benchmarking Reasoning-Intensive Multimodal Agentic Search**

CruxSearch evaluates multimodal agents on 223 search tasks spanning
Correction, Reduction, Clue Unification, and X-View Closure. The inference
runner records each agent's answers and tool calls. The evaluator compares the
final answers with the dataset's accepted answers and reports accuracy and
`pass@n`. [Project page](https://cruxsearch.github.io)

## Directory guide

| Path | Purpose |
| --- | --- |
| `benchmark/cruxsearch/infer.py` | Loads questions and images for inference. |
| `benchmark/cruxsearch/eval.py` | Judges answers, computes metrics, and writes per-task verdicts and a summary. |
| `benchmark/common.py` | Configures the inference CLI and schedules one or more attempts per task. |
| `base/agent/`, `base/prompts.py` | Implements the search loop, conversation context, traces, and prompt templates. |
| `base/llm_client/` | Adapts model APIs to the agent and judge. |
| `base/tools/` | Defines web search, page reading, image search, cropping, and other tool adapters. |
| `base/runner/`, `base/utils/` | Executes batches, resumes completed tasks, and handles logs, images, and usage statistics. |
| `data/` | Holds task files and images supplied by the user. |
| `scripts/` | Contains shell entry points for inference and evaluation. |
| `requirements.txt`, `global.env.example` | Lists Python dependencies and service settings. |

## Setup

Run the following commands from this directory with Python 3.12 or later.

```bash
python -m pip install -r requirements.txt
cp global.env.example .env
```

For tokenizer-based context estimates, also install `transformers` and make the
configured tokenizer available. Otherwise the agent estimates token counts from
text length.

Set the model names and credentials in `.env`. For an OpenAI-compatible
service, set `OPENAI_API_KEY` and `LITELLM_URL` for that endpoint. For native
Claude or Gemini APIs, use the provider variables in the template. Inference also
requires HTTP endpoints for the web and image tools. Their request and response
formats are defined in `base/tools/`. Scoring existing trajectories requires
the task records and a judge endpoint.

Place the dataset's task records and images under `data/`. Both entry points
accept `--data_dir` to read another location. [Dataset layout and accepted fields](data/README.md)

## Inference

```bash
bash scripts/run_infer.sh
```

The runner writes trajectories to `runs/SYSTEM_PROMPT_MULTIMODAL/<model>/`.
Each run contains `success/` and `failed/` for task outcomes,
`conversation/` for message histories, and `runner_config.json` for the run
settings. Use `--pass_n N` to sample each question N times or `--limit 0` to
run only the first question.

## Evaluation

Pass the inference run directory to the scoring script, replacing `<model>`
with the directory name produced above.

```bash
bash scripts/run_eval.sh 'runs/SYSTEM_PROMPT_MULTIMODAL/<model>'
```

The evaluator also accepts runs in progress and watches for new trajectories.
For runs under `runs/`, it writes results under the matching `evals/` path.
`eval_details.jsonl` contains per-attempt verdicts and `report.json` contains
aggregate accuracy, token use, and tool use. With multiple attempts,
`pass_at_n_detail.json` records whether each question was answered correctly
at least once.

Overall accuracy is the number of correct answers divided by the total number
of tasks. Coverage is the number of tasks with a verdict divided by the same
total. For example, Claude-Opus-5.5 answered 140 of 223 tasks correctly
(62.78% accuracy), with verdicts for 221 of 223 tasks (99.10% coverage).
Each family uses its own full task count as the denominator.

## Citation

```bibtex
@misc{cruxsearch2026,
  title  = {CruxSearch: Benchmarking Reasoning-Intensive Multimodal Agentic Search},
  year   = {2026},
  url    = {https://cruxsearch.github.io}
}
```
