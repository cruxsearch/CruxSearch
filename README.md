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
| `services/` | Reference implementation of the HTTP tool services (search, page reading, image search, cropping, upload, download). |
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
formats are defined in `base/tools/`; a runnable reference implementation is
included in `services/` (see [Tool services](#tool-services)). Scoring existing
trajectories requires the task records and a judge endpoint.

Place the dataset's task records and images under `data/`. Both entry points
accept `--data_dir` to read another location. [Dataset layout and accepted fields](data/README.md)

## Tool services

The agent calls eight HTTP endpoints for web search, page reading, page
summarization, text-to-image and image-to-image search, cropping, upload, and
download. `services/` implements all of them in a single FastAPI app:

```bash
cd services
python -m pip install -r requirements.txt
cp .env.example .env          # fill in the values listed below
set -a; source .env; set +a
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Point the agent's tool URLs at the service:

```bash
WEB_SEARCH_URL=http://localhost:8080/search
WEB_FETCH_URL=http://localhost:8080/fetch
WEB_FETCH_AND_SUMMARY_URL=http://localhost:8080/fetch_and_summary
TEXT_TO_IMAGE_SEARCH_URL=http://localhost:8080/text_to_image_search
IMAGE_TO_IMAGE_SEARCH_URL=http://localhost:8080/image_to_image_search
IMAGE_CROP_SEARCH_URL=http://localhost:8080/image_crop
IMAGE_UPLOAD_URL=http://localhost:8080/upload
IMAGE_DOWNLOAD_URL=http://localhost:8080/download
```

`PUBLIC_BASE_URL` must be reachable by the agent, because crop and upload return
absolute image URLs that the agent fetches and passes to the model. Endpoint
contracts and provider details are in
[`services/README.md`](services/README.md).

### Which capabilities need a key

| Capability | Variable | Required? | Without a key |
| --- | --- | --- | --- |
| Web search, Google Images, Google Lens | `SERPER_API_KEY` | **Yes** for Google-backed results | falls back to Wikipedia/Wikimedia search (degraded); reverse image search returns nothing |
| Page reading | `JINA_API_KEY` | Optional | Jina Reader works without a key but is rate-limited; the service extracts text from raw HTML on failure |
| Page summarization | `SUMMARY_API_KEY`, `SUMMARY_BASE_URL`, `SUMMARY_MODEL` | Optional | returns an extractive summary instead of an LLM summary |
| Crop, upload, download | – | No | fully local (Pillow plus disk storage) |
| Inference and judging | `OPENAI_API_KEY`, `LITELLM_URL` (or native provider keys), `MODEL_NAME`, `JUDGE_MODEL` | **Yes** | – |

The original deployment wrapped Serper (Google web, Images, and Lens) and Jina
Reader, so `SERPER_API_KEY` is the one external key that matters for benchmark
behaviour.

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
