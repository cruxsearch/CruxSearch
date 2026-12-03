<h1 align="center">
  <img src="docs/assets/mascot.webp" width="96" alt=""><br>
  CruxSearch
</h1>

<p align="center"><strong>Benchmarking Reasoning-Intensive Multimodal Agentic Search</strong></p>

<p align="center">
  <a href="https://cruxsearch.github.io/">Project page</a> ·
  <a href="https://arxiv.org/abs/2612.02042">Paper (arXiv)</a> ·
  <a href="https://huggingface.co/datasets/sunminhao/CruxSearch">Dataset (Hugging Face)</a> ·
  <a href="https://cruxsearch.github.io/#leaderboard">Leaderboard</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#citation">Cite</a>
</p>

<p align="center">
  <img src="docs/assets/release-roadmap.svg" width="100%" alt="Release roadmap. Paper on arXiv, code in this repository, and data on Hugging Face.">
</p>

## Inside the benchmark

CruxSearch tests whether an agent can use what it sees to decide what to search for next. Its **223 tasks** span four families. In *Correction*, for example, the agent compares a photo of a cottage with a retrieved view to find the edit and identify the original roofing material. In *X-View Closure*, it finds a second view of an artwork to count details hidden in the first.

[![Four CruxSearch tasks: verify an edited roof (Correction), identify an airship game from visual clues (Reduction), connect two footballers to a stadium (Clue Unification), and align gallery views to count fruit motifs (X-View Closure).](docs/assets/task-families.webp)](docs/assets/task-families.webp)

- **Best of 19 models.** Claude-Opus-5.5 solves 140 of 223 tasks (**62.78%** accuracy). [Full leaderboard](https://cruxsearch.github.io/#leaderboard)
- **Effect of reasoning budget.** Raising Qwen3.8-Max’s thinking budget from 4k to 256k tokens improves accuracy by **15.70 percentage points** on CruxSearch, compared with 3.00 on BrowseComp-V3 and 0.32 on MMSearch-Plus. [Budget analysis](https://cruxsearch.github.io/#analysis)

## Quickstart

**1. Install** with Python 3.12 or later.

```bash
git clone https://github.com/cruxsearch/CruxSearch.git
cd CruxSearch
python -m pip install -r requirements.txt
cp global.env.example .env
```

**2. Configure the agent.** Set `MODEL_NAME` for inference, `JUDGE_MODEL` for scoring, and your provider credentials in the root `.env`. For an OpenAI-compatible endpoint, set both `LITELLM_URL` and `OPENAI_API_KEY`. Start the reference tool service and copy its endpoint URLs into the same file. The service uses `SERPER_API_KEY` for Google web, image, and reverse-image search. [Tool service setup](services/README.md#run) · [Endpoint settings](services/README.md#wiring-the-agent-to-the-service)

**3. Download the dataset.** From the repository root, download the 223 questions, reference answers, and 286 input images from [Hugging Face](https://huggingface.co/datasets/sunminhao/CruxSearch) into `data/`.

```bash
python -m pip install huggingface_hub
hf download sunminhao/CruxSearch --repo-type dataset --local-dir data \
  --include 'benchmark.jsonl' --include 'images/*.jpg'
```

**4. Run and score.** Both scripts use the downloaded [task data](data/README.md).

```bash
bash scripts/run_infer.sh
source .env
bash scripts/run_eval.sh "runs/SYSTEM_PROMPT_MULTIMODAL/${MODEL_NAME}"
```

Inference saves trajectories under `runs/`. Evaluation writes per-attempt verdicts to `eval_details.jsonl` and aggregate accuracy to `report.json` under the matching `evals/` directory.

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@misc{sun2026cruxsearchbenchmarkingreasoningintensivemultimodal,
  title         = {CruxSearch: Benchmarking Reasoning-Intensive Multimodal Agentic Search},
  author        = {Minhao Sun and Eric Tao and Li Huang and Liyan Liu and Zhijing Wu and Xiaohan Yu and Lang Mei and Chao Feng and Jinchao Ma and Sichen Kang and Siyu Mo and Ziao Ma and Ying Wang and Chong Chen},
  year          = {2026},
  eprint        = {2612.02042},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.02042}
}
```

</details>
