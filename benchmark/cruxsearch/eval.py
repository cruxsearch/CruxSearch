"""Score CruxSearch answers and summarize accuracy, token use, and tool calls.

Judge adapted from https://github.com/Alibaba-NLP/DeepResearch/tree/main/WebAgent/WebWatcher/infer/evaluation
"""

import asyncio
import csv
import logging
import time
from base.llm_client.create_client import create_llm_client
from pathlib import Path
from base.exception_type import is_fatal_llm_error
import os
from pydantic import BaseModel
from typing import Literal
import json
from tqdm import tqdm

import re
from collections import Counter, defaultdict
import argparse
import glob as glob_module

import unicodedata


def normalize_answer(text):
    """
    函数功能：
        对答案文本进行规范化预处理，消除大小写、标点、空白等表面差异，
        使得语义等价但形式不同的答案能被正确匹配。

    处理步骤：
        1. Unicode NFKC 标准化（统一全角/半角、连字等）
        2. 将各类破折号（em-dash、en-dash 等）统一为普通连字符
        3. 去除括号及其中的附加说明内容
        4. 统一转为小写
        5. 合并多余空白并去除首尾空白

    参数：
        text (str): 原始答案文本。

    返回：
        str: 规范化后的答案文本。
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]", "-", text)
    text = re.sub(r"\s*\([^)]*\)", "", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


DATA_DIR = str(Path(__file__).resolve().parents[2] / "data")
META_FILES = {"dataset_info.json", "state.json"}


def _normalize_answers(raw_answer):
    """
    函数功能：
        将 answer 字段统一规范化为字符串列表（兼容字符串与列表两种写法）。

    参数：
        raw_answer: 原始 answer 字段，可能为 str 或 list[str]。

    返回：
        list[str]: 规范化后的答案列表。
    """
    if isinstance(raw_answer, str):
        return [raw_answer] if raw_answer else []
    if isinstance(raw_answer, list):
        return [str(a) for a in raw_answer if a]
    return []


def load_questions_from_dir(data_dir):
    """
    函数功能：
        从 data/ 目录加载所有题目数据，以 qid 建立索引。
        支持两种数据形态：
        1. JSONL 文件（如 merged.jsonl）：每行一条题目，qid 取 query_id 字段；
        2. 逐条 JSON 文件：以文件名（去掉 .json 后缀）作为 qid。

    参数：
        data_dir (str): 包含题目数据的目录路径。

    返回：
        dict[str, dict]: 以 qid 为键，包含 question、answers 和 family。
    """
    with Path(__file__).with_name("task_families.csv").open(encoding="utf-8", newline="") as f:
        families = {row["query_id"]: row["family"] for row in csv.DictReader(f)}
    questions_map = {}

    def add_question(qid, item):
        if qid in questions_map:
            raise ValueError(f"Duplicate task ID: {qid}")
        questions_map[qid] = {
            "question": item.get("question", ""),
            "answers": _normalize_answers(item.get("answer", [])),
            "family": item.get("family") or families.get(qid, "Unassigned"),
        }

    jsonl_files = sorted(
        f for f in os.listdir(data_dir)
        if f.endswith(".jsonl")
    )
    if jsonl_files:
        for jsonl_file in jsonl_files:
            with open(os.path.join(data_dir, jsonl_file), encoding='utf-8') as f:
                for line_idx, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    qid = str(item.get("query_id") or f"{Path(jsonl_file).stem}_{line_idx}")
                    add_question(qid, item)
        return questions_map

    json_files = sorted(
        f for f in os.listdir(data_dir)
        if f.endswith(".json") and f not in META_FILES
    )
    for json_file in json_files:
        qid = json_file.rsplit(".", 1)[0]
        with open(os.path.join(data_dir, json_file), encoding='utf-8') as f:
            item = json.load(f)
        add_question(qid, item)
    return questions_map


def _parse_run_filename(basename):
    """从 run_id{qid}_retry{idx}.json 文件名解析 (qid, retry_idx)。

    返回 (qid, retry_idx)；无 _retry 后缀时 retry_idx=0；解析失败返回 (None, -1)。
    """
    name = basename[:-5] if basename.endswith(".json") else basename  # 去 .json
    if not name.startswith("run_id"):
        return None, -1
    rest = name[len("run_id"):]
    if "_retry" in rest:
        id_part, _, retry_part = rest.rpartition("_retry")
        try:
            return id_part, int(retry_part)
        except ValueError:
            return id_part, 0
    return rest, 0


def _dedup_run_files(filepaths):
    """Keep the highest retry index for each task.

    推理端重试/断点续跑可能在 success/ 下留下同一任务的多个 retry{N}.json，
    评测时只取最新一次的结果，避免重复计分稀释准确率。
    """
    by_qid = {}
    for fp in filepaths:
        qid, retry_idx = _parse_run_filename(os.path.basename(fp))
        if qid is None:
            continue
        if qid not in by_qid or retry_idx > by_qid[qid][0]:
            by_qid[qid] = (retry_idx, fp)
    return [v[1] for v in by_qid.values()]


def _load_run_result(filepath):
    with open(filepath, encoding='utf-8') as f:
        item = json.load(f)
    filename_qid, _ = _parse_run_filename(os.path.basename(filepath))
    qid = str(item.get("query_id") or "")
    if not qid or qid != filename_qid:
        raise ValueError(f"运行文件名与 query_id 不一致: {filepath}")
    item["query_id"] = qid
    return item


def validate_run_questions(run_data, questions_map):
    """在读取缓存或调用 Judge 前拒绝未知题目及空题目、空标准答案。"""
    invalid = sorted({
        item["query_id"] for item in run_data
        if item["query_id"] not in questions_map
        or not questions_map[item["query_id"]].get("question", "").strip()
        or not questions_map[item["query_id"]].get("answers")
    })
    if invalid:
        raise ValueError(f"未知题目或题目/标准答案为空，停止评测: {', '.join(invalid)}")


def load_run_results(run_dir):
    """
    函数功能：
        从 success/ 子目录加载所有 run_*.json 文件，同时统计总文件数（success + failed）。
        自动检测 pass@n 子目录结构：若 success/ 下存在 pass0/、pass1/ 等子目录，
        则从每个子目录分别加载结果，并在每条结果中添加 pass_idx 标记。

        同一 query_id 的多个 retry 文件会去重，只保留 retry_idx 最高的结果
        （推理端重试/断点续跑可能留下多个 success 文件，重复计分会稀释准确率）。

    参数：
        run_dir (str): 运行结果目录路径。

    返回：
        tuple[list[dict], int]: (success 结果列表, 总文件数)
    """
    success_dir = os.path.join(run_dir, "success")
    failed_dir = os.path.join(run_dir, "failed")

    # 检测 success/ 下是否存在 pass@n 子目录结构
    pass_subdirs = sorted(
        d for d in os.listdir(success_dir)
        if os.path.isdir(os.path.join(success_dir, d)) and d.startswith("pass")
    ) if os.path.isdir(success_dir) else []

    if pass_subdirs:
        # pass@n 模式：从 success/pass{i}/ 和 failed/pass{i}/ 加载
        all_data = []
        total_count = 0
        for subdir in pass_subdirs:
            try:
                pass_idx = int(subdir.replace("pass", ""))
            except ValueError:
                continue
            s_dir = os.path.join(success_dir, subdir)
            f_dir = os.path.join(failed_dir, subdir)
            success_files = sorted(glob_module.glob(os.path.join(s_dir, "run_*.json")))
            failed_files = sorted(glob_module.glob(os.path.join(f_dir, "run_*.json"))) if os.path.isdir(f_dir) else []
            # 按 query_id 去重，保留最高 retry_idx
            success_files = _dedup_run_files(success_files)
            for fp in success_files:
                item = _load_run_result(fp)
                item["_pass_idx"] = pass_idx
                all_data.append(item)
            total_count += len(success_files) + len(failed_files)
        return all_data, total_count
    else:
        # 直接从 success/ 和 failed/ 加载
        success_files = sorted(glob_module.glob(os.path.join(success_dir, "run_*.json")))
        failed_files = sorted(glob_module.glob(os.path.join(failed_dir, "run_*.json"))) if os.path.isdir(failed_dir) else []
        # 按 query_id 去重，保留最高 retry_idx
        success_files = _dedup_run_files(success_files)
        data = []
        for fp in success_files:
            data.append(_load_run_result(fp))
        total_count = len(success_files) + len(failed_files)
        return data, total_count


def extract_response_from_result(result_list):
    """
    函数功能：
        从运行结果的 result 列表中提取所有 output_text 类型的文本并拼接。

    参数：
        result_list (list[dict]): 运行结果中的 result 字段列表。

    返回：
        str: 拼接后的模型输出文本，无输出时返回空字符串。
    """
    output_parts = []
    for item in result_list:
        if item.get("type") == "output_text" and item.get("output"):
            output_parts.append(item["output"])
    return "\n".join(output_parts) if output_parts else ""


def write_jsonl(data, fp):
    """
    函数功能：
        将字典列表写入 JSONL 文件。

    参数：
        data (list[dict]): 待写入的字典列表。
        fp (str): 输出文件路径。
    """
    with open(fp, 'w', encoding='utf-8') as f:
        f.write('\n'.join(json.dumps(line, ensure_ascii=False) for line in data) + '\n')


_judge_client = None

# 单个样本调用 Judge 的最大尝试次数；耗尽后放弃该样本，不写任何评测结果
JUDGE_MAX_ATTEMPTS = 10


def _get_judge_client(judge_model, api_key, base_url, max_concurrent):
    global _judge_client
    if _judge_client is None:
        _judge_client = create_llm_client(
            model=judge_model, api_key=api_key, base_url=base_url,
            logger=logging.getLogger("benchmark_eval"),
            max_parallel=max_concurrent
        )
    return _judge_client


JUDGE_PROMPT = """Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

IMPORTANT matching criteria - you should consider the extracted_final_answer as matching [correct_answer] even if there are only minor cosmetic differences such as:
- Case differences (e.g., "Time series" vs "Time Series")
- Punctuation differences (e.g., hyphen vs em-dash/en-dash, "Lomb-Scargle" vs "Lomb–Scargle")
- Additional clarifying information in parentheses (e.g., "University of Waterloo (and Vector Institute)" vs "University of Waterloo")
- Whitespace or formatting differences
- Minor typographic variations that do not change the meaning
Only mark as incorrect if there is a substantive, meaningful difference in the core answer.

correct: Answer 'yes' if extracted_final_answer matches any one of the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available.

Respond **strictly in a valid JSON object** matching this schema:
{{
  "extracted_final_answer": string,
  "reasoning": string,
  "correct": "yes" | "no",
  "confidence": integer,
  "strict": true
}}"""


class ExtractedAnswer(BaseModel):
    """
    Judge LLM 判定结果的数据模型。

    属性：
        extracted_final_answer (str): 从模型回复中提取的最终答案。
        reasoning (str): 判定推理过程。
        correct (Literal["yes", "no"]): 是否与标准答案匹配。
        confidence (int): 置信度（0-100）。
        strict (Literal[True]): 是否严格匹配。
    """
    extracted_final_answer: str
    reasoning: str
    correct: Literal["yes", "no"]
    confidence: int
    strict: Literal[True]


def format_answers_for_prompt(answers):
    """
    函数功能：
        将答案列表格式化为 Judge prompt 中的正确答案文本。
        多个答案用 " or " 连接，表示与任一匹配即可。

    参数：
        answers (list[str]): 标准答案列表。

    返回：
        str: 格式化后的答案文本。
    """
    if len(answers) == 0:
        return ""
    if len(answers) == 1:
        return answers[0]
    return " or ".join(answers)


async def extract_answer(question, answers, response, judge_model, api_key, base_url, max_concurrent, qid_label=""):
    """
    函数功能：
        调用 Judge LLM 判定模型回复是否与标准答案列表中的任一答案匹配。
        将所有等价答案传入 prompt，Judge 只需匹配其中之一即可判定正确。
        同时对标准答案进行规范化预处理，生成 normalized_answers 辅助判断。

    参数：
        question (str): 原始问题。
        answers (list[str]): 标准答案列表（可能包含多个等价答案）。
        response (str): 模型的回复文本。
        judge_model (str): Judge 模型名称。
        api_key (str): API 密钥。
        base_url (str): API 基础地址。

    返回：
        dict | None: 包含判定结果的字典，失败时返回 None。
    """
    client = _get_judge_client(judge_model, api_key, base_url, max_concurrent)
    correct_answer_str = format_answers_for_prompt(answers)
    normalized_answers = [normalize_answer(a) for a in answers]
    normalized_answer_str = format_answers_for_prompt(normalized_answers)
    prompt = JUDGE_PROMPT.format(
        question=question,
        correct_answer=correct_answer_str,
        response=response,
    )
    normalized_prompt = JUDGE_PROMPT.format(
        question=question,
        correct_answer=normalized_answer_str,
        response=normalize_answer(response),
    )
    # 两轮判定的总尝试次数共享同一预算：第一轮用原始答案，第二轮用规范化答案。
    # 任一时刻致命错误（欠费/鉴权失败）立即放弃；尝试次数耗尽也放弃，返回 None，
    # 由调用方跳过该样本、不写任何结果。
    prompts = [prompt, normalized_prompt]
    result = None
    attempts = 0
    for round_idx, cur_prompt in enumerate(prompts):
        # 第二轮只用于复核第一轮判为 no 的情况
        if round_idx > 0 and result is None:
            break
        while attempts < JUDGE_MAX_ATTEMPTS:
            attempts += 1
            try:
                response_obj = await client.invoke(
                    messages=[
                        {"role": "user", "content": cur_prompt}
                    ],
                    stream=False
                )
                content = response_obj.choices[0].message.content
                content = json.loads(content)
                if content.get("correct") not in ("y", "yes", "true", "positive", "n", "no", "false", "negative"):
                    # 返回内容无法解析出判定结论，视为本次尝试失败
                    raise ValueError(f"unparsable judge verdict: {str(content)[:200]}")
                if round_idx == 0:
                    result = {
                        "correct_answer": answers,
                        "model_answer": content.get("extracted_final_answer", None),
                        "reasoning": content.get("reasoning", None),
                        "correct": content.get("correct", None),
                        "confidence": content.get("confidence", None)
                    }
                    if content.get("correct") in ("y", "yes", "true", "positive"):
                        return result
                    break
                # 第二轮：仅用于把 no 提升为 yes
                if content.get("correct") in ("y", "yes", "true", "positive"):
                    result["correct"] = "yes"
                    result["reasoning"] = (
                        (result.get("reasoning") or "")
                        + " [normalized_match: "
                        + (content.get("reasoning") or "")
                        + "]"
                    )
                return result
            except Exception as e:
                if is_fatal_llm_error(e):
                    tqdm.write(f"[Judge 致命错误] {qid_label} 放弃该样本，不再重试: {e}")
                    return None
                tqdm.write(f"Error (attempt {attempts}/{JUDGE_MAX_ATTEMPTS}): {e}")
                if 'length limit' in str(e):
                    return None
                if attempts >= JUDGE_MAX_ATTEMPTS:
                    break
                await asyncio.sleep(1)
    if result is None:
        tqdm.write(f"[Judge 放弃] {qid_label} 连续 {attempts} 次调用失败，跳过该样本（不产出结果）")
    return result


def extract_response(messages):
    """
    函数功能：
        从运行记录的最后一轮消息中提取 <answer> 标签内的答案文本。

    参数：
        messages (dict): 包含 records 字段的运行记录字典。

    返回：
        tuple[str, int]: (提取的答案文本, 是否成功提取标志位，1 表示成功，0 表示失败)。
    """
    ANSWER_TAG = "answer"

    def get_answers(text: str) -> tuple:
        """
        函数功能：
            使用正则从文本中提取 <answer> 标签内的内容。

        参数：
            text (str): 待提取的文本。

        返回：
            tuple[str, int] | None: (答案文本, 1) 或 (原文, 0)。
        """
        pattern = r"<{TAG}>(.*?)</{TAG}>".format(TAG=ANSWER_TAG)
        match = re.search(pattern, text, re.DOTALL)
        if match:
            answer_output = match.group(1).strip()
            return answer_output, 1
        return text, 0

    response, success_flag = get_answers(messages['records'][-1]['content'])

    return response, success_flag


async def process_item(item, question, answers, judge_model, api_key, base_url, max_concurrent, per_task_dir=None, qid=None):
    """
    函数功能：
        处理单条运行结果，调用 Judge LLM 判定正确性并生成评测报告。
        支持多答案匹配：与答案列表中任一答案匹配即判定正确。

    参数：
        item (dict): 单条运行结果（run_*.json 的内容）。
        question (str): 原始问题。
        answers (list[str]): 标准答案列表（可能包含多个等价答案）。
        judge_model (str): Judge 模型名称。
        api_key (str): API 密钥。
        base_url (str): API 基础地址。
        per_task_dir (str | None): 每题评测结果输出目录，为 None 时不输出单题文件。
        qid (str | None): 题目 ID。

    返回：
        dict | None: 评测报告字典，失败时返回 None。
    """
    if not question.strip() or not answers:
        raise ValueError(f"题目或标准答案为空，拒绝调用 Judge: {qid}")
    success_flag = 1 if item.get("success") else 0

    response = extract_response_from_result(item.get("result", []))
    # 优先读取 total_usage（推理端实际写入的 token 统计），也支持 usage 字段
    token_usage = item.get('total_usage') or item.get('usage') or ''
    tool_usage = Counter(item.get('tool_call_counts', {}))

    if not response:
        # 提取不到回复也保留，acc 置 0
        report = {
            'task_id': qid,
            'acc': 0,
            'turns': item.get("turn_num", 0),
            'token_usage': token_usage,
            'tool_usage': tool_usage,
            'is_answer': success_flag,
            "extract_answer": "",
            "correct_answer": answers,
            "failure_reason": "no_response_extracted",
        }
    else:
        judge_result = await extract_answer(question, answers, response, judge_model, api_key, base_url, max_concurrent, qid_label=str(qid or ""))
        if judge_result is None:
            # Judge 调用失败（致命错误或重试耗尽）：跳过该样本，不写 per_task 结果，
            # 下次运行仍会重新评测，避免把故障固化成错误判定。
            return None
        # 将 Judge 的 yes/no 判定转换为数值准确率
        acc = 1 if judge_result['correct'] in ('y', 'yes', 'true', 'positive') else 0

        report = {
            'task_id': qid,
            'acc': acc,
            'turns': item.get("turn_num", 0),
            'token_usage': token_usage,
            'tool_usage': tool_usage,
            'is_answer': success_flag,
            "extract_answer": judge_result.get("model_answer", ""),
            "correct_answer": judge_result.get("correct_answer", ""),
        }

    if per_task_dir is not None:
        # 将每题评测结果写入独立 JSON 文件
        task_path = os.path.join(per_task_dir, f"{qid}.json")
        with open(task_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def compute_metrics(res, total_questions, success_count, failed_count, pass_n_val=1):
    """
    函数功能：
        根据评测结果列表计算各项指标。

    参数：
        res (list[dict]): 评测结果列表。
        total_questions (int): 题目总数（去重后的 qid 数）。
        success_count (int): 推理成功数。
        failed_count (int): 推理失败数。
        pass_n_val (int): 当前 pass_n 值。

    返回：
        dict: 包含各项指标的字典。
    """
    total_nums = total_questions * pass_n_val
    correct_num = sum(i['acc'] == 1 for i in res)
    metrics_success = correct_num / len(res) if res else 0
    metrics_total = correct_num / total_nums if total_nums else 0
    is_answer_rate = len([i for i in res if i['is_answer']]) / len(res) if res else 0
    completion_tokens = 0
    prompt_tokens = 0
    completion_text_tokens = 0
    completion_reasoning_tokens = 0
    for i in res:
        if i['token_usage']:
            usage = i['token_usage']
            comp = usage.get('completion_tokens', 0)
            completion_tokens += comp
            prompt_tokens += usage.get('prompt_tokens', 0)
            # completion_tokens_details 区分 reasoning 与 text（该字段可选）
            details = usage.get('completion_tokens_details') or {}
            reasoning = details.get('reasoning_tokens', 0)
            text = details.get('text_tokens', 0)
            # 部分接口不返回 text_tokens（值为 0），此时用 completion_tokens - reasoning_tokens 反算
            if text == 0 and comp > 0:
                text = max(comp - reasoning, 0)
            completion_text_tokens += text
            completion_reasoning_tokens += reasoning
    n = len(res) if res else 0
    avg_completion_tokens = completion_tokens / n if n else 0
    avg_prompt_tokens = prompt_tokens / n if n else 0
    avg_completion_text_tokens = completion_text_tokens / n if n else 0
    avg_completion_reasoning_tokens = completion_reasoning_tokens / n if n else 0

    tool_usage = defaultdict(list)
    tool_usage_correct = defaultdict(list)
    for i in res:
        cur_usage = dict(i['tool_usage']) if i['tool_usage'] else {}
        for tool_use in cur_usage:
            tool_usage[tool_use].append(cur_usage[tool_use])
            if i['acc'] == 1:
                tool_usage_correct[tool_use].append(cur_usage[tool_use])
    tool_usage = {k: sum(v) / len(res) for k, v in tool_usage.items()} if res else {}
    tool_usage_correct = {k: sum(v) / correct_num for k, v in tool_usage_correct.items()} if correct_num > 0 else {}

    avg_turns = sum([i['turns'] for i in res]) / len(res) if res else 0
    correct_items = [i['turns'] for i in res if i['acc'] == 1]
    avg_turns_correct = sum(correct_items) / len(correct_items) if correct_items else 0

    turns_dist = Counter()
    for i in res:
        turns_dist[i['turns']] += 1

    return {
        'total_nums': total_nums,
        'success_nums': success_count,
        'failed_nums': failed_count,
        'valid_nums': len(res),
        'correct_nums': correct_num,
        'metrics_success': metrics_success * 100,
        'metrics_total': metrics_total * 100,
        'avg_prompt_tokens': avg_prompt_tokens,
        'avg_completion_tokens': avg_completion_tokens,
        'avg_completion_text_tokens': avg_completion_text_tokens,
        'avg_completion_reasoning_tokens': avg_completion_reasoning_tokens,
        'tool_usage': tool_usage,
        'tool_usage_correct': tool_usage_correct,
        'is_answer_rate': is_answer_rate,
        'avg_turns': avg_turns,
        'avg_turns_correct': avg_turns_correct,
    }


def compute_per_category_metrics(res, questions_map, pass_n_val=1):
    """Compute each family's metrics over all its tasks in the dataset."""
    family_sizes = Counter(question["family"] for question in questions_map.values())
    verdicts_by_family = defaultdict(list)
    for verdict in res:
        qid = verdict["task_id"]
        if qid not in questions_map:
            qid = re.sub(r"_pass\d+$", "", qid)
        family = questions_map[qid]["family"]
        verdicts_by_family[family].append(verdict)

    per_family = {}
    for family, size in sorted(family_sizes.items()):
        verdicts = verdicts_by_family[family]
        per_family[family] = compute_metrics(
            verdicts, size, len(verdicts), 0, pass_n_val=pass_n_val
        )
    return per_family


def _scan_result_files(run_dir):
    """
    函数功能：
        扫描运行目录下所有结果文件，返回文件路径集合。
        同时覆盖 success/ 和 failed/ 下的文件，用于检测新增数据。

    参数：
        run_dir (str): 运行结果目录路径。

    返回：
        set[str]: 所有 run_*.json 文件的绝对路径集合。
    """
    files = set()
    success_dir = os.path.join(run_dir, "success")
    failed_dir = os.path.join(run_dir, "failed")
    for target_dir in [success_dir, failed_dir]:
        if not os.path.isdir(target_dir):
            continue
        # 检测是否存在 pass@n 子目录结构
        subdirs = [
            d for d in os.listdir(target_dir)
            if os.path.isdir(os.path.join(target_dir, d)) and d.startswith("pass")
        ]
        if subdirs:
            for subdir in subdirs:
                sub_path = os.path.join(target_dir, subdir)
                for fp in glob_module.glob(os.path.join(sub_path, "run_*.json")):
                    files.add(os.path.abspath(fp))
        else:
            for fp in glob_module.glob(os.path.join(target_dir, "run_*.json")):
                files.add(os.path.abspath(fp))
    return files


async def run_evaluation(run_dir, data_dir, judge_model, api_key, base_url,
                         max_concurrent, system_prompt_name, repeat_times, pass_n):
    """
    函数功能：
        执行一次完整的评测流程，包括数据加载、Judge 判定、指标汇总和报告输出。
        支持断点续验证，已评测过的题目会自动跳过。

    参数：
        run_dir (str): 运行结果目录路径。
        data_dir (str): 原始题目数据目录路径。
        judge_model (str): Judge 模型名称。
        api_key (str): API 密钥。
        base_url (str): API 基础地址。
        max_concurrent (int): 最大并发数。
        system_prompt_name (str): 系统 prompt 名称。
        repeat_times (int): 重复次数。
        pass_n (int): pass@n 参数。

    返回：
        dict | None: 评测报告字典，无数据时返回 None。
    """
    if repeat_times != 1:
        raise ValueError("Score each trajectory once. Use --pass_n with independent inference attempts.")
    run_path = Path(run_dir)
    config_path = run_path / "runner_config.json"
    agent_config = {}
    if config_path.is_file():
        with config_path.open(encoding="utf-8") as f:
            agent_config = json.load(f).get("agent_config", {})
    model = agent_config.get("model_name") or run_path.name
    system_prompt_name = system_prompt_name or agent_config.get("system_prompt_name") or run_path.parent.name

    # 从 data/ 目录加载原始题目
    questions_map = load_questions_from_dir(data_dir)

    # 加载运行结果数据，若目录不存在则返回 None
    if not os.path.isdir(os.path.join(run_dir, "success")):
        print(f"[评测跳过] success 目录不存在: {os.path.join(run_dir, 'success')}")
        return None

    run_data, total_count = load_run_results(run_dir)
    if not run_data:
        print(f"[评测跳过] 无成功运行结果: {run_dir}")
        return None

    validate_run_questions(run_data, questions_map)
    failed_count = total_count - len(run_data)

    # 检测实际 pass_n（从数据中的 _pass_idx 字段推断）
    detected_pass_n = max((item.get("_pass_idx", 0) for item in run_data), default=0) + 1 if any("_pass_idx" in item for item in run_data) else 1
    actual_pass_n = max(pass_n, detected_pass_n)

    print(f"[数据加载] 题目数: {len(questions_map)}, 成功: {len(run_data)}, 失败: {failed_count}, 总任务数: {total_count}, 检测到 pass_n: {actual_pass_n}", flush=True)

    # 输出目录：与 infer.py 的路径结构对齐，将 runs 替换为 evals
    runs_root = next((p for p in run_path.parents if p.name == "runs"), None)
    evals_dir = runs_root.with_name("evals") / run_path.relative_to(runs_root) if runs_root else run_path
    os.makedirs(evals_dir, exist_ok=True)
    per_task_dir = os.path.join(evals_dir, "per_task")
    os.makedirs(per_task_dir, exist_ok=True)

    # 断点续验证：如果 per_task 中已有对应结果文件，则直接加载跳过 Judge
    # pass@n 模式下缓存文件名格式为 "{qid}_pass{idx}.json"
    res = []
    pending_items = []
    skip_count = 0
    task_keys = {}
    for item in run_data:
        qid = str(item.get("query_id", ""))
        pass_idx = item.get("_pass_idx", None)
        # 缓存文件名：pass@n 模式带 _pass{idx} 后缀，否则直接用 qid
        verdict_id = f"{qid}_pass{pass_idx}" if pass_idx is not None else qid
        task_keys[verdict_id] = (qid, pass_idx or 0)
        cache_name = f"{verdict_id}.json"
        cached_path = os.path.join(per_task_dir, cache_name)
        if os.path.exists(cached_path):
            with open(cached_path, encoding='utf-8') as f:
                cached_report = json.load(f)
            expected_answers = questions_map[qid]["answers"]
            if (str(cached_report.get("task_id", "")) != cache_name[:-5]
                    or _normalize_answers(cached_report.get("correct_answer")) != expected_answers):
                pending_items.append(item)
                continue
            cached_report["task_id"] = cache_name[:-5]
            if not cached_report.get("token_usage"):
                cached_report["token_usage"] = item.get("total_usage") or item.get("usage") or ''
            res.append(cached_report)
            skip_count += 1
        else:
            pending_items.append(item)
    if skip_count:
        print(f"[断点续验证] 跳过 {skip_count} 个已评测任务，剩余 {len(pending_items)} 个待评测")

    # 若全部已评测，也继续执行汇总逻辑
    if pending_items:
        semaphore = asyncio.Semaphore(max_concurrent)
        pbar = tqdm(total=len(pending_items), desc="评测进度", unit="task")

        async def _eval_with_semaphore(item, qid, cache_name):
            async with semaphore:
                try:
                    q_info = questions_map.get(qid, {})
                    question = q_info.get("question", "")
                    answers = q_info.get("answers", [])
                    result = await process_item(item, question, answers, judge_model, api_key, base_url, max_concurrent, per_task_dir, cache_name)
                    if result is not None:
                        return result
                except Exception as e:
                    pbar.write(f"Task failed with error: {e}")
                finally:
                    pbar.update(1)
            return None

        tasks = []
        for item in pending_items:
            qid = str(item.get("query_id", ""))
            pass_idx_item = item.get("_pass_idx", None)
            cache_name = f"{qid}_pass{pass_idx_item}" if pass_idx_item is not None else qid
            tasks.append(asyncio.create_task(_eval_with_semaphore(item, qid, cache_name)))

        results = await asyncio.gather(*tasks)
        pbar.close()
        for r in results:
            if r is not None:
                res.append(r)

    # 汇总评测指标
    total_questions = len(questions_map)
    actual_pass_n_val = actual_pass_n

    # 每个 pass 的单独指标
    per_pass_metrics = {}
    pass_groups = defaultdict(list)
    qid_groups = defaultdict(list)
    for verdict in res:
        qid, pass_idx = task_keys[verdict['task_id']]
        pass_groups[pass_idx].append(verdict)
        qid_groups[qid].append(verdict)

    pass_success_counts = Counter(item.get("_pass_idx", 0) for item in run_data)
    for pidx, pass_success in sorted(pass_success_counts.items()):
        pass_res = pass_groups[pidx]
        pass_metric = compute_metrics(
            pass_res, total_questions, pass_success, failed_count if actual_pass_n_val == 1 else 0
        )
        pass_cat_metrics = compute_per_category_metrics(pass_res, questions_map, pass_n_val=1)
        if pass_cat_metrics:
            pass_metric['per_category_metrics'] = pass_cat_metrics
            for family, metrics in pass_cat_metrics.items():
                print(f"[pass{pidx} {family}] {_format_accuracy(metrics)}", flush=True)
        per_pass_metrics[f"pass{pidx}"] = pass_metric
        if actual_pass_n_val > 1:
            print(f"[pass{pidx}] {_format_accuracy(pass_metric)}", flush=True)

    # 汇总指标：取 n 次 pass 中精度最高的那个
    pass_avg_metrics_total = None
    pass_std_metrics_total = None
    pass_avg_count = None
    if actual_pass_n_val > 1:
        best_pass_key = max(per_pass_metrics, key=lambda k: per_pass_metrics[k]['metrics_total'])
        best_metrics = per_pass_metrics[best_pass_key]

        # pass_avg：所有 pass 的 metrics_total 均值±标准差
        import statistics
        completed_passes = {k: v for k, v in per_pass_metrics.items() if v['total_nums'] - v['success_nums'] <= 20}
        pass_totals = [v['metrics_total'] for v in completed_passes.values()]
        pass_avg_metrics_total = statistics.mean(pass_totals) if pass_totals else None
        pass_std_metrics_total = statistics.stdev(pass_totals) if len(pass_totals) > 1 else (0.0 if pass_totals else None)
        pass_avg_count = len(pass_totals)
        if pass_avg_metrics_total is not None:
            print(f"[汇总] pass_avg: {pass_avg_metrics_total:.2f}% ± {pass_std_metrics_total:.2f}% (共 {pass_avg_count} 个 pass)", flush=True)
    else:
        best_metrics = per_pass_metrics["pass0"]

    # pass@n 聚合：按 qid 分组，任一次正确即判定该题通过
    pass_at_n_rate = None
    pass_at_n_detail = {}
    if actual_pass_n_val > 1:
        pass_count = 0
        for original_qid in questions_map:
            group = qid_groups[original_qid]
            n_correct = sum(item['acc'] == 1 for item in group)
            pass_count += n_correct > 0
            pass_at_n_detail[original_qid] = {
                "n_attempts": len(group),
                "n_correct": n_correct,
                "pass": n_correct > 0,
            }
        pass_at_n_rate = pass_count / total_questions if total_questions else 0

    report = {
        'model': model,
        'system_prompt_name': system_prompt_name,
        'data_dir': data_dir,
        'judge_model': judge_model,
        'repeat_times': repeat_times,
        'pass_n': actual_pass_n_val,
        **best_metrics,
        'pass_at_n_rate': pass_at_n_rate * 100 if pass_at_n_rate is not None else None,
        'pass_avg_metrics_total': pass_avg_metrics_total,
        'pass_std_metrics_total': pass_std_metrics_total,
        'pass_avg_count': pass_avg_count if actual_pass_n_val > 1 else None,
        'pass_avg_report': f"{pass_avg_metrics_total:.2f}±{pass_std_metrics_total:.2f}({pass_avg_count})" if pass_avg_metrics_total is not None else None,
        'per_pass_metrics': per_pass_metrics,
    }
    if actual_pass_n_val > 1:
        report['best_pass'] = best_pass_key
        report['pass_at_n_correct_nums'] = pass_count

    # 输出评测详情和汇总报告
    eval_details_path = os.path.join(evals_dir, "eval_details.jsonl")
    write_jsonl(res, eval_details_path)

    # pass@n 模式下额外输出聚合详情
    if actual_pass_n_val > 1 and pass_at_n_detail:
        pass_at_n_path = os.path.join(evals_dir, "pass_at_n_detail.json")
        with open(pass_at_n_path, 'w', encoding='utf-8') as f:
            json.dump(pass_at_n_detail, f, ensure_ascii=False, indent=2)

    report_path = os.path.join(evals_dir, "report.json")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    return report


def _format_accuracy(metrics):
    """Format full-set accuracy and the fraction of tasks with a verdict."""
    total = metrics['total_nums']
    valid = metrics['valid_nums']
    accuracy = metrics['metrics_total']
    correct = metrics.get('correct_nums', round(accuracy * total / 100))
    coverage = 100 * valid / total if total else 0
    return f"acc={correct}/{total} = {accuracy:.2f}%, coverage={valid}/{total} = {coverage:.2f}%"


def _print_accuracy_summary(report):
    """
    函数功能：
        评测完成后立即打印精度摘要，避免因输出缓冲导致精度信息延迟到程序退出才可见。

    参数：
        report (dict): run_evaluation 返回的评测报告字典。
    """
    prompt_name = report.get('system_prompt_name', '')
    model = report.get('model', '')
    pass_n = report.get('pass_n', 1)
    pass_at_n = report.get('pass_at_n_rate')

    parts = [_format_accuracy(report)]
    if report.get('best_pass'):
        parts.insert(0, f"best_pass={report['best_pass']}")
    if pass_n > 1 and pass_at_n is not None:
        if 'pass_at_n_correct_nums' in report:
            parts.append(f"pass@{pass_n}={report['pass_at_n_correct_nums']}/{report['total_nums']} = {pass_at_n:.2f}%")
        else:
            parts.append(f"pass@{pass_n}={pass_at_n:.2f}%")
    summary = f"[精度摘要] model={model}, prompt={prompt_name}, {', '.join(parts)}"
    print(summary, flush=True)


WATCH_INTERVAL = 10
IDLE_TIMEOUT_SECONDS = 30 * 60


async def watch_and_eval(run_dir, data_dir, judge_model, api_key, base_url,
                         max_concurrent, system_prompt_name, repeat_times, pass_n):
    """
    函数功能：
        持续监控目标文件夹，检测到新数据后自动触发评测，评测完成后保存最新指标。
        当 30 分钟内没有产生新的数据文件时，自动退出程序。

    参数：
        run_dir (str): 运行结果目录路径。
        data_dir (str): 原始题目数据目录路径。
        judge_model (str): Judge 模型名称。
        api_key (str): API 密钥。
        base_url (str): API 基础地址。
        max_concurrent (int): 最大并发数。
        system_prompt_name (str): 系统 prompt 名称。
        repeat_times (int): 重复次数。
        pass_n (int): pass@n 参数。
    """
    last_known_files = _scan_result_files(run_dir)
    last_change_time = time.time()
    print(f"[监控启动] 目录: {run_dir}, 初始文件数: {len(last_known_files)}, 空闲超时: {IDLE_TIMEOUT_SECONDS // 60} 分钟")

    # 启动时若已有数据，先执行一次评测
    if last_known_files:
        print("[评测触发] 检测到初始数据，开始评测...", flush=True)
        report = await run_evaluation(run_dir, data_dir, judge_model, api_key, base_url,
                             max_concurrent, system_prompt_name, repeat_times, pass_n)
        if report:
            _print_accuracy_summary(report)
            pass_n_val = report.get('pass_n', 1)
            if pass_n_val > 1:
                total_valid = sum(pm.get('valid_nums', 0) for pm in report.get('per_pass_metrics', {}).values())
                total_expected = report.get('total_nums', 0) * pass_n_val
            else:
                total_valid = report.get('valid_nums', 0)
                total_expected = report.get('total_nums', 0)
            if total_valid >= total_expected > 0:
                print(f"[监控退出] 已评测 {total_valid}/{total_expected} 条，全部完成，程序退出", flush=True)
                return
        last_change_time = time.time()

    while True:
        await asyncio.sleep(WATCH_INTERVAL)

        # 扫描当前所有结果文件
        current_files = _scan_result_files(run_dir)
        new_files = current_files - last_known_files

        if new_files:
            # 检测到新文件，更新状态并触发评测
            print(f"[评测触发] 发现 {len(new_files)} 个新文件，开始评测...", flush=True)
            last_known_files = current_files
            last_change_time = time.time()
            report = await run_evaluation(run_dir, data_dir, judge_model, api_key, base_url,
                                 max_concurrent, system_prompt_name, repeat_times, pass_n)
            if report:
                _print_accuracy_summary(report)
                pass_n_val = report.get('pass_n', 1)
                if pass_n_val > 1:
                    total_valid = sum(pm.get('valid_nums', 0) for pm in report.get('per_pass_metrics', {}).values())
                    total_expected = report.get('total_nums', 0) * pass_n_val
                else:
                    total_valid = report.get('valid_nums', 0)
                    total_expected = report.get('total_nums', 0)
                if total_valid >= total_expected > 0:
                    print(f"[监控退出] 已评测 {total_valid}/{total_expected} 条，全部完成，程序退出", flush=True)
                    break
        else:
            # 无新文件，检查是否超时
            idle_seconds = time.time() - last_change_time
            remaining = IDLE_TIMEOUT_SECONDS - idle_seconds
            if remaining <= 0:
                print(f"[监控退出] 已连续 {IDLE_TIMEOUT_SECONDS // 60} 分钟无新数据，程序退出")
                break
            elif remaining <= 60:
                # 最后 1 分钟内每轮打印倒计时
                print(f"[监控等待] 无新数据，{remaining:.0f} 秒后退出...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CruxSearch answers as inference results arrive.")
    parser.add_argument('--run_dir', type=str, required=True,
                        help='Inference run directory')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='原始题目数据目录路径（包含逐条 JSON 文件），不指定则使用 data/')
    parser.add_argument('--system_prompt_name', type=str, default=None,
                        help='System prompt name (default: read from the inference run)')
    parser.add_argument('--repeat_times', type=int, default=1, choices=[1],
                        help='Score each trajectory once. For repeated inference, use --pass_n.')
    parser.add_argument('--pass_n', type=int, default=1,
                        help='pass@n 参数，与推理时 --pass_n 保持一致（默认 1）')
    parser.add_argument('--judge_model', type=str, default=os.getenv("JUDGE_MODEL"), required=not os.getenv("JUDGE_MODEL"))
    parser.add_argument('--max_workers', type=int, default=int(os.getenv("MAX_CONCURRENT", "20")))
    parser.add_argument('--api_key', type=str, default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument('--base_url', type=str, default=os.getenv("LITELLM_URL", ""))

    args = parser.parse_args()

    last_dir = Path(args.run_dir).name
    pass_n_match = re.search(r'pass@(\d+)', last_dir, re.IGNORECASE)
    if pass_n_match:
        auto_pass_n = int(pass_n_match.group(1))
        if args.pass_n != 1 and args.pass_n != auto_pass_n:
            print(f"[警告] 命令行 --pass_n={args.pass_n} 与目录名推断 pass@{auto_pass_n} 不一致，使用目录名推断值", flush=True)
        pass_n = auto_pass_n
    else:
        pass_n = args.pass_n

    # 自动推断题目数据目录
    if args.data_dir is None:
        args.data_dir = DATA_DIR

    print(f"[评测配置] 数据目录: {args.data_dir}, 运行目录: {args.run_dir}, Judge模型: {args.judge_model}, pass_n: {pass_n}")

    # 启动持续监控评测
    asyncio.run(watch_and_eval(
        run_dir=args.run_dir,
        data_dir=args.data_dir,
        judge_model=args.judge_model,
        api_key=args.api_key,
        base_url=args.base_url,
        max_concurrent=args.max_workers,
        system_prompt_name=args.system_prompt_name,
        repeat_times=args.repeat_times,
        pass_n=pass_n,
    ))
