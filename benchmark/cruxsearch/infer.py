"""Load CruxSearch questions and images for batch inference."""
import argparse
import base64
import json
import os

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
META_FILES = {"dataset_info.json", "state.json"}

MIME_MAP = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".png": "image/png", ".gif": "image/gif",
    ".webp": "image/webp",
}


def _image_to_base64(image_path: str) -> str | None:
    if not os.path.isfile(image_path):
        return None
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    ext = os.path.splitext(image_path)[1].lower()
    mime = MIME_MAP.get(ext, "image/jpeg")
    return f"data:{mime};base64,{b64}"


def add_extra_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Path to directory containing sample JSON files "
                             "(default: data/)")
    parser.add_argument("--image_root", type=str, default=None,
                        help="Root directory for resolving image paths in JSON samples. "
                             "By default, image paths are resolved relative to the data_dir.")


def _normalize_answers(raw_answer) -> list[str]:
    """将 answer 字段统一规范化为字符串列表（兼容字符串与列表两种写法）。"""
    if isinstance(raw_answer, str):
        return [raw_answer] if raw_answer else []
    if isinstance(raw_answer, list):
        return [str(a) for a in raw_answer if a]
    return []


def _build_task(item: dict, image_root: str | None, data_dir: str, task_id: str) -> dict | None:
    """将单条题目数据（逐条 JSON 或 JSONL 一行）转换为推理任务字典。"""
    question = item.get("question")
    if not question:
        return None

    img_base64s = []
    img_urls = []
    img_list = item.get("imgs") or item.get("images") or []
    for img_src in img_list:
        if not img_src:
            continue

        # 去除 ./ 前缀，统一路径格式
        img_src_clean = img_src.lstrip("./").lstrip("/")

        if os.path.isabs(img_src):
            full_path = img_src
        elif image_root:
            full_path = os.path.join(image_root, img_src_clean)
        else:
            # Image paths are relative to the task directory.
            full_path = os.path.join(data_dir, img_src_clean)

        # 备用路径：直接用 image_root 下的文件名
        if not os.path.isfile(full_path) and image_root:
            filename = os.path.basename(img_src)
            alt_path = os.path.join(image_root, filename)
            if os.path.isfile(alt_path):
                full_path = alt_path

        if os.path.isfile(full_path):
            b64_uri = _image_to_base64(full_path)
            if b64_uri:
                img_base64s.append(b64_uri)
                img_urls.append(full_path)
            else:
                img_urls.append(full_path)
                img_base64s.append(full_path)
        else:
            if img_src.startswith(("http://", "https://")):
                img_urls.append(img_src)
                img_base64s.append(img_src)
            else:
                print(f"[WARN] Image not found: {full_path} (src: {img_src})")

    answers = _normalize_answers(item.get("answer", []))

    return {
        "id": task_id,
        "question": question,
        "img_url": img_urls,
        "img_base64": img_base64s,
        "answers": answers,
        "domain": item.get("format", ""),
        "level": "",
        "checklist": [],
    }


def load_tasks(data_dir: str | None = None, image_root: str | None = None, **kwargs) -> list[dict]:
    data_dir = data_dir or DATA_DIR
    tasks = []

    jsonl_files = sorted(
        f for f in os.listdir(data_dir)
        if f.endswith(".jsonl")
    )
    if jsonl_files:
        for jsonl_file in jsonl_files:
            jsonl_path = os.path.join(data_dir, jsonl_file)
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        print(f"[WARN] 跳过无法解析的 JSONL 行: {jsonl_file}:{line_idx}")
                        continue
                    # 优先使用 query_id 作为任务 ID，与评测端 qid 对齐
                    task_id = item.get("query_id") or f"{jsonl_file.rsplit('.', 1)[0]}_{line_idx}"
                    task = _build_task(item, image_root, data_dir, str(task_id))
                    if task:
                        tasks.append(task)
        return tasks

    json_files = sorted(
        f for f in os.listdir(data_dir)
        if f.endswith(".json") and f not in META_FILES
    )

    for json_file in json_files:
        json_path = os.path.join(data_dir, json_file)
        with open(json_path, "r", encoding="utf-8") as f:
            item = json.load(f)

        task_id = json_file.rsplit(".", 1)[0]
        task = _build_task(item, image_root, data_dir, task_id)
        if task:
            tasks.append(task)

    return tasks


if __name__ == "__main__":
    from benchmark.common import run_main
    run_main(__file__)
