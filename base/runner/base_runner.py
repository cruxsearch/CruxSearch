from __future__ import annotations

import asyncio
import glob
import json
import logging
import os
from dataclasses import dataclass, fields
from datetime import datetime
from typing import List, Any, Optional, Union

import tqdm
from PIL.Image import Image

from base.agent.mm_react_agent import AgentConfig
from base.agent.trace import TraceItem
from base.utils import logger
from base.utils import pricing
from base.agent.mm_react_agent import ImageInput


@dataclass
class RunnerConfig:
    agent_config: AgentConfig
    output_root_dir: str = "runs/"
    output_dir_suffix: str = ""
    output_dir_subdir: str = ""

    max_concurrent: int = 20
    pass_idx: int = -1
    pass_num: int = -1


class BaseRunner:
    def __init__(self, runner_config: RunnerConfig) -> None:
        self.config = runner_config
        # 构造输出目录：runs/{system_prompt_name}/{model}_{suffix}/{subdir}
        model_dir = self.config.agent_config.model_name + "_" + self.config.output_dir_suffix if self.config.output_dir_suffix else self.config.agent_config.model_name
        self.output_dir = os.path.join(self.config.output_root_dir,
                                       self.config.agent_config.system_prompt_name,
                                       model_dir,
                                       )
        if self.config.output_dir_subdir:
            self.output_dir = os.path.join(self.output_dir, self.config.output_dir_subdir)
        os.makedirs(self.output_dir, exist_ok=True)

        self.logger = logger.init_logger(log_dir=self.output_dir)

        # Use the larger of the runner and model concurrency settings.
        if self.config.agent_config.llm_max_concurrency > self.config.max_concurrent:
            self.logger.info(
                f"Agent LLM Max Concurrency larger than runner max concurrency, use agent's value | max_concurrent:{self.config.max_concurrent} -> {self.config.agent_config.llm_max_concurrency}")
            self.config.max_concurrent = self.config.agent_config.llm_max_concurrency
        else:
            self.logger.info(
                f"Runner Max Concurrency larger than agent's LLM max concurrency | llm_max_concurrency:{self.config.agent_config.llm_max_concurrency} -> {self.config.max_concurrent}")
            self.config.agent_config.llm_max_concurrency = self.config.max_concurrent

        self.config.agent_config.output_dir = self.output_dir
        self._save_config(self.output_dir, self.config)

    def _create_agent(self, agent_config: AgentConfig, logger_instance):
        """创建 agent 实例，子类可覆盖以使用不同的 Agent 类型"""
        raise NotImplementedError

    def _get_completed_task_ids(self, pass_idx: int | None = None) -> set[str]:
        """
        扫描输出目录中已完成的 task_id，用于断点续跑，支持 pass{i}/ 子目录结构。

        参数：
            pass_idx: 指定扫描某个 pass 子目录；None 时根据 config 决定扫描范围。
        """
        completed = set()

        def _scan_dir(scan_dir: str):
            if not os.path.isdir(scan_dir):
                return
            for fp in glob.glob(os.path.join(scan_dir, "run_id*_*.json")):
                basename = os.path.basename(fp)
                try:
                    if not basename.startswith("run_id"):
                        continue
                    rest = basename[len("run_id"):]
                    id_part = rest.split("_retry")[0]
                    if id_part:
                        completed.add(id_part)
                except (IndexError, ValueError):
                    continue

        success_dir = os.path.join(self.output_dir, "success")
        # 优先使用显式指定的 pass_idx
        if pass_idx is not None and pass_idx >= 0:
            _scan_dir(os.path.join(success_dir, f"pass{pass_idx}"))
        elif self.config.pass_idx >= 0:
            # Scan the pass selected by the runner.
            _scan_dir(os.path.join(success_dir, f"pass{self.config.pass_idx}"))
        elif self.config.pass_num > 1:
            # 合并调度模式：扫描所有 pass 子目录
            for p in range(self.config.pass_num):
                _scan_dir(os.path.join(success_dir, f"pass{p}"))
        else:
            # Single-pass runs write directly to success/.
            _scan_dir(success_dir)
        return completed

    def _save_config(self, output_dir: str, config: RunnerConfig) -> None:
        """Save the settings used to reproduce the run."""
        config_path = os.path.join(output_dir, "runner_config.json")
        agent_config_dict = {
            f.name: getattr(config.agent_config, f.name)
            for f in fields(config.agent_config)
            if f.name not in {"api_key", "base_url"}
        }
        config_dict = {
            "output_root_dir": config.output_root_dir,
            "output_dir_suffix": config.output_dir_suffix,
            "output_dir_subdir": config.output_dir_subdir,
            "max_concurrent": config.max_concurrent,
            "pass_idx": config.pass_idx,
            "agent_config": agent_config_dict,
        }
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        self.logger.info(f"Saved runner config to {config_path}")

    def save_trace(self,
                   output_dir: str,
                   trace_list: List[TraceItem],
                   query_id: Union[str, int],
                   config: RunnerConfig,
                   failed: bool,
                   logger: logging.Logger,
                   failure_reason: Optional[str] = None,
                   finish_reason: Optional[str] = None,
                   turn_num: Optional[int] = None,
                   retry_idx: int = 0,
                   ctx_status: Optional[dict] = None,
                   total_usage: Optional[dict] = None,
                   conversation_history: Optional[list] = None,
                   **kwargs,
                   ):
        pass_idx = kwargs.get("pass_idx", None)
        # 确定实际的 pass_idx：优先使用显式传入的 pass_idx，否则使用 config 中的值
        effective_pass_idx = pass_idx if pass_idx is not None else config.pass_idx

        # 根据 failed/success 保存到不同子目录，pass_idx >= 0 时保存到 pass{i}/ 子目录
        status = "failed" if failed else "success"
        sub_dir = os.path.join(output_dir, status)
        if effective_pass_idx >= 0:
            sub_dir = os.path.join(sub_dir, f"pass{effective_pass_idx}")
        os.makedirs(sub_dir, exist_ok=True)

        tool_call_counts: dict[str, int] = {}
        for item in trace_list:
            if item.type == "tool_call" and item.tool_name:
                name = item.tool_name
                tool_call_counts[name] = tool_call_counts.get(name, 0) + 1

        # 费用统计：按 model_price.yaml 把本样本累计的 token 折算成美元
        cost_info = self._compute_cost(total_usage, [item.ctx_status for item in trace_list])

        metadata = {
            "model": config.agent_config.model_name,
            "output_dir": sub_dir,
        }

        filename = os.path.join(sub_dir, f"run_id{query_id}_retry{retry_idx}.json")
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "metadata": metadata,
                    "query_id": query_id,
                    "success": not failed,
                    "failure_reason": failure_reason if failed else None,
                    "finish_reason": finish_reason,
                    "turn_num": turn_num,
                    "tool_call_counts": tool_call_counts,
                    "ctx_status": ctx_status,
                    "total_usage": total_usage,
                    "cost": cost_info,
                    "timestamp": datetime.now().isoformat(),
                    "result": [item.to_dict() for item in trace_list],
                },
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

        if failed:
            logger.error(f"Saved [FAILED] sentinel to {filename} | tool call counts: {tool_call_counts} | {pricing.dumps_cost(cost_info)}")
        else:
            logger.info(F"Saved response to {filename} | tool call counts:{tool_call_counts} | {pricing.dumps_cost(cost_info)}")

        # 单独保存 conversation_history 到 conversation 目录，pass_idx >= 0 时保存到 conversation/pass{i}/
        if not failed and conversation_history is not None:
            conv_dir = os.path.join(output_dir, "conversation")
            if effective_pass_idx >= 0:
                conv_dir = os.path.join(conv_dir, f"pass{effective_pass_idx}")
            os.makedirs(conv_dir, exist_ok=True)
            conv_filename = os.path.join(conv_dir, f"run_id{query_id}_retry{retry_idx}.json")
            with open(conv_filename, "w", encoding="utf-8") as f:
                json.dump(conversation_history, f, indent=2, ensure_ascii=False, default=str)

    def _compute_cost(self, total_usage: Optional[dict], ctx_statuses: Optional[list] = None) -> Optional[dict]:
        """
        函数功能：
            按 base/model_price.yaml 计算单个样本的费用明细。

        参数：
            total_usage (dict | None): agent 累计的 usage（init_total_usage 结构）。
            ctx_statuses (list | None): 各轮 ctx_status，用于取单次请求最大 prompt_token
                作为价格档位参考；缺失时退化为累计 prompt_tokens。

        返回：
            dict | None: compute_cost 的费用明细；usage 为空或模型未配置价格时返回 None。
        """
        if not total_usage:
            return None
        try:
            reference_tokens = pricing.extract_peak_prompt_tokens(ctx_statuses or [])
            cost_info = pricing.compute_cost(
                model_name=self.config.agent_config.model_name,
                total_usage=total_usage,
                reference_tokens=reference_tokens or None,
            )
            if cost_info is None:
                self.logger.warning(
                    f"Model {self.config.agent_config.model_name} not found in price table, "
                    f"cost will be recorded as null"
                )
            return cost_info
        except Exception as E:
            # 费用统计属于旁路信息，不能因为价格表问题打断评测
            self.logger.warning(f"Failed to compute cost: {E}")
            return None

    def _collect_run_files(self) -> list[str]:
        """
        函数功能：
            收集输出目录下所有已落盘的轨迹文件（success/ 与 failed/，含 pass{i}/ 子目录）。

        返回：
            list[str]: run_id*.json 文件路径列表。
        """
        files: list[str] = []
        for status in ("success", "failed"):
            base = os.path.join(self.output_dir, status)
            if not os.path.isdir(base):
                continue
            files.extend(glob.glob(os.path.join(base, "**", "run_id*.json"), recursive=True))
        return sorted(files)

    def write_usage_summary(self) -> dict:
        """
        函数功能：
            汇总输出目录下所有轨迹的费用与 token 用量，写入 output_dir/usage.json。

            以磁盘上的轨迹文件为准而不是内存累计，这样断点续跑、多次分批调用
            run_batch 时统计的仍是整个输出目录的完整花费；失败的尝试也计入，
            因为那部分 token 同样被真实消耗了。

        返回：
            dict: 写入 usage.json 的汇总内容。
        """
        samples = []
        for path in self._collect_run_files():
            status = "success" if os.sep + "success" + os.sep in path else "failed"
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as E:
                self.logger.warning(f"Failed to read trace for usage summary: {path} | {E}")
                continue
            samples.append({
                "status": status,
                "total_usage": data.get("total_usage"),
                # 旧轨迹没有 cost 字段，用其 total_usage 现算一次
                "cost": data.get("cost") or self._compute_cost(data.get("total_usage"), [data.get("ctx_status")]),
            })

        summary = pricing.summarize_costs(samples)
        summary.update({
            "model": self.config.agent_config.model_name,
            "system_prompt_name": self.config.agent_config.system_prompt_name,
            "output_dir": self.output_dir,
            "price_file": "base/model_price.yaml",
            "generated_at": datetime.now().isoformat(),
        })

        usage_path = os.path.join(self.output_dir, "usage.json")
        with open(usage_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        self.logger.info(
            f"Usage summary written to {usage_path} | samples: {summary['num_samples']} | "
            f"tokens: {summary['tokens']} | cost: ${summary['cost']['total']:.6f}"
        )
        return summary

    async def run_single_task(
            self,
            question: str,
            images: List[ImageInput],
            task_id: str | None = None,
            pass_idx: int | None = None,
    ):
        """
        启动单个多模态agent推理任务

        Args:
            question: 问题文本
            images: 图片，支持URL字符串、PIL Image、或它们的列表
            task_id: 任务标识符，用于轨迹文件命名
            pass_idx: pass@n 的 pass 索引，用于路由输出到 pass{i}/ 子目录；
                      None 时使用 config.pass_idx
        """
        raise NotImplementedError

    async def run_batch(
            self,
            questions: list[dict],
            max_concurrent: int | None = None,
            resume: bool = True,
            stagger_delay: float = 1.0,
    ) -> List:
        """
        批量并行运行多个任务，支持断点续跑。
        支持 pass@n 合并调度：任务 dict 中可携带 _pass_idx 字段，
        该字段会传递给 run_single_task，用于路由输出到对应的 pass{i}/ 子目录。

        Args:
            questions: 任务列表，每个任务为 dict，包含 question, images(可选), id(可选), _pass_idx(可选)
            max_concurrent: 最大并发数
            resume: 是否跳过已完成的任务（断点续跑）
            stagger_delay: 任务启动间隔（秒），每个任务启动错开 stagger_delay 秒，
                           避免所有任务同时发起 LLM 请求导致限流
        """
        concurrency = max(max_concurrent or self.config.max_concurrent, self.config.agent_config.llm_max_concurrency)
        self.logger.info(f"开始批量推理，最大并发数: {concurrency}")
        semaphore = asyncio.Semaphore(concurrency)

        pending = questions
        if resume:
            # 判断是否为合并调度模式（任务携带 _pass_idx）
            has_pass_idx = any(t.get("_pass_idx") is not None for t in questions)
            if has_pass_idx:
                # 合并调度模式：按 pass 维度收集已完成任务
                completed_map: dict[int, set[str]] = {}
                for t in questions:
                    pidx = t.get("_pass_idx", 0)
                    if pidx not in completed_map:
                        completed_map[pidx] = self._get_completed_task_ids(pass_idx=pidx)
                pending = [
                    t for t in questions
                    if str(t.get("id", "")) not in completed_map.get(t.get("_pass_idx", 0), set())
                ]
            else:
                completed_ids = self._get_completed_task_ids()
                if completed_ids:
                    self.logger.info(f"断点续跑: 跳过 {len(completed_ids)} 个已完成任务")
                pending = [
                    t for t in questions
                    if str(t.get("id", "")) not in completed_ids
                ]
            skipped = len(questions) - len(pending)
            if skipped:
                self.logger.info(f"跳过 {skipped} 个已完成任务，剩余 {len(pending)} 个待执行")

        async def _run_with_semaphore(task: dict):
            async with semaphore:
                images = []
                if len(task.get("img_url", [])) != len(task.get("img_base64", [])):
                    raise ValueError("img_url and img_base64 must have the same length")

                for img_url, img_base_64 in zip(task.get("img_url"), task.get("img_base64")):
                    image_input = ImageInput(
                        img_url=img_url,
                        img_base64=img_base_64
                    )
                    images.append(image_input)
                task_pass_idx = task.get("_pass_idx")
                self.logger.debug(f"start task:{task.get('id')} | pass:{task_pass_idx}")
                return await self.run_single_task(
                    question=task["question"],
                    images=images,
                    task_id=task.get("id"),
                    pass_idx=task_pass_idx,
                )

        tasks = [
            asyncio.ensure_future(_run_with_semaphore(task))
            for task in pending
        ]
        with tqdm.tqdm(total=len(tasks), desc="Queries", unit="query") as pbar:
            for completed_task in asyncio.as_completed(tasks):
                await completed_task
                pbar.update(1)

        # 批末汇总整个输出目录的费用，写入 usage.json
        try:
            self.write_usage_summary()
        except Exception as E:
            self.logger.warning(f"Failed to write usage summary: {E}")
