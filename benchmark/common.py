"""Configure and run batch inference for CruxSearch."""
import argparse
import asyncio
import importlib
import json
import os

from base.runner.mm_runner import MMRunner, RunnerConfig
from base.agent.mm_react_agent import AgentConfig


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """
    函数功能：
        向参数解析器添加所有 benchmark 共用的通用参数。

    参数：
        parser (argparse.ArgumentParser): 待扩展的参数解析器实例。
    """
    parser.add_argument("--output_dir", type=str, default="runs/",
                        help="输出根目录")
    parser.add_argument("--output_dir_suffix", type=str, default="",
                        help="输出目录后缀")
    parser.add_argument("--max_concurrent", type=int, default=20,
                        help="最大并发任务数")
    parser.add_argument("--tool_max_concurrent", type=int, default=None,
                        help="工具的最大并发任务数")
    parser.add_argument("--model", type=str, default=os.getenv("MODEL_NAME"), required=not os.getenv("MODEL_NAME"),
                        help="模型名称")
    parser.add_argument("--api_key", type=str, default=None,
                        help="API 密钥，不指定则从环境变量 OPENAI_API_KEY 读取")
    parser.add_argument("--base_url", type=str, default=None,
                        help="API 基础地址，不指定则从环境变量 LITELLM_URL 读取")
    parser.add_argument("--system_prompt_name", type=str, default="SYSTEM_PROMPT_MULTIMODAL",
                        help="系统 prompt 模板名称")
    parser.add_argument("--query_prompt_name", type=str, default="QUERY_TEMPLATE_PLAIN",
                        help="用户 query prompt 模板名称")
    parser.add_argument("--max_iterations", type=int, default=30,
                        help="Agent 最大迭代轮次")
    parser.add_argument("--tool_image_output_mode", type=str, default="user_message",
                        choices=["embed", "user_message"],
                        help="工具返回图片的输出模式")
    parser.add_argument("--presence_penalty", type=float, default=None,
                        help="模型生成的 presence_penalty 参数")
    parser.add_argument("--limit", type=int, default=None,
                        help="Run only the task at this zero-based index")
    parser.add_argument("--image_max_long_side", type=int, default=1024,
                        help="输入图片最长边缩放目标像素大小")
    parser.add_argument("--preserve_thinking", type=lambda x: x.lower() not in ("false", "0", "no"), default=True,
                        help="是否启用 preserve_thinking（默认 True）")
    parser.add_argument("--enable_thinking", type=lambda x: x.lower() not in ("false", "0", "no"), default=True,
                        help="是否启用 enable_thinking（默认 True）")
    parser.add_argument("--extra_body", type=str, default=None,
                        help="模型调用额外参数，JSON dict 格式，如 '{\"key\":\"value\"}'")
    parser.add_argument("--max_completion_tokens", type=int, default=None,
                        help="模型生成的最大 completion tokens 数")
    parser.add_argument("--temperature", type=float, default=None,
                        help="模型生成的 temperature 参数")
    parser.add_argument("--top_p", type=float, default=None,
                        help="模型生成的 top_p 参数")
    parser.add_argument("--compact_threshold", type=int, default=0,
                        help="上下文 token 超限截断阈值，大于0时启用截断策略（默认0不启用）")
    parser.add_argument("--context_exhausted_action", type=str, default="error",
                        choices=["error", "force_answer"],
                        help="上下文超限处理策略：force_answer=不改动历史，仅在上下文末尾"
                             "追加强答提示并禁用工具，强制模型基于已有信息作答；"
                             "error=结束本次推理（默认）")
    parser.add_argument("--thinking_budget", type=int, default=None,
                        help="思考 token 预算，不指定则用服务端默认策略；最终合入 extra_body 透传")
    parser.add_argument("--pass_n", type=int, default=-1,
                        help="pass@n 参数，每个任务推理 n 次（默认运行一次）")
    parser.add_argument("--return_thumbnail", type=lambda x: x.lower() not in ("false", "0", "no"), default=True,
                        help="图搜相关工具是否优先返回缩略图，默认为True")


def build_parser(bm_module) -> argparse.ArgumentParser:
    """
    函数功能：
        构建完整的命令行参数解析器，先注册通用参数，再调用 benchmark 模块的 add_extra_args。

    参数：
        bm_module: benchmark 模块对象，需包含可选的 add_extra_args 函数。

    返回：
        argparse.ArgumentParser: 配置完成的解析器实例。
    """
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    # benchmark 特有参数
    if hasattr(bm_module, "add_extra_args"):
        bm_module.add_extra_args(parser)
    return parser


def build_agent_config(args) -> AgentConfig:
    """
    函数功能：
        根据命令行参数构造 AgentConfig 实例。

    参数：
        args: argparse 解析后的参数命名空间。

    返回：
        AgentConfig: 配置好的 Agent 实例参数。
    """
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    base_url = args.base_url or os.environ.get("LITELLM_URL", "")
    extra_body = {}
    preserve_thinking = args.preserve_thinking
    enable_thinking = args.enable_thinking
    if preserve_thinking:
        extra_body["preserve_thinking"] = True
    if enable_thinking:
        extra_body["enable_thinking"] = True

    thinking_budget = args.thinking_budget
    if thinking_budget is not None:
        extra_body["thinking_budget"] = thinking_budget

    if args.extra_body:
        try:
            parsed = json.loads(args.extra_body)
        except json.JSONDecodeError:
            import ast
            parsed = ast.literal_eval(args.extra_body)
        if not isinstance(parsed, dict):
            raise ValueError(f"extra_body 必须为 JSON dict 格式，当前类型: {type(parsed).__name__}")
        extra_body.update(parsed)
    print(f"[AgentConfig][extra_body]:{json.dumps(extra_body, indent=4)}")
    return AgentConfig(
        model_name=args.model,
        api_key=api_key,
        base_url=base_url,
        system_prompt_name=args.system_prompt_name,
        query_prompt_name=args.query_prompt_name,
        max_iterations=args.max_iterations,
        tool_image_output_mode=args.tool_image_output_mode,
        presence_penalty=args.presence_penalty,
        image_max_long_side=args.image_max_long_side,
        extra_body=extra_body,
        max_completion_tokens=args.max_completion_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        compact_threshold=args.compact_threshold,
        context_exhausted_action=getattr(args, "context_exhausted_action", "force_answer"),
        llm_max_concurrency=args.max_concurrent,
        tool_max_concurrency=args.tool_max_concurrent if args.tool_max_concurrent else min(args.max_concurrent * 4, 80),
        return_thumbnail=args.return_thumbnail,
    )


def build_runner_config(args) -> RunnerConfig:
    """
    函数功能：
        根据命令行参数构造 RunnerConfig 实例。
        benchmark 可覆盖此函数以自定义 output_root_dir 等字段。

    参数：
        args: argparse 解析后的参数命名空间。

    返回：
        RunnerConfig: 配置好的 Runner 实例参数。
    """
    return RunnerConfig(
        agent_config=build_agent_config(args),
        output_root_dir=args.output_dir,
        output_dir_suffix=args.output_dir_suffix,
        max_concurrent=args.max_concurrent,
    )


async def _run(bm_module, args):
    """
    函数功能：
        核心异步推理流程：加载任务 → 构造 Runner → 批量执行。
        支持 pass@n：当 pass_n > 1 时，将所有 pass 的任务合并为统一任务池，
        共享并发信号量调度，避免 pass 间串行等待导致并发浪费。
        每个任务 dict 携带 _pass_idx 字段，由 Runner 路由输出到对应的 pass{i}/ 子目录。

    参数：
        bm_module: benchmark 模块对象，需包含 load_tasks 函数。
        args: argparse 解析后的参数命名空间。

    返回：
        str: 推理结果输出目录的完整路径（run_dir）。
    """
    pass_n = getattr(args, "pass_n", -1) or -1

    # 支持 benchmark 覆盖 build_runner_config
    if hasattr(bm_module, "build_runner_config"):
        base_runner_config = bm_module.build_runner_config(args)
    else:
        base_runner_config = build_runner_config(args)
    base_runner_config.pass_num = pass_n
    # 将所有参数传给 load_tasks，各 benchmark 按需取用
    tasks = bm_module.load_tasks(**vars(args))
    if args.limit is not None:
        tasks = tasks[args.limit:args.limit + 1]

    runner_cls = getattr(bm_module, "get_runner_class", lambda: MMRunner)()

    if pass_n >= 1:
        # 合并调度模式：展开所有 pass 的任务，每个任务携带 _pass_idx
        all_tasks = []
        for pass_idx in range(pass_n):
            for t in tasks:
                task_copy = dict(t)
                task_copy["_pass_idx"] = pass_idx
                all_tasks.append(task_copy)
        # pass_idx=-1 表示由任务级别的 _pass_idx 控制路由
        runner_config = RunnerConfig(
            agent_config=base_runner_config.agent_config,
            output_root_dir=base_runner_config.output_root_dir,
            output_dir_suffix=base_runner_config.output_dir_suffix,
            output_dir_subdir=base_runner_config.output_dir_subdir,
            max_concurrent=base_runner_config.max_concurrent,
            pass_idx=-1,
            pass_num=pass_n
        )
        runner = runner_cls(runner_config)
        runner.logger.info(f"Loaded {len(all_tasks)} tasks ({pass_n} passes × {len(tasks)}) | runner: {runner_cls.__name__}")
        runner.logger.info(f"\n[pass@{pass_n}] 合并 {pass_n} 次 × {len(tasks)} 条任务 = {len(all_tasks)} 条，统一并发调度\n")
        await runner.run_batch(all_tasks, max_concurrent=args.max_concurrent)
        runner.logger.info(f"All {pass_n} passes completed.")
        runner.logger.info(f"\n[pass@{pass_n}] 全部 {pass_n} 次推理完成")
        return runner.output_dir
    else:
        # Single run without pass subdirectories.
        runner = runner_cls(base_runner_config)
        runner.logger.info(f"Loaded {len(tasks)} tasks | runner: {runner_cls.__name__}")
        await runner.run_batch(tasks, max_concurrent=args.max_concurrent)
        return runner.output_dir


def run_main(bm_file: str) -> str:
    """
    函数功能：
        各 benchmark infer.py 的统一入口，解析参数并启动推理流程。

    参数：
        bm_file (str): 调用方文件的 __file__，用于动态定位 benchmark 模块。

    返回：
        str: 推理结果输出目录的完整路径（run_dir）。

    使用方式：
        # 在 benchmark/xxx/infer.py 末尾写：
        if __name__ == "__main__":
            run_main(__file__)
    """
    # 根据 bm_file 推导模块路径并 import，以获取 load_tasks / add_extra_args 等
    rel_path = os.path.relpath(bm_file, os.path.join(os.path.dirname(__file__), ".."))
    module_name = rel_path.replace(os.sep, ".").rsplit(".", 1)[0]
    bm_module = importlib.import_module(module_name)

    parser = build_parser(bm_module)
    args = parser.parse_args()
    run_dir = asyncio.run(_run(bm_module, args))
    return run_dir
