import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import logging
import traceback

from base.llm_client.create_client import create_llm_client
from base.tools.tool_registry import ToolRegistry
from base.tools.web_fetch_and_summary import WebSearcherAndFetchTool
from base.tools.text_image_search_index import VLWebSearcherAndFetchTool
from base.agent.trace import TraceItem, ReactLoopResult
from base.agent.context_manager import ContextManager
from base.agent.usage_stats import init_total_usage, accumulate_usage
from base.agent.tool_error_tracker import update_tool_error_count
from base.exception_type import ContextExhaustedError, InsufficientBalanceError
from base.utils.image_process import resize_base64_image
from base.agent.mm_react_agent import MMSearchAgent, MMSearchInput, AgentConfig
from base.tools.answer_check import check_answer


class MMSearchIndexAgent(MMSearchAgent):
    """
    url使用index替换的多模态搜索Agent。

    与父类 MMSearchAgent 的区别：
    - 用户输入中不再显式写入图片的 image_url 链接，
      而是使用 image_index（如 image_0、image_1）的格式引用图片；
    - LLM 在工具调用时通过 image_index 参数指定操作哪张图片，
      execute_tools 会自动将 image_index 转换回实际的 image_url。
    """

    def __init__(self,
                 agent_config: AgentConfig,
                 logger: logging.Logger) -> None:
        self.config = agent_config
        self.llm = create_llm_client(model=self.config.model_name,
                                     api_key=self.config.api_key,
                                     base_url=self.config.base_url,
                                     logger=logger,
                                     temperature=self.config.temperature,
                                     top_p=self.config.top_p,
                                     presence_penalty=self.config.presence_penalty,
                                     timeout=self.config.timeout,
                                     max_parallel=self.config.llm_max_concurrency,
                                     max_retries=self.config.max_runner_retries,
                                     max_completion_tokens=self.config.max_completion_tokens
                                     )
        self.logger = logger

        self.tool_registry = ToolRegistry()
        # 注册nlp_web_search工具
        self.web_searcher_tool = WebSearcherAndFetchTool(
            web_search_url=os.getenv("WEB_SEARCH_URL", ""),
            web_fetch_url=os.getenv("WEB_FETCH_URL", ""),
            web_fetch_and_summary_url=os.getenv("WEB_FETCH_AND_SUMMARY_URL", ""),
            max_retry=3,
            max_concurrency=self.config.tool_max_concurrency,
            logger=self.logger,
            use_cache=False,
            retry_interval=3.0
        )
        self.tool_registry.register_plugin(self.web_searcher_tool)
        # 注册vl_web_search工具
        self.vl_web_searcher_tool = VLWebSearcherAndFetchTool(
            text_to_image_web_search_url=os.getenv("TEXT_TO_IMAGE_SEARCH_URL", ""),
            image_to_image_web_search_url=os.getenv("IMAGE_TO_IMAGE_SEARCH_URL", ""),
            find_image_in_page_url=os.getenv("IMAGE_FIND_URL", ""),
            image_crop_url=os.getenv("IMAGE_CROP_SEARCH_URL", ""),
            upload_image_url=os.getenv("IMAGE_UPLOAD_URL", ""),
            download_image_url=os.getenv("IMAGE_DOWNLOAD_URL", ""),
            max_retry=3,
            max_concurrency=self.config.tool_max_concurrency,
            logger=self.logger,
            use_cache=False,
            retry_interval=3.0,
            return_thumbnail=self.config.return_thumbnail
        )
        self.tool_registry.register_plugin(self.vl_web_searcher_tool)
        self.tool_registry.register_function(check_answer)

        # 初始化上下文管理器
        self.context_manager = ContextManager(
            max_context_tokens=self.config.max_context_tokens,
            compact_threshold=self.config.compact_threshold,
            tokenizer_name=self.config.tokenizer_name,
            logger=self.logger,
        )
        # 存储 image_index 到 image_url 的映射，用于传递给工具进行 index→url 转换
        self._image_index_to_url: Dict[int, str] = {}

    async def react_loop(self, search_input: MMSearchInput) -> ReactLoopResult:
        """
        函数功能：
            执行多模态搜索的 React 循环，使用 image_index 格式引用图片。

        参数：
            search_input (MMSearchInput): 搜索输入，包含问题和图片列表。

        返回：
            ReactLoopResult: React 循环的执行结果。
        """
        # Start each attempt with fresh token counts.
        self.context_manager.reset()

        # 构建系统提示词，工具schema及query提示词
        system_prompt = self._build_system_prompt(system_prompt_name=self.config.system_prompt_name)
        tools_schema = self._build_tools_schema()
        query_prompt = self._build_question_prompt(search_input)

        # 将相关提示词保存至本地
        sys_tool_dict = {
            "system_prompt": system_prompt,
            "tools_schema": tools_schema,
            "query_template": self.config.query_prompt_name,
        }
        save_path = os.path.join(self.config.output_dir, "sys_tool_dict.json")
        os.makedirs(self.config.output_dir, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(sys_tool_dict, f, ensure_ascii=False, indent=2)

        # 初始化用户输入
        init_user_content = [{"type": "text", "text": query_prompt}]
        init_image_base64 = []
        # 清空 image_index 到 image_url 的映射
        self._image_index_to_url = {}
        if not search_input.images:
            self.logger.warning("No images provided, proceeding without images.")

        for idx, image in enumerate(search_input.images):
            if not image.img_base64:
                raise ValueError("image_base64 is empty")
            # 输入图存在尺寸过大的场景，先对输入图坐等比例缩放，最长边不超过self.config.image_max_long_side
            resized_base64 = resize_base64_image(image.img_base64, max_long_side=self.config.image_max_long_side)
            try:
                # 上传图像至公网，获取后续用于图搜图的公网url
                image_url_resp = await self.vl_web_searcher_tool.upload_image(image_base64=resized_base64)
                image_url = image_url_resp.get("image_url", None)
                if image_url is None:
                    raise ValueError("Image upload returned no URL.")
            except Exception:
                self.logger.warning("Image upload failed. Trying the supplied image path or URL.")
                if os.path.exists(image.img_url):
                    image_url_resp = await self.vl_web_searcher_tool.upload_image(local_image_file_path=image.img_url)
                    image_url = image_url_resp.get("image_url", None)
                    if not image_url:
                        raise ValueError("Image upload failed.")
                elif image.img_url.startswith(("http://", "https://")):
                    image_url = image.img_url
                else:
                    raise ValueError("Expected an image file or HTTP(S) URL.")

            # 使用 image_index 格式引用图片，而非显式写入 image_url
            init_user_content.append({"type": "text", "text": f"\nimage_{idx}"})
            init_user_content.append({"type": "image_url", "image_url": {"url": resized_base64}})
            init_image_base64.append(resized_base64)
            # 保存 image_index 到 image_url 的映射，供后续工具调用使用
            self._image_index_to_url[idx] = image_url

        # 将映射表同步到工具实例中，工具内部执行时自动完成 index→url 的转换
        self._sync_image_index_map_to_tool()

        conversation_history = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": init_user_content}
        ]
        # 保存历史轨迹：使用 image_index 格式记录图片引用信息
        image_index_lines = [f"image_{idx}" for idx in range(len(search_input.images))]
        normalized_results: list[TraceItem] = [TraceItem(type="user",
                                                         output=search_input.question + "\n" + "\n".join(image_index_lines),
                                                         init_image_base64=init_image_base64,
                                                         )]
        last_ctx_status = None
        has_repeated_truncation = False
        has_compacted_truncation = False
        total_usage = init_total_usage()
        tool_error_count = 0
        tool_error_threshold = 6
        finish_reason = ""
        for cur_loop_step in range(1, self.config.max_iterations + 1):
            try:
                # 当到达最大迭代次数时，强制注入提示消息，要求模型停止工具调用并给出最终答案
                if cur_loop_step == self.config.max_iterations:
                    force_answer_message = {
                        "role": "user", "content": "You have reached the maximum search/context budget. This is the final response turn."
                                                   "You must stop all tool usage now. Do not call search tools, browsing tools, confidence gate tools, answer-checking tools, or any other tools. The confidence gate is no longer applicable in this final-budget state."
                                                   "Based only on the information already gathered in the conversation, re-evaluate all evidence, resolve the most plausible candidate, and provide the best final answer you can. Do not answer “unknown,” “unable to determine,” or “insufficient evidence.” Do not continue investigating. You must output a final answer now."
                                                   "If the evidence is imperfect, still choose the most likely answer from the gathered evidence and briefly explain the reasoning and remaining uncertainty."}

                    # 将强制回答提示追加到对话历史和归一化结果轨迹中
                    conversation_history.append(force_answer_message)
                    normalized_results.append(TraceItem(type="user",
                                                        output=force_answer_message["content"]))

                # 上下文管理入口：重复检测 + token 统计
                # NOTE: check_and_compact 检测到死循环时，会原地修改 conversation_history，
                # 仅保留 system prompt + 首条 user 消息。通过返回值 repeated 字段可判断是否截断。
                ctx_status = self.context_manager.check_and_compact(
                    conversation_history,
                    repeat_threshold=self.config.repeat_threshold,
                    cur_loop_step=cur_loop_step
                )
                if ctx_status.get("repeated", False):
                    has_repeated_truncation = True
                    # conversation_history 已被截断，后续循环从头开始
                    self.logger.warning(
                        f"对话历史已在 check_and_compact 中被截断，"
                        f"重复指纹: {ctx_status.get('repeated_fingerprint', '')[:200]}"
                    )
                    normalized_results.append(TraceItem(type="user",
                                                        output="之前的回答存在连续重复调用，将丢掉历史上下文。"))
                if ctx_status.get("compacted", False):
                    has_compacted_truncation = True
                    normalized_results.append(TraceItem(type="user",
                                                        output=f"之前的回答超过压缩阈值了：{self.config.compact_threshold}，将丢掉历史上下文。"))
                last_ctx_status = ctx_status

                # 添加llm调用的额外参数
                llm_kwargs = {}
                if self.config.extra_body:
                    if not isinstance(self.config.extra_body, dict):
                        raise TypeError("extra_body must be a dict")
                    llm_kwargs["extra_body"] = self.config.extra_body

                # 调用llm，目前都是非流式调用
                response = await self.llm.invoke(messages=conversation_history, tools=tools_schema, stream=False, **llm_kwargs)
                choice = response.choices[0]
                # 解析llm返回结果
                finish_reason = choice.finish_reason
                usage = getattr(response, "usage", None)
                if usage:
                    accumulate_usage(total_usage, usage, last_ctx_status)
                    # 将服务端真实统计的 prompt_tokens 作为上下文 token 估算基线，
                    # 避免本地 tokenizer 统计与实际发送内容（如 base64 图片）偏差过大
                    self.context_manager.update_usage_tokens(usage, len(conversation_history))
                message = choice.message
                tool_calls = message.tool_calls
                reasoning_content = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
                content = message.content
                # 转换为dict/json格式-
                message_dict = message.model_dump()

                # 将llm返回加过加入到历史记录中
                if reasoning_content:
                    normalized_results.append(TraceItem(type="reasoning", output=reasoning_content, ctx_status=ctx_status))
                conversation_history.append(message_dict)

                # 有content不一定代表任务完成
                if content:
                    normalized_results.append(TraceItem(type="output_text", output=content, ctx_status=ctx_status))

                # 当finish_reason不为tool_calls的时候，代表已经完成。
                if finish_reason != "tool_calls":
                    self.logger.info(f"finish_reason != tool_calls,will return;finish_reason:{finish_reason}")
                    # 有时候会出现finish_reason!=tool_calls,但是content为空的情况，这就说明结果存在问题
                    if not content:
                        self.logger.error(f"finish_reason != tool_calls but no content returned:{finish_reason}")
                        raise ValueError(f"finish_reason != tool_calls but no content returned:{finish_reason}")
                    if finish_reason == "stop":
                        return ReactLoopResult(success=True,
                                               turn_num=cur_loop_step,
                                               finish_reason=finish_reason,
                                               trace_list=normalized_results,
                                               ctx_status=self._build_final_ctx_status(last_ctx_status, has_repeated_truncation, has_compacted_truncation),
                                               total_usage=total_usage,
                                               conversation_history=conversation_history)
                    else:
                        return ReactLoopResult(success=False,
                                               turn_num=cur_loop_step,
                                               finish_reason=finish_reason,
                                               trace_list=normalized_results,
                                               ctx_status=self._build_final_ctx_status(last_ctx_status, has_repeated_truncation, has_compacted_truncation),
                                               total_usage=total_usage,
                                               conversation_history=conversation_history)
                # 并行执行工具
                if tool_calls:
                    tool_results = await self.execute_tools(tool_calls, conversation_history, normalized_results, ctx_status=ctx_status)
                    if tool_results:
                        tool_error_count, triggered = update_tool_error_count(
                            tool_results, tool_error_count, tool_error_threshold)
                        if triggered:
                            self.logger.error(f"工具调用累计失败达到 {tool_error_threshold} 次，终止 react loop")
                            return ReactLoopResult(success=False,
                                                   trace_list=normalized_results,
                                                   turn_num=cur_loop_step,
                                                   finish_reason=finish_reason,
                                                   failure_reason=f"工具调用累计失败达到 {tool_error_threshold} 次",
                                                   ctx_status=self._build_final_ctx_status(last_ctx_status, has_repeated_truncation, has_compacted_truncation),
                                                   total_usage=total_usage,
                                                   conversation_history=conversation_history)
                    continue
            except ContextExhaustedError as E:
                self.logger.error("context exhausted in react loop")
                # 强答模式：不改动已有历史，仅在末尾追加提示并要求模型立即给出最终答案
                if self.config.context_exhausted_action == "force_answer":
                    force_answer_result = await self._force_answer_on_context_exhausted(
                        conversation_history=conversation_history,
                        normalized_results=normalized_results,
                        cur_loop_step=cur_loop_step,
                        last_ctx_status=last_ctx_status,
                        has_repeated_truncation=has_repeated_truncation,
                        has_compacted_truncation=has_compacted_truncation,
                        total_usage=total_usage,
                    )
                    if force_answer_result is not None:
                        return force_answer_result
                return ReactLoopResult(success=False,
                                       trace_list=normalized_results,
                                       turn_num=cur_loop_step,
                                       finish_reason=finish_reason,
                                       failure_reason=f"{type(E).__name__}: {E}",
                                       ctx_status=self._build_final_ctx_status(last_ctx_status, has_repeated_truncation, has_compacted_truncation),
                                       total_usage=total_usage,
                                       conversation_history=conversation_history)
            except Exception as E:
                self.logger.error(f'Error in loop {cur_loop_step}: {E} | traceback:{traceback.print_exc()}')
                return ReactLoopResult(success=False,
                                       trace_list=normalized_results,
                                       turn_num=cur_loop_step,
                                       finish_reason=finish_reason,
                                       failure_reason=f"{type(E).__name__}: {E} | traceback:{traceback.print_exc()}",
                                       ctx_status=self._build_final_ctx_status(last_ctx_status, has_repeated_truncation, has_compacted_truncation),
                                       total_usage=total_usage,
                                       conversation_history=conversation_history)

        # 当超过最大轮次的时候，也认为success=True，但是finish_reason可能依旧为tool_calls
        warning_message = f"react loop hit max iterations limit:{self.config.max_iterations} without final response"
        self.logger.warning(warning_message)
        return ReactLoopResult(success=True,
                               trace_list=normalized_results,
                               turn_num=self.config.max_iterations,
                               finish_reason=finish_reason,
                               other_info=warning_message,
                               ctx_status=self._build_final_ctx_status(last_ctx_status, has_repeated_truncation, has_compacted_truncation),
                               total_usage=total_usage,
                               conversation_history=conversation_history)

    async def execute_tools(self, tool_calls, conversation_history, normalized_results: List[TraceItem], ctx_status=None):
        """
        函数功能：
            执行工具调用。工具内部自动完成 image_index→image_url 的转换。
            工具执行后，将新产生的 image_url 注册到映射表中并同步给工具实例，
            使 LLM 后续轮次可通过 index 引用这些图片。

            为避免出现 "tool call result does not follow tool call"（2013）错误，
            本方法保证写入历史的顺序恒为：
                assistant(tool_calls=[c1..cN]) → tool(c1) → ... → tool(cN) → user(图片消息)
            因此并发执行阶段只收集结果、不修改 conversation_history，
            待全部返回后再按 tool_calls 原始顺序统一写入。

        参数：
            tool_calls: LLM 返回的工具调用列表。
            conversation_history: 对话历史列表。
            normalized_results: 归一化的轨迹结果列表。
            ctx_status: 本轮上下文状态。

        返回：
            list: 工具执行结果列表，顺序与 tool_calls 一致。
        """
        if tool_calls is None:
            return None

        mode = self.config.tool_image_output_mode
        if mode not in ("embed", "user_message"):
            raise ValueError(
                f"不支持的 tool_image_output_mode: {mode}，"
                f"请使用 'embed' 或 'user_message'"
            )

        async def execute_tool(tool_call):
            """执行单个工具，只返回结果记录，不修改 conversation_history。"""
            call_id = getattr(tool_call, "id", None)
            record = {
                "call_id": call_id,
                "name": "",
                "arguments": "",
                "tool_result": None,
                "image_infos": [],
                "error": None,
            }
            try:
                function = tool_call.function
                name = function.name
                arguments = function.arguments
                record["name"] = name
                record["arguments"] = arguments
                self.logger.debug(f"execute_tool | name:{name} | arguments:{arguments}")
                arguments_parser = json.loads(arguments)
                # 执行工具（工具内部自动完成 image_index → image_url 的转换）
                tool_result = await self.tool_registry.call(name=name, arguments=arguments_parser)

                # 尝试从工具返回值中提取图片信息
                if tool_result is not None and tool_result.ok and tool_result.data is not None:
                    image_infos = self._extract_images_from_data(
                        tool_result.data,
                        max_images=self.config.max_images_per_tool_result,
                    )
                else:
                    image_infos = []

                record["tool_result"] = tool_result
                record["image_infos"] = image_infos
                return record
            except InsufficientBalanceError:
                raise
            except Exception as E:
                self.logger.error(f'Error in execute_tool: {E} | traceback:{traceback.print_exc()}')
                # 工具失败也必须回填一条 tool 消息：assistant 的 tool_calls 若缺少
                # 对应的 tool 结果，下一次请求会被端点以 invalid params(2013) 拒绝
                record["error"] = f"{type(E).__name__}: {E}"
                return record

        records = await asyncio.gather(*[execute_tool(tool_call=tool_call) for tool_call in tool_calls])

        tool_results = []
        # 本轮 user_message 模式下产生的图片消息，待所有 tool 消息写完后统一追加
        deferred_user_image_msgs: List[Dict[str, Any]] = []

        # 第一步：按 tool_calls 原始顺序写入全部 tool 消息
        for record in records:
            call_id = record["call_id"]
            name = record["name"]
            arguments = record["arguments"]
            tool_result = record["tool_result"]
            tool_results.append(tool_result)

            if record["error"] is not None:
                error_content = f"Tool execution failed: {record['error']}"
                conversation_history.append({
                    "role": "tool",
                    "content": error_content,
                    "tool_call_id": call_id,
                })
                normalized_results.append(TraceItem(type="tool_call",
                                                    tool_name=name,
                                                    arguments=arguments,
                                                    output=error_content,
                                                    ctx_status=ctx_status))
                continue

            image_infos = record["image_infos"]
            data = tool_result.data if tool_result is not None else None

            if not image_infos:
                # 无图片：添加纯文本工具结果
                conversation_history.append({
                    "role": "tool",
                    "content": str(data),
                    "tool_call_id": call_id,
                })
                normalized_results.append(TraceItem(type="tool_call",
                                                    tool_name=name,
                                                    arguments=arguments,
                                                    output=data,
                                                    ctx_status=ctx_status))
                continue

            # 将新产生的 image_url 注册到映射表中，替换为 image_index 格式。
            # 两种输出模式都必须注册：embed 模式下图片虽然直接内嵌在 tool 消息里，
            # 但 LLM 后续轮次仍需要通过 image_index 引用这些图片。
            image_infos = self._register_new_image_urls(image_infos)
            self._sync_image_index_map_to_tool()

            # 构建 image_index 到 url 的映射，方便轨迹回溯
            _image_index_map = {f"image_{k}": v for k, v in self._image_index_to_url.items()}
            _image_queries = {info["url"]: info.get("query") for info in image_infos if info.get("url") and info.get("query")}

            if mode == "embed":
                # 图片直接内嵌在 tool 消息中，不产生额外的 user 消息
                multimodal_content = self._build_multimodal_tool_content(data, image_infos)
                conversation_history.append({
                    "role": "tool",
                    "content": multimodal_content,
                    "tool_call_id": call_id,
                })
                normalized_results.append(TraceItem(type="tool_call",
                                                    tool_name=name,
                                                    arguments=arguments,
                                                    output=str(multimodal_content),
                                                    image_index_map=_image_index_map,
                                                    image_queries=_image_queries,
                                                    ctx_status=ctx_status))
                continue

            # mode == "user_message"：tool 消息只放文本摘要，
            # 图片消息暂存，待本轮所有 tool 消息写完后立即追加
            summary_text = self._build_image_summary_text(image_infos)
            conversation_history.append({
                "role": "tool",
                "content": summary_text,
                "tool_call_id": call_id,
            })
            normalized_results.append(TraceItem(type="tool_call",
                                                tool_name=name,
                                                arguments=arguments,
                                                output=str(summary_text),
                                                image_index_map=_image_index_map,
                                                image_queries=_image_queries,
                                                ctx_status=ctx_status))
            deferred_user_image_msgs.append(self._build_user_image_message(image_infos))

        # 第二步：所有 tool 消息就位后，再追加图片 user 消息
        for user_image_msg in deferred_user_image_msgs:
            conversation_history.append(user_image_msg)
            normalized_results.append(TraceItem(type="user",
                                                output="\n".join(item.get("text", "") for item in user_image_msg.get("content", []) if item.get("type") == "text")))

        return tool_results

    def _sync_image_index_map_to_tool(self):
        """
        函数功能：
            将 Agent 侧的 image_index 映射表同步到工具实例中，
            使工具在执行时可以自动完成 index→url 的转换。
        """
        self.vl_web_searcher_tool.set_image_index_map(self._image_index_to_url)

    def _register_new_image_urls(self, image_infos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        函数功能：
            将工具返回的新 image_url 注册到映射表中，分配新的 index。
            同时将 image_infos 中的 url 字段替换为 image_index 格式，
            使 LLM 后续轮次可通过 index 引用这些图片。

        参数：
            image_infos (List[Dict]): 工具返回的图片信息列表，每项含 url、base64 等字段。

        返回：
            List[Dict]: 更新后的 image_infos，url 字段替换为 image_{index} 格式。
        """
        for info in image_infos:
            url = info.get("url")
            if url and url.startswith(("http://", "https://")):
                # 检查该 url 是否已注册，避免重复分配 index
                existing_index = None
                for idx, mapped_url in self._image_index_to_url.items():
                    if mapped_url == url:
                        existing_index = idx
                        break
                if existing_index is not None:
                    # 已存在，直接使用已有的 index
                    info["url"] = f"image_{existing_index}"
                else:
                    # 分配新的 index（取当前最大 index + 1）
                    new_index = max(self._image_index_to_url.keys(), default=-1) + 1
                    self._image_index_to_url[new_index] = url
                    info["url"] = f"image_{new_index}"
        return image_infos

    @staticmethod
    def _build_image_summary_text(image_infos: List[Dict[str, Any]]) -> str:
        """
        函数功能：
            使用 image_index 格式生成工具返回的图片摘要文本（适配 user_message 模式）。

        参数：
            image_infos (List[Dict]): 图片信息列表，url 字段已替换为 image_{index} 格式。

        返回：
            str: 图片摘要文本。
        """
        lines = ["Image retrieved successfully, image info:"]
        for info in image_infos:
            u = info.get("url")
            if u:
                parts = [f"Image Index: {u}"]
                if info.get("title"):
                    parts.append(f"Title: {info['title']}")
                if info.get("content"):
                    parts.append(f"Description: {info['content']}")
                if info.get("source_url"):
                    parts.append(f"Source URL: {info['source_url']}")
                if info.get("query"):
                    parts.append(f"Search query: {info['query']}")
                lines.append("- " + "; ".join(parts))
        return "\n".join(lines)

    @staticmethod
    def _build_user_image_message(image_infos: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        函数功能：
            使用 image_index 格式构建包含图片引用的 user 消息（适配 user_message 模式）。
            每个文本后紧跟对应的 image_url 块（base64），附带 title/content 元数据。

        参数：
            image_infos (List[Dict]): 图片信息列表，url 字段已替换为 image_{index} 格式。

        返回：
            Dict[str, Any]: user 角色的消息字典。
        """
        content = []
        for idx, info in enumerate(image_infos):
            u = info.get("url")
            b64 = info.get("base64")
            if idx == 0:
                prefix = "Below are the images returned by the tool, please continue analysis based on the image content.\n"
            else:
                prefix = ""
            if u:
                parts = [f"Image Index: {u}"]
                if info.get("title"):
                    parts.append(f"Title: {info['title']}")
                if info.get("content"):
                    parts.append(f"Description: {info['content']}")
                if info.get("source_url"):
                    parts.append(f"Source URL: {info['source_url']}")
                if info.get("query"):
                    parts.append(f"Search query: {info['query']}")
                text = f"{prefix}{'; '.join(parts)}"
            else:
                meta_parts = []
                if info.get("title"):
                    meta_parts.append(f"Title: {info['title']}")
                if info.get("content"):
                    meta_parts.append(f"Description: {info['content']}")
                if info.get("source_url"):
                    meta_parts.append(f"Source URL: {info['source_url']}")
                if info.get("query"):
                    meta_parts.append(f"Search query: {info['query']}")
                text = f"{prefix}Image"
                if meta_parts:
                    text += " (" + "; ".join(meta_parts) + ")"
            content.append({"type": "text", "text": text})
            if b64:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": b64},
                })
        if not content:
            content.append({"type": "text", "text": "Below are the images returned by the tool, please continue analysis based on the image content."})
        return {"role": "user", "content": content}
