import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import logging
import traceback

from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageToolCallUnion

from base.llm_client.openai_client import OpenAIClient
from base.tools.tool_registry import ToolRegistry
from base.tools.web_fetch_and_summary import WebSearcherAndFetchTool
from base.tools.text_image_search import VLWebSearcherAndFetchTool
from base.tools.answer_check import check_answer
from base.agent.trace import TraceItem, ReactLoopResult
from base.agent.context_manager import ContextManager
from base.agent.usage_stats import init_total_usage, accumulate_usage
from base.agent.tool_error_tracker import update_tool_error_count
from base import prompts
from base.exception_type import ContextExhaustedError, InsufficientBalanceError
from base.utils.image_process import resize_base64_image
from base.llm_client.create_client import create_llm_client
from base.agent.mm_react_agent import AgentConfig


@dataclass
class ImageInput:
    img_url: Optional[str] = None
    img_base64: Optional[str] = None
    img_width: int = None
    img_height: int = None


@dataclass
class MMSearchInput:
    question: str
    images: List[ImageInput] = field(default_factory=list)


class MMSearchAgent:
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
            image_crop_url=os.getenv("IMAGE_CROP_SEARCH_URL", ""),
            upload_image_url=os.getenv("IMAGE_UPLOAD_URL", ""),
            download_image_url=os.getenv("IMAGE_DOWNLOAD_URL", ""),
            max_retry=3,
            max_concurrency=200,
            logger=self.logger,
            use_cache=False,
            retry_interval=3.0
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

    async def close(self):
        """关闭所有工具的 httpx 客户端，释放连接池资源"""
        await self.web_searcher_tool.close()
        await self.vl_web_searcher_tool.close()

    @staticmethod
    def _build_system_prompt(system_prompt_name):
        return prompts.get_system_prompt(system_prompt_name)

    def _build_tools_schema(self) -> Optional[List[ChatCompletionFunctionToolParam | Dict[str, Any]]]:
        tools_schema = self.tool_registry.list_tools()
        if self.config.tool_names:
            allowed = set(self.config.tool_names)
            available_names = {
                t.get("function", {}).get("name") or t.get("name")
                for t in tools_schema
            }
            missing = allowed - available_names
            if missing:
                raise ValueError(f"tool_names 中指定的工具未在 tool_registry 中注册: {sorted(missing)}")
            tools_schema = [
                t for t in tools_schema
                if t.get("function", {}).get("name") in allowed
                   or t.get("name") in allowed
            ]
        return tools_schema

    def _build_question_prompt(self, search_input: MMSearchInput):
        query_prompt = prompts.format_query(search_input.question, query_template=self.config.query_prompt_name)
        return query_prompt

    async def react_loop(self, search_input: MMSearchInput) -> ReactLoopResult:
        """
        :return: ReactLoopResult
        """
        # Start each attempt with fresh token counts.
        self.context_manager.reset()

        system_prompt = self._build_system_prompt(system_prompt_name=self.config.system_prompt_name)
        tools_schema = self._build_tools_schema()
        query_prompt = self._build_question_prompt(search_input)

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
        for image in search_input.images:
            if not image.img_base64:
                raise ValueError("image_base64 is empty")
            resized_base64 = resize_base64_image(image.img_base64, max_long_side=self.config.image_max_long_side)
            try:
                image_url_resp = await self.vl_web_searcher_tool.upload_image(image_base64=resized_base64)
                image_url = image_url_resp.get("image_url", None)
                if not image_url:
                    raise ValueError("Image upload returned no URL.")
            except Exception:
                if os.path.exists(image.img_url):
                    image_url_resp = await self.vl_web_searcher_tool.upload_image(local_image_file_path=image.img_url)
                    image_url = image_url_resp.get("image_url", None)
                    if not image_url:
                        raise ValueError("Image upload failed.")
                elif image.img_url.startswith(("http://", "https://")):
                    image_url = image.img_url
                else:
                    raise ValueError("Expected an image file or HTTP(S) URL.")

            init_user_content.append({"type": "text", "text": f"\n图片的image_url链接是：{image_url}"})
            init_user_content.append({"type": "image_url", "image_url": {"url": resized_base64}})
            init_image_base64.append(resized_base64)

        conversation_history = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": init_user_content}
        ]
        normalized_results: list[TraceItem] = [TraceItem(type="user",
                                                         output=search_input.question + "\n".join(
                                                             _ for _ in [input.get("text", "") for input in init_user_content if "image_url" in input.get("text", "")]),
                                                         init_image_base64=init_image_base64,
                                                         )]  # 保存历史轨迹
        last_ctx_status = None
        has_repeated_truncation = False
        has_compacted_truncation = False
        total_usage = init_total_usage()
        tool_error_count = 0
        tool_error_threshold = 18
        finish_reason = ""
        for cur_loop_step in range(self.config.max_iterations):
            try:
                # 当到达最大迭代次数时，强制注入提示消息，要求模型停止工具调用并给出最终答案
                if cur_loop_step + 1 == self.config.max_iterations:
                    force_answer_message = {
                        "role": "user", "content": "You have reached the maximum search context budget. This is the final response turn."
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
                    cur_loop_step=cur_loop_step,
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

                # 调用llm
                # 优先流式调用：BaseLLMClient.invoke 内部逐 chunk 聚合成与非流式完全一致的
                # ChatCompletion（tool_calls / reasoning_content / usage 均已还原）；
                # 流式重试耗尽仍失败时，invoke 会自动降级为非流式调用并返回其结果。
                response = await self.llm.invoke(messages=conversation_history,
                                                 tools=tools_schema,
                                                 stream=self.config.stream,
                                                 **llm_kwargs)
                choice = response.choices[0]
                # 解析llm返回结果
                finish_reason = choice.finish_reason
                usage = getattr(response, "usage", None)
                if usage:
                    accumulate_usage(total_usage, usage, last_ctx_status)
                    # 将服务端真实统计的 prompt_tokens 作为上下文 token 估算基线
                    self.context_manager.update_usage_tokens(usage, len(conversation_history))

                # 每次 LLM 调用完成后，打印本次调用的 usage、request_id 以及当前对话累计 usage
                self.logger.info(
                    f"LLM 调用完成 | request_id: {getattr(response, 'id', '')} | "
                    f"本次 usage: {json.dumps(usage.model_dump() if hasattr(usage, 'model_dump') else usage, ensure_ascii=False, default=str)} | "
                    f"当前对话累计 usage: {json.dumps(total_usage, ensure_ascii=False)}"
                )
                message = choice.message
                tool_calls = message.tool_calls
                reasoning_content = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
                content = message.content
                # 转换为dict/json格式
                message_dict = message.model_dump()
                self.logger.debug(message_dict)
                # 将llm返回加过加入到历史记录中
                if reasoning_content:
                    normalized_results.append(TraceItem(type="reasoning", output=reasoning_content, ctx_status=ctx_status))

                conversation_history.append(message_dict)

                # 有content不一定代表任务完成
                if content:
                    normalized_results.append(TraceItem(type="output_text", output=content, ctx_status=ctx_status))
                # 当finish_reason不为tool_calls的时候，代表已经完成。
                if finish_reason != "tool_calls":
                    if not content:
                        self.logger.error(f"finish_reason != tool_calls but no content returned:{finish_reason}")
                        raise ValueError(f"finish_reason != tool_calls but no content returned:{finish_reason}")
                    else:
                        self.logger.info(f"finish_reason != tool_calls,will return;finish_reason:{finish_reason}")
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
                    tool_results = await self.execute_tools(tool_calls, conversation_history, normalized_results)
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
                return ReactLoopResult(success=True,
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

    @staticmethod
    def _build_final_ctx_status(ctx_status: Optional[Dict[str, Any]], has_repeated_truncation: bool, has_compacted_truncation: bool) -> Optional[Dict[str, Any]]:
        if ctx_status is None:
            result = {}
            if has_repeated_truncation:
                result["has_repeated_truncation"] = True
            if has_compacted_truncation:
                result["has_compacted_truncation"] = True
            return result if result else None
        final = dict(ctx_status)
        final["has_repeated_truncation"] = has_repeated_truncation
        final["has_compacted_truncation"] = has_compacted_truncation
        return final

    @staticmethod
    def _extract_images_from_data(data: Any, max_images: int = 5) -> List[Dict[str, Any]]:
        """
        从工具返回的 data 中递归提取图片信息，每条结果同时提取 base64、HTTP URL 及元数据，
        返回 list[{"url": str|None, "base64": str|None, "title": str|None, "content": str|None}]。

        支持的 data 结构：
          - dict 含有 "base64" / "image_base_64"（base64 编码）
          - dict 含有 "image_url" / "imgurl"（HTTP URL）
          - ImageResult.dict() 对象
          - list[dict]
          - 嵌套 list/dict
        """
        image_infos = []

        def _extract(item: Any):
            if isinstance(item, dict):
                raw_base64 = item.get("base64") or item.get("image_base_64")
                raw_url = item.get("image_url") or item.get("imgurl")
                source_url = item.get("url") or item.get("link") or item.get("source_url")

                base64 = None
                if raw_base64 and isinstance(raw_base64, str) and raw_base64.strip():
                    base64 = raw_base64.strip()
                    if not base64.startswith("data:"):
                        base64 = f"data:image/jpeg;base64,{base64}"

                url = None
                if raw_url and isinstance(raw_url, str) and raw_url.strip():
                    url = raw_url.strip()

                if base64 or url:
                    title = item.get("title")
                    content = item.get("content") or item.get("description")
                    image_infos.append({
                        "url": url,
                        "base64": base64,
                        "source_url": source_url,
                        "title": title if isinstance(title, str) and title.strip() else None,
                        "content": content if isinstance(content, str) and content.strip() else None,
                    })
            elif isinstance(item, list):
                for sub in item:
                    if len(image_infos) >= max_images:
                        return
                    _extract(sub)

        if isinstance(data, list):
            for item in data:
                if len(image_infos) >= max_images:
                    break
                _extract(item)
        else:
            _extract(data)

        return image_infos[:max_images]

    @staticmethod
    def _build_multimodal_tool_content(data: Any, image_infos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Mode='embed': 构建多模态 tool content（文本 + 图片数组），优先 base64，附带 title/content 元数据。"""
        content = [{"type": "text", "text": str(data)}]
        for info in image_infos:
            src = info["base64"] or info["url"]
            if src:
                meta_parts = []
                if info.get("title"):
                    meta_parts.append(f"标题: {info['title']}")
                if info.get("content"):
                    meta_parts.append(f"描述: {info['content']}")
                if info.get("source_url"):
                    meta_parts.append(f"来源url: {info['source_url']}")
                if meta_parts:
                    content.append({"type": "text", "text": "；".join(meta_parts)})
                content.append({
                    "type": "image_url",
                    "image_url": {"url": src},
                })
        return content

    @staticmethod
    def _build_image_summary_text(image_infos: List[Dict[str, Any]]) -> str:
        """Mode='user_message': 用 HTTPS 网址生成 tool 摘要文本，附带 title/content 元数据。"""
        lines = ["图片获取成功，图片信息："]
        for info in image_infos:
            u = info["url"]
            if u:
                parts = [f"图片url: {u}"]
                if info.get("title"):
                    parts.append(f"标题: {info['title']}")
                if info.get("content"):
                    parts.append(f"描述: {info['content']}")
                lines.append("- " + "；".join(parts))
        return "\n".join(lines)

    @staticmethod
    def _build_user_image_message(image_infos: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Mode='user_message': 每个文本后紧跟对应的 image_url 块（base64），附带 title/content 元数据。"""
        content = []
        for idx, info in enumerate(image_infos):
            u = info["url"]
            b64 = info["base64"]
            if idx == 0:
                prefix = "以下是工具返回的图片，请结合图片内容继续分析。\n"
            else:
                prefix = ""
            if u:
                parts = [f"图片url: {u}"]
                if info.get("title"):
                    parts.append(f"标题: {info['title']}")
                if info.get("content"):
                    parts.append(f"描述: {info['content']}")
                text = f"{prefix}{'；'.join(parts)}"
            else:
                meta_parts = []
                if info.get("title"):
                    meta_parts.append(f"标题: {info['title']}")
                if info.get("content"):
                    meta_parts.append(f"描述: {info['content']}")
                text = f"{prefix}图片"
                if meta_parts:
                    text += "（" + "；".join(meta_parts) + "）"
            content.append({"type": "text", "text": text})
            if b64:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": b64},
                })
        if not content:
            content.append({"type": "text", "text": "以下是工具返回的图片，请结合图片内容继续分析。"})
        return {"role": "user", "content": content}

    async def execute_tools(self, tool_calls: Optional[List[ChatCompletionMessageToolCallUnion]], conversation_history, normalized_results: List[TraceItem]):
        """
        执行工具调用
        :param tool_calls:
        :return:
        """
        if tool_calls is None:
            return None

        async def execute_tool(tool_call: ChatCompletionMessageToolCallUnion):
            try:
                function = tool_call.function
                name = function.name
                arguments = function.arguments
                call_id = tool_call.id
                self.logger.debug(f"execute_tool | name:{name} | arguments:{arguments}")
                arguments_parser = json.loads(arguments)
                # 执行工具
                tool_result = await self.tool_registry.call(name=name, arguments=arguments_parser)

                # 尝试从工具返回值中提取图片信息
                if tool_result.ok and tool_result.data is not None:
                    image_infos = self._extract_images_from_data(
                        tool_result.data,
                        max_images=self.config.max_images_per_tool_result,
                    )
                else:
                    image_infos = []

                if not image_infos:
                    # 无图片：添加纯文本工具结果
                    if not isinstance(tool_result.data, str):
                        content = json.dumps(tool_result.data, ensure_ascii=False, indent=2)
                    else:
                        content = str(tool_result.data)

                    conversation_history.append({
                        "role": "tool",
                        "content": content,
                        "tool_call_id": call_id,
                    })
                    normalized_results.append(TraceItem(type="tool_call",
                                                        tool_name=name,
                                                        arguments=arguments,
                                                        output=tool_result.data))
                else:
                    mode = self.config.tool_image_output_mode
                    if mode == "embed":
                        # Mode 1: OpenAI 官方多模态工具输出规范
                        # 图片直接内嵌在 tool role 的 content 数组中
                        multimodal_content = self._build_multimodal_tool_content(
                            tool_result.data, image_infos,
                        )
                        conversation_history.append({
                            "role": "tool",
                            "content": multimodal_content,
                            "tool_call_id": call_id,
                        })
                        normalized_results.append(TraceItem(type="tool_call",
                                                            tool_name=name,
                                                            arguments=arguments,
                                                            output=str(multimodal_content)))

                    elif mode == "user_message":
                        # Mode 2: 工具返回纯文本（仅 HTTPS 网址），图片 base64 通过额外 user 消息注入
                        summary_text = self._build_image_summary_text(image_infos)
                        conversation_history.append({
                            "role": "tool",
                            "content": summary_text,
                            "tool_call_id": call_id,
                        })
                        normalized_results.append(TraceItem(type="tool_call",
                                                            tool_name=name,
                                                            arguments=arguments,
                                                            output=str(summary_text)))
                        user_image_msg = self._build_user_image_message(image_infos)
                        conversation_history.append(user_image_msg)
                        normalized_results.append(TraceItem(type="user",
                                                            output="\n".join(item.get("text", "") for item in user_image_msg.get("content", []) if item.get("type") == "text")))
                    else:
                        raise ValueError(
                            f"不支持的 tool_image_output_mode: {mode}，"
                            f"请使用 'embed' 或 'user_message'"
                        )

                return tool_result
            except InsufficientBalanceError:
                raise
            except Exception as E:
                self.logger.error(f'Error in execute_tool: {E} | traceback:{traceback.print_exc()}')
                return None

        tool_results = await asyncio.gather(*[execute_tool(tool_call=tool_call) for tool_call in tool_calls])
        return tool_results
