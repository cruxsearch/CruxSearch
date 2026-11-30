import os.path

from PIL.Image import Image

from base.agent.trace import ReactLoopResult
from base.runner.base_runner import BaseRunner, RunnerConfig
from base.agent.nlp_react_agent import AgentConfig, MMSearchAgent, MMSearchInput, ImageInput
from base.utils.logger import init_logger


class NLPRunner(BaseRunner):
    def __init__(self, runner_config: RunnerConfig) -> None:
        runner_config.agent_config.tool_names = ["web_search",
                                                 "web_fetch_and_summary",
                                                 "check_confidence_gate"]
        runner_config.agent_config.timeout = None
        super().__init__(runner_config=runner_config)

    def _create_agent(self, agent_config: AgentConfig, logger_instance):
        return MMSearchAgent(agent_config, logger=logger_instance)

    async def _on_success_saved(self, result: ReactLoopResult, task_id: str | None,
                                pass_idx: int | None, retry_idx: int) -> None:
        """Hook for processing successful results after the trace is saved."""

    async def run_single_task(
            self,
            question: str,
            images: list[ImageInput],
            task_id: str | None = None,
            pass_idx: int | None = None,
    ):
        search_input = MMSearchInput(question=question, images=images)
        logger = init_logger(log_dir=os.path.join(self.output_dir, "log"), log_file=f"task-id-{task_id}.log", logger_name=task_id)
        agent = self._create_agent(agent_config=self.config.agent_config,
                                   logger_instance=logger)

        try:
            success_num = 0
            for retry_idx in range(self.config.agent_config.max_runner_retries):
                try:
                    result: ReactLoopResult = await agent.react_loop(search_input)
                    # 如果成功了则跳过，不成功则重试
                    logger.info(f"Finished task with id: {task_id} | retry idx: {retry_idx} | failed: {not result.success} | failure reason: {result.failure_reason}")
                    # 如果结果返回成功了，且finish_reason=stop，说明有答案生成,保存结果跳出
                    if result.success and success_num == self.config.agent_config.max_runner_retries - 1:
                        # 累计成功次数，达到配置的最大成功重试次数则强制退出循环，不管是否有答案生成，其实就是discard all策略。
                        self.save_trace(
                            self.output_dir,
                            trace_list=result.trace_list,
                            query_id=task_id,
                            config=self.config,
                            failed=not result.success,
                            failure_reason=result.failure_reason,
                            finish_reason=result.finish_reason,
                            turn_num=result.turn_num,
                            retry_idx=success_num,
                            logger=logger,
                            ctx_status=result.ctx_status,
                            total_usage=result.total_usage,
                            conversation_history=result.conversation_history,
                            pass_idx=pass_idx,
                        )
                        try:
                            await self._on_success_saved(result, task_id, pass_idx, success_num)
                        except Exception as E:
                            logger.warning(f"_on_success_saved hook failed for task {task_id} pass {pass_idx}: {E}")
                        success_num += 1
                        break
                    elif result.success and result.finish_reason == "stop":
                        self.save_trace(
                            self.output_dir,
                            trace_list=result.trace_list,
                            query_id=task_id,
                            config=self.config,
                            failed=not result.success,
                            failure_reason=result.failure_reason,
                            finish_reason=result.finish_reason,
                            turn_num=result.turn_num,
                            retry_idx=success_num,
                            logger=logger,
                            ctx_status=result.ctx_status,
                            total_usage=result.total_usage,
                            conversation_history=result.conversation_history,
                            pass_idx=pass_idx,
                        )
                        try:
                            await self._on_success_saved(result, task_id, pass_idx, success_num)
                        except Exception as E:
                            logger.warning(f"_on_success_saved hook failed for task {task_id} pass {pass_idx}: {E}")
                        success_num += 1
                        break
                    else:
                        # 成功跑出来轨迹了，只是没有满足finish_reason!=stop的条件，所以success_num还是要加1
                        if result.success:
                            success_num += 1
                        # 如果失败/或者finish_reason!=stop，则保存轨迹，开始下一次的生成
                        self.save_trace(
                            self.output_dir,
                            trace_list=result.trace_list,
                            query_id=task_id,
                            config=self.config,
                            failed=True,
                            failure_reason=result.failure_reason,
                            finish_reason=result.finish_reason,
                            turn_num=result.turn_num,
                            retry_idx=retry_idx,
                            logger=logger,
                            ctx_status=result.ctx_status,
                            total_usage=result.total_usage,
                            conversation_history=result.conversation_history,
                            pass_idx=pass_idx,
                        )
                except Exception as E:
                    logger.error(f"Failed to finish task with id: {task_id} | retry idx: {retry_idx} | error: {E}")
        finally:
            await agent.close()
