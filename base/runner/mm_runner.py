import os.path

from PIL.Image import Image

from base.agent.trace import ReactLoopResult
from base.runner.base_runner import BaseRunner, RunnerConfig
from base.agent.mm_react_agent import AgentConfig, MMSearchAgent, MMSearchInput,ImageInput
from base.agent.mm_react_agent_index import  MMSearchIndexAgent
from base.utils.logger import init_logger


class MMRunner(BaseRunner):
    def _create_agent(self, agent_config: AgentConfig, logger_instance):
        return MMSearchIndexAgent(agent_config, logger=logger_instance)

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
            for retry_idx in range(self.config.agent_config.max_runner_retries):
                try:
                    result: ReactLoopResult = await agent.react_loop(search_input)
                    self.save_trace(
                        self.output_dir,
                        trace_list=result.trace_list,
                        query_id=task_id,
                        config=self.config,
                        failed=not result.success,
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
                    logger.info(f"Finished task with id: {task_id} | retry idx: {retry_idx} | failed: {not result.success} | failure reason: {result.failure_reason}")
                    # 如果成功了则跳过，不成功则重试
                    if result.success:
                        break
                except Exception as E:
                    logger.error(f"Failed to finish task with id: {task_id} | retry idx: {retry_idx} | error: {E}")
        finally:
            await agent.close()