from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from model.factory import chat_model
from utils.prompt_loader import load_system_prompts
from agent.tools.agent_tools import (rag_summarize, get_weather, get_user_location, get_user_id,
                                     get_current_month, fetch_external_data, fill_context_for_report)
from agent.tools.middleware import monitor_tool, log_before_model, report_prompt_switch


class ReactAgent:
    def __init__(self):
        # 1. 实例化核心记忆组件
        self.checkpointer = MemorySaver()
        self.store = InMemoryStore()

        self.agent = create_agent(
            model=chat_model,
            system_prompt=load_system_prompts(),
            tools=[rag_summarize, get_weather, get_user_location, get_user_id,
                   get_current_month, fetch_external_data, fill_context_for_report],
            middleware=[
                SummarizationMiddleware(
                    model=chat_model,
                    trigger=("tokens", 4000),
                    keep=("messages", 5),
                ),
                monitor_tool, log_before_model, report_prompt_switch],
            checkpointer=self.checkpointer,
            store=self.store,
        )

    def execute_stream(self, query: str, thread_id: str = "default_thread", user_id: str = "default_user"):
        input_dict = {
            "messages": [
                {"role": "user", "content": query},
            ]
        }

        # 构建长短记忆所需的上下文配置
        config = {
            "configurable": {
                "thread_id": thread_id,
                "user_id": user_id
            }
        }

        # 第三个参数context就是上下文runtime中的信息，就是我们做提示词切换的标记
        for chunk in self.agent.stream(input_dict, config=config, stream_mode="values", context={"report": False}):
            latest_message = chunk["messages"][-1]
            if latest_message.content:
                yield latest_message.content.strip() + "\n"


if __name__ == '__main__':
    agent = ReactAgent()

    for chunk in agent.execute_stream("给我生成我的使用报告", thread_id="test_thread_1", user_id="test_user_1"):
        print(chunk, end="", flush=True)
