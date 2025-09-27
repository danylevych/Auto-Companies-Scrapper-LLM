from typing import Optional, Type
from langchain_core.prompts import PromptTemplate
from langchain_core.language_models import BaseChatModel

from utils.logger import create_scoped_logger


logger = create_scoped_logger(__name__)


def invoke_with_model[T](prompt: PromptTemplate, llm: BaseChatModel, model_class: Type[T], data: dict, retries: int = 3) -> Optional[T]:
    chain = prompt | llm.bind_tools(tools=[model_class], tool_choice=model_class.__name__)
    for _ in range(retries):
        try:
            response = chain.invoke(data)
            if response.tool_calls:
                tool_args = response.tool_calls[-1].get("args", {})
                return model_class(**tool_args)
        except Exception as e:
            logger.error(f"Error: {e}")
            continue
