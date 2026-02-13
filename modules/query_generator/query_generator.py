import json
from typing import List, Optional
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from modules.llm.prompts import get_query_expansion_prompt
from modules.llm.utils import invoke_with_model
from .base_query_generator import BaseQueryGenerator
from utils.logger import create_scoped_logger


logger = create_scoped_logger(__name__)


class _Queries(BaseModel):
    queries: List[str] = Field(default_factory=list, description="List of generated search queries")


class QueryGenerator(BaseQueryGenerator):
    def __init__(self,
                 api_key: str,
                 model: str,
                 temperature: float,
                 llm_parameters: dict = None,
                 prompt_template: Optional[str] = None,
                 ):
        self.llm = ChatOpenAI(
            api_key=api_key,
            model=model,
            temperature=temperature,
            **llm_parameters if llm_parameters else {}
        )
        self.prompt_template = prompt_template

    def generate(self, user_query: str, number_of_queries: int, location: str) -> List[str]:
        """
        Generate expanded search queries based on the user query.

        :param user_query: The original user query
        :param number_of_queries: Number of queries to generate
        :return: List of expanded search queries
        """
        prompt = get_query_expansion_prompt(template_override=self.prompt_template)
        data = {
            "user_query": user_query,
            "number_of_queries": number_of_queries,
            "location": location,
        }

        result = invoke_with_model(prompt, self.llm, _Queries, data)
        if result:
            return result.queries
        else:
            logger.error("Failed to generate queries")
            return []


if __name__ == "__main__":
    from core.configs import get_config

    config = get_config()
    query_generator = QueryGenerator(
        api_key=config.OPENAI_API_KEY,
        model="gpt-5-nano",
        temperature=1,
        llm_parameters={"reasoning_effort": "low"}
    )

    user_query = "Find real estate and construction developers in Canada working in residential, office, commercial, institutional and industrial sectors. Generate diverse search queries that explicitly cover all Canadian provinces, territories and major cities. Use variations like 'real estate developers in Ontario Canada', 'residential developers in Vancouver Canada', 'mixed-use developers in Quebec Canada'. Exclude job boards and career sites."
    expanded_queries = query_generator.generate(user_query, number_of_queries=50, location="Canada")
    print("Expanded Queries:")
    for q in expanded_queries:
        print(f" - {q}")
