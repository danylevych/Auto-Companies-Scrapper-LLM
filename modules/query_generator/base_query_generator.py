from typing import List
from abc import ABC, abstractmethod


class BaseQueryGenerator(ABC):
    @abstractmethod
    def generate(self, user_query: str, number_of_queries: int) -> List[str]:
        pass
