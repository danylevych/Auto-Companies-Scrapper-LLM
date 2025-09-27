from abc import ABC, abstractmethod
from typing import List, Dict, Optional
from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    title    : str           = Field(..., description="Title of the search result")
    website  : str           = Field(..., description="Link to the search result")
    snippet  : Optional[str] = Field(None, description="Snippet of the search result")
    position : int           = Field(None, description="Position of the result in the search results")
    page     : int           = Field(None, description="Page number of the search results")


class BaseSearch(ABC):
    @abstractmethod
    def search(self, query: str, max_results: int, max_pages: int = 1) -> List[SearchResult]:
        pass

    @abstractmethod
    def bulk_search(self, queries: List[str], max_results: int, max_pages: int = 1) -> Dict[str, List[SearchResult]]:
        pass
