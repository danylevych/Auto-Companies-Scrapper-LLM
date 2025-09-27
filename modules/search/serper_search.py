import json
import requests
from typing import Any, Dict, Dict, List, Union

from .base_search import BaseSearch, SearchResult
from utils.logger import create_scoped_logger


logger = create_scoped_logger(__name__)


class SerperSearch(BaseSearch):
    BASE_URL = "https://google.serper.dev/search"

    def __init__(self, api_key: str):
        super().__init__()
        self.api_key = api_key

    def _make_search_results(self, data: List[Dict[str, Any]], page: int) -> List[SearchResult]:
        results = []
        for idx, item in enumerate(data):
            result = SearchResult(
                title=item.get("title"),
                website=item.get("link"),
                snippet=item.get("snippet"),
                position=idx + 1,
                page=page
            )
            results.append(result)
        return results

    def search(self, query: str, max_results: int, max_pages: int = 1) -> List[SearchResult]:
        if max_pages < 1:
            raise ValueError("Pages must be at least 1")

        search_results = []

        for page in range(1, max_results * max_pages // 10 + 1):
            try:

                payload = json.dumps({
                    "q": query,
                    "num": 10,
                    "page": page
                })

                headers = {
                    'X-API-KEY': self.api_key,
                    'Content-Type': 'application/json'
                }

                response = requests.post(
                    self.BASE_URL,
                    headers=headers,
                    data=payload
                )

                if response.status_code == 200:
                    data = response.json()


                    search_results.extend(self._make_search_results(data.get("organic", []), page))
                else:
                    logger.error(f"Error {response.status_code}: {response.text}")
            except Exception as e:
                logger.error(f"Exception occurred: {e}")

        return search_results

    def bulk_search(self,
                    queries: List[str],
                    max_results: int,
                    max_pages: int = 1,
                    unique: bool = True,
                    flatten: bool = True
                    ) -> Union[List[SearchResult], Dict[str, List[SearchResult]]]:
        if max_pages < 1:
            raise ValueError("Pages must be at least 1")

        results = {}
        for query in queries:
            results[query] = self.search(query, max_results, max_pages)

        if flatten:
            results = [item for sublist in results.values() for item in sublist]

        if unique:
            results = self._deduplicate_results(results)

        return results

    def _deduplicate_results(self, results: Union[List[SearchResult], Dict[str, List[SearchResult]]]) -> Union[List[SearchResult], Dict[str, List[SearchResult]]]:
        if isinstance(results, list):
            seen = set()
            unique_results = []
            for result in results:
                if result.website not in seen:
                    seen.add(result.website)
                    unique_results.append(result)
            return unique_results

        elif isinstance(results, dict):
            for query, res_list in results.items():
                seen = set()
                unique_res_list = []
                for result in res_list:
                    if result.website not in seen:
                        seen.add(result.website)
                        unique_res_list.append(result)
                results[query] = unique_res_list
            return results

        else:
            return results


if __name__ == "__main__":
    from core.configs import get_config
    serper_search = SerperSearch(api_key=get_config().SERPER_API_KEY)
    results = serper_search.bulk_search(["roofing contractors, Texas"], max_results=100, max_pages=2)
    print(results)
