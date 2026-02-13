import json
import hashlib
from pathlib import Path
from typing import List, Dict, Set, Optional, Union
from datetime import datetime
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from modules.query_generator.query_generator import QueryGenerator
from modules.search.serper_search import SerperSearch
from modules.crawl.web_scraper import WebScraper
from utils.logger import create_scoped_logger


logger = create_scoped_logger(__name__)


class ScrapingPipeline:
    def __init__(self,
                 query_generator: QueryGenerator,
                 search_engine: SerperSearch,
                 web_scraper: WebScraper,
                 output_dir: str = "output",
                 batch_size: int = 50,
                 max_workers: int = 5,
                 sites_per_batch: int = 10,
                 extract_fields: Optional[List[str]] = None,
                ):
        """
        Initialize the scraping pipeline

        :param query_generator: Query generator instance
        :param search_engine: Search engine instance
        :param web_scraper: Web scraper instance
        :param output_dir: Directory to save results
        :param batch_size: Number of companies to process before saving
        :param max_workers: Number of threads for concurrent processing
        :param sites_per_batch: Number of sites to process in each threaded batch
        :param extract_fields: Fields to extract and include in output.
        """
        self.query_generator = query_generator
        self.search_engine = search_engine
        self.web_scraper = web_scraper
        self.output_dir = Path(output_dir)
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.sites_per_batch = sites_per_batch
        self.extract_fields = list(extract_fields) if extract_fields else []
        self._output_keys = set(self.extract_fields) | {"website_url"}

        # Create output directory
        self.output_dir.mkdir(exist_ok=True)

        # For deduplication and thread safety
        self.seen_companies: Set[str] = set()
        self.all_companies: List[dict] = []
        self._companies_lock = Lock()
        self._seen_lock = Lock()

        logger.info(f"Pipeline initialized with output directory: {self.output_dir}")
        logger.info(f"Threading enabled with {max_workers} workers, {sites_per_batch} sites per batch")

    def update_threading_config(self, max_workers: int = None, sites_per_batch: int = None, scraper_workers: int = None, request_delay: float = None):
        """
        Update threading configuration dynamically

        :param max_workers: Number of threads for pipeline processing
        :param sites_per_batch: Number of sites to process in each threaded batch
        :param scraper_workers: Number of threads for web scraper
        :param request_delay: Delay between requests in seconds
        """
        if max_workers is not None:
            self.max_workers = max_workers
            logger.info(f"Updated pipeline max_workers to {max_workers}")

        if sites_per_batch is not None:
            self.sites_per_batch = sites_per_batch
            logger.info(f"Updated sites_per_batch to {sites_per_batch}")

        if scraper_workers is not None:
            self.web_scraper.max_workers = scraper_workers
            logger.info(f"Updated web scraper max_workers to {scraper_workers}")

        if request_delay is not None:
            self.web_scraper.request_delay = request_delay
            logger.info(f"Updated web scraper request_delay to {request_delay}")

    def get_threading_stats(self) -> Dict[str, int]:
        """
        Get current threading configuration

        :return: Dictionary with current threading settings
        """
        return {
            "pipeline_max_workers": self.max_workers,
            "sites_per_batch": self.sites_per_batch,
            "scraper_max_workers": self.web_scraper.max_workers,
            "request_delay": self.web_scraper.request_delay
        }

    def _generate_company_hash(self, company: dict) -> str:
        """
        Generate a unique hash for a company based on website

        :param company: Company dict
        :return: Hash string for deduplication
        """
        unique_string = f"{company.get('website_url', '')}".lower()
        return hashlib.md5(unique_string.encode()).hexdigest()

    def _deduplicate_companies(self, companies: List[dict]) -> List[dict]:
        """
        Remove duplicate companies from the list (thread-safe)

        :param companies: List of company dicts
        :return: Deduplicated list
        """
        unique_companies = []
        for company in companies:
            company_hash = self._generate_company_hash(company)
            with self._seen_lock:
                if company_hash not in self.seen_companies:
                    self.seen_companies.add(company_hash)
                    unique_companies.append(company)

        return unique_companies

    def _save_batch(self, companies: List[dict], batch_num: int) -> None:
        """
        Save a batch of companies to JSON file

        :param companies: List of company dicts
        :param batch_num: Batch number for filename
        """
        if not companies:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"companies_batch_{batch_num:03d}_{timestamp}.json"
        filepath = self.output_dir / filename

        companies_data = [
            {k: v for k, v in company.items() if k in self._output_keys}
            for company in companies
        ]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(companies_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved {len(companies)} companies to {filepath}")

    def _save_final_results(self, location: str = None, source_query: str = None) -> None:
        """
        Save final aggregated results to JSON

        :param location: Location context for the companies
        :param source_query: Original search query
        """
        if not self.all_companies:
            logger.warning("No companies to save")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"companies_final_{timestamp}.json"
        filepath = self.output_dir / filename

        # Save to JSON file (only configured extract_fields + website_url)
        companies_data = [
            {k: v for k, v in company.items() if k in self._output_keys}
            for company in self.all_companies
        ]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(companies_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved final {len(self.all_companies)} companies to {filepath}")

        stats_filename = f"pipeline_stats_{timestamp}.json"
        stats_filepath = self.output_dir / stats_filename

        stats = {
            "total_companies": len(self.all_companies),
            "unique_websites": len(set(c.get("website_url", "") for c in self.all_companies)),
            "extract_fields": self.extract_fields,
            "location": location,
            "source_query": source_query,
            "timestamp": timestamp
        }

        # Dynamic stats: count non-None values for each field
        for field_name in self.extract_fields:
            count = len([c for c in self.all_companies if c.get(field_name)])
            stats[f"companies_with_{field_name}"] = count

        with open(stats_filepath, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)

        logger.info(f"Saved pipeline statistics to {stats_filepath}")

    def run(self,
            user_query: str,
            num_queries: int = 5,
            max_results_per_query: int = 10,
            max_pages: int = 1,
            location: str = "NOT PROVIDED"
        ) -> List[dict]:
        """
        Run the complete scraping pipeline

        :param user_query: Original user query
        :param num_queries: Number of expanded queries to generate
        :param max_results_per_query: Maximum search results per query
        :param max_pages: Maximum pages to search
        :return: List of unique company dicts
        """
        logger.info(f"Starting pipeline for query: '{user_query}'")

        # Step 1: Generate search queries
        logger.info("Step 1: Generating search queries...")
        queries = self.query_generator.generate(user_query, num_queries, location)
        logger.info(f"Generated {len(queries)} queries")

        if not queries:
            logger.error("No queries generated, stopping pipeline")
            return []

        # Step 2: Search for websites
        logger.info("Step 2: Searching for websites...")
        all_search_results = []

        for query in tqdm(queries, desc="Searching queries"):
            try:
                results = self.search_engine.search(query, max_results_per_query, max_pages)
                all_search_results.extend(results)
                logger.info(f"Query '{query}' returned {len(results)} results")
            except Exception as e:
                logger.error(f"Error searching for query '{query}': {e}")
                continue

        logger.info(f"Total search results: {len(all_search_results)}")

        # Deduplicate search results by URL to save resources
        unique_results = {}
        for result in all_search_results:
            # Normalize URL for deduplication (remove trailing slash, lowercase)
            url_key = result.website.strip().lower().rstrip('/')
            if url_key not in unique_results:
                unique_results[url_key] = result

        all_search_results = list(unique_results.values())
        logger.info(f"Unique search results after deduplication: {len(all_search_results)}")

        if not all_search_results:
            logger.error("No search results found, stopping pipeline")
            return []

        # Step 3: Process websites and extract company information
        logger.info("Step 3: Processing websites and extracting company information...")

        batch_companies = []
        batch_num = 1

        # Process sites in batches using threading
        sites_data = [(result.website, result.title) for result in all_search_results]

        # Split sites into batches for threaded processing
        for i in tqdm(range(0, len(sites_data), self.sites_per_batch), desc="Processing site batches"):
            batch_sites = sites_data[i:i + self.sites_per_batch]

            try:
                # Process this batch of sites concurrently
                batch_company_infos = self.web_scraper.process_sites_batch(batch_sites, location, user_query)

                if batch_company_infos:
                    unique_companies = self._deduplicate_companies(batch_company_infos)
                    batch_companies.extend(unique_companies)

                    with self._companies_lock:
                        self.all_companies.extend(unique_companies)

                    logger.info(f"Batch extracted {len(unique_companies)} unique companies from {len(batch_sites)} sites")

                if len(batch_companies) >= self.batch_size:
                    self._save_batch(batch_companies, batch_num)
                    batch_companies = []
                    batch_num += 1

            except Exception as e:
                logger.error(f"Error processing batch of {len(batch_sites)} sites: {e}")
                continue

        if batch_companies:
            self._save_batch(batch_companies, batch_num)

        # Step 4: Save final results
        logger.info("Step 4: Saving final results...")
        self._save_final_results(location=location, source_query=user_query)

        logger.info(f"Pipeline completed successfully!")
        logger.info(f"Total unique companies extracted: {len(self.all_companies)}")

        return self.all_companies

    @staticmethod
    def load_urls_from_file(filepath: str) -> List[str]:
        """
        Load URLs from a file. Supports JSON (array of strings) and plain text (one URL per line).

        :param filepath: Path to the file with URLs
        :return: List of URLs
        """
        path = Path(filepath)

        if not path.exists():
            raise FileNotFoundError(f"URLs file not found: {filepath}")

        content = path.read_text(encoding='utf-8').strip()

        if not content:
            raise ValueError(f"URLs file is empty: {filepath}")

        # Try to parse as JSON first
        if content.startswith('['):
            try:
                urls = json.loads(content)
                if not isinstance(urls, list):
                    raise ValueError("JSON file must contain an array of URLs")
                urls = [str(url).strip() for url in urls if str(url).strip()]
                logger.info(f"Loaded {len(urls)} URLs from JSON file: {filepath}")
                return urls
            except json.JSONDecodeError:
                pass

        # Fall back to plain text (one URL per line)
        urls = [line.strip() for line in content.splitlines() if line.strip() and not line.strip().startswith('#')]
        logger.info(f"Loaded {len(urls)} URLs from text file: {filepath}")
        return urls

    def run_from_urls(self,
                      urls: List[str],
                      location: str = "NOT PROVIDED",
                      user_query: str = "NOT PROVIDED"
                     ) -> List[dict]:
        """
        Run the scraping pipeline from a pre-defined list of URLs
        (skips query generation and search steps).

        :param urls: List of website URLs to scrape
        :param location: Location context for extraction
        :param user_query: Original user query context for extraction
        :return: List of unique company dicts
        """
        logger.info(f"Starting pipeline from {len(urls)} provided URLs")

        if not urls:
            logger.error("No URLs provided, stopping pipeline")
            return []

        # Deduplicate URLs
        unique_urls = {}
        for url in urls:
            url_normalized = url.strip().lower().rstrip('/')
            if url_normalized not in unique_urls:
                # Ensure URL has a scheme
                if not url.startswith(('http://', 'https://')):
                    url = f"https://{url}"
                unique_urls[url_normalized] = url

        urls = list(unique_urls.values())
        logger.info(f"Unique URLs after deduplication: {len(urls)}")

        # Prepare sites data (url, title) - use domain as placeholder title
        from urllib.parse import urlparse
        sites_data = []
        for url in urls:
            try:
                domain = urlparse(url).netloc or url
                sites_data.append((url, domain))
            except Exception:
                sites_data.append((url, url))

        # Process websites and extract company information
        logger.info("Processing websites and extracting company information...")

        batch_companies = []
        batch_num = 1

        for i in tqdm(range(0, len(sites_data), self.sites_per_batch), desc="Processing site batches"):
            batch_sites = sites_data[i:i + self.sites_per_batch]

            try:
                batch_company_infos = self.web_scraper.process_sites_batch(batch_sites, location, user_query)

                if batch_company_infos:
                    unique_companies = self._deduplicate_companies(batch_company_infos)
                    batch_companies.extend(unique_companies)

                    with self._companies_lock:
                        self.all_companies.extend(unique_companies)

                    logger.info(f"Batch extracted {len(unique_companies)} unique companies from {len(batch_sites)} sites")

                if len(batch_companies) >= self.batch_size:
                    self._save_batch(batch_companies, batch_num)
                    batch_companies = []
                    batch_num += 1

            except Exception as e:
                logger.error(f"Error processing batch of {len(batch_sites)} sites: {e}")
                continue

        if batch_companies:
            self._save_batch(batch_companies, batch_num)

        # Save final results
        logger.info("Saving final results...")
        self._save_final_results(location=location, source_query=user_query)

        logger.info(f"Pipeline completed successfully!")
        logger.info(f"Total unique companies extracted: {len(self.all_companies)}")

        return self.all_companies

    def load_existing_results(self, filepath: str) -> List[dict]:
        """
        Load existing results from a JSON file

        :param filepath: Path to the JSON file
        :return: List of company dicts
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            for company in data:
                company_hash = self._generate_company_hash(company)
                with self._seen_lock:
                    self.seen_companies.add(company_hash)

            logger.info(f"Loaded {len(data)} existing companies from {filepath}")
            return data

        except Exception as e:
            logger.error(f"Error loading existing results from {filepath}: {e}")
            return []

    def continue_from_existing(self,
                              existing_filepath: str,
                              user_query: str,
                              num_queries: int = 5,
                              max_results_per_query: int = 10,
                              max_pages: int = 1,
                              location: str = "NOT PROVIDED"
                            ) -> List[dict]:
        """
        Continue scraping from existing results

        :param existing_filepath: Path to existing results file
        :param user_query: Original user query
        :param num_queries: Number of expanded queries to generate
        :param max_results_per_query: Maximum search results per query
        :param max_pages: Maximum pages to search
        :return: List of all company dicts (existing + new)
        """
        # Load existing results
        existing_companies = self.load_existing_results(existing_filepath)
        self.all_companies.extend(existing_companies)

        # Run normal pipeline
        new_companies = self.run(user_query, num_queries, max_results_per_query, max_pages, location)

        return self.all_companies
