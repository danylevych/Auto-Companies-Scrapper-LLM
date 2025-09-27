import json
import hashlib
from pathlib import Path
from typing import List, Dict, Set, Optional
from datetime import datetime
from tqdm import tqdm

from modules.query_generator.query_generator import QueryGenerator
from modules.search.serper_search import SerperSearch
from modules.crawl.web_scraper import WebScraper
from modules.crawl.models import CompanyInfo
from utils.logger import create_scoped_logger


logger = create_scoped_logger(__name__)


class ScrapingPipeline:
    def __init__(self,
                 query_generator: QueryGenerator,
                 search_engine: SerperSearch,
                 web_scraper: WebScraper,
                 output_dir: str = "output",
                 batch_size: int = 50,
                ):
        """
        Initialize the scraping pipeline

        :param query_generator: Query generator instance
        :param search_engine: Search engine instance
        :param web_scraper: Web scraper instance
        :param output_dir: Directory to save results
        :param batch_size: Number of companies to process before saving
        """
        self.query_generator = query_generator
        self.search_engine = search_engine
        self.web_scraper = web_scraper
        self.output_dir = Path(output_dir)
        self.batch_size = batch_size

        # Create output directory
        self.output_dir.mkdir(exist_ok=True)

        # For deduplication
        self.seen_companies: Set[str] = set()
        self.all_companies: List[CompanyInfo] = []

        logger.info(f"Pipeline initialized with output directory: {self.output_dir}")

    def _generate_company_hash(self, company: CompanyInfo) -> str:
        """
        Generate a unique hash for a company based on website

        :param company: CompanyInfo object
        :return: Hash string for deduplication
        """
        unique_string = f"{company.website}".lower()
        return hashlib.md5(unique_string.encode()).hexdigest()

    def _deduplicate_companies(self, companies: List[CompanyInfo]) -> List[CompanyInfo]:
        """
        Remove duplicate companies from the list

        :param companies: List of CompanyInfo objects
        :return: Deduplicated list
        """
        unique_companies = []
        for company in companies:
            company_hash = self._generate_company_hash(company)
            if company_hash not in self.seen_companies:
                self.seen_companies.add(company_hash)
                unique_companies.append(company)

        return unique_companies

    def _save_batch(self, companies: List[CompanyInfo], batch_num: int) -> None:
        """
        Save a batch of companies to JSON file

        :param companies: List of CompanyInfo objects
        :param batch_num: Batch number for filename
        """
        if not companies:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"companies_batch_{batch_num:03d}_{timestamp}.json"
        filepath = self.output_dir / filename

        companies_data = [company.model_dump() for company in companies]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(companies_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved {len(companies)} companies to {filepath}")

    def _save_final_results(self, location: str = None, source_query: str = None) -> None:
        """
        Save final aggregated results to JSON and MongoDB

        :param location: Location context for the companies
        :param source_query: Original search query
        """
        if not self.all_companies:
            logger.warning("No companies to save")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"companies_final_{timestamp}.json"
        filepath = self.output_dir / filename

        # Save to JSON file
        companies_data = [company.model_dump() for company in self.all_companies]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(companies_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved final {len(self.all_companies)} companies to {filepath}")

        stats_filename = f"pipeline_stats_{timestamp}.json"
        stats_filepath = self.output_dir / stats_filename

        stats = {
            "total_companies": len(self.all_companies),
            "companies_with_phone": len([c for c in self.all_companies if c.phone]),
            "companies_with_address": len([c for c in self.all_companies if c.address]),
            "companies_with_linkedin": len([c for c in self.all_companies if c.linkedin]),
            "unique_websites": len(set(c.website for c in self.all_companies)),
            "location": location,
            "source_query": source_query,
            "timestamp": timestamp
        }

        with open(stats_filepath, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)

        logger.info(f"Saved pipeline statistics to {stats_filepath}")

    def run(self,
            user_query: str,
            num_queries: int = 5,
            max_results_per_query: int = 10,
            max_pages: int = 1,
            location: str = "NOT PROVIDED"
        ) -> List[CompanyInfo]:
        """
        Run the complete scraping pipeline

        :param user_query: Original user query
        :param num_queries: Number of expanded queries to generate
        :param max_results_per_query: Maximum search results per query
        :param max_pages: Maximum pages to search
        :return: List of unique CompanyInfo objects
        """
        logger.info(f"Starting pipeline for query: '{user_query}'")

        # Step 1: Generate search queries
        logger.info("Step 1: Generating search queries...")
        queries = self.query_generator.generate(user_query, num_queries)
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

        if not all_search_results:
            logger.error("No search results found, stopping pipeline")
            return []

        # Step 3: Process websites and extract company information
        logger.info("Step 3: Processing websites and extracting company information...")

        batch_companies = []
        batch_num = 1

        for result in tqdm(all_search_results, desc="Processing websites"):
            try:
                company_infos = self.web_scraper.process_site(result.website, result.title, location)

                if company_infos:
                    unique_companies = self._deduplicate_companies(company_infos)
                    batch_companies.extend(unique_companies)
                    self.all_companies.extend(unique_companies)

                    logger.info(f"Extracted {len(unique_companies)} unique companies from {result.website}")

                if len(batch_companies) >= self.batch_size:
                    self._save_batch(batch_companies, batch_num)
                    batch_companies = []
                    batch_num += 1

            except Exception as e:
                logger.error(f"Error processing {result.website}: {e}")
                continue

        if batch_companies:
            self._save_batch(batch_companies, batch_num)

        # Step 4: Save final results
        logger.info("Step 4: Saving final results...")
        self._save_final_results(location=location, source_query=user_query)

        logger.info(f"Pipeline completed successfully!")
        logger.info(f"Total unique companies extracted: {len(self.all_companies)}")

        return self.all_companies

    def load_existing_results(self, filepath: str) -> List[CompanyInfo]:
        """
        Load existing results from a JSON file

        :param filepath: Path to the JSON file
        :return: List of CompanyInfo objects
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            companies = [CompanyInfo(**item) for item in data]

            for company in companies:
                company_hash = self._generate_company_hash(company)
                self.seen_companies.add(company_hash)

            logger.info(f"Loaded {len(companies)} existing companies from {filepath}")
            return companies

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
                            ) -> List[CompanyInfo]:
        """
        Continue scraping from existing results

        :param existing_filepath: Path to existing results file
        :param user_query: Original user query
        :param num_queries: Number of expanded queries to generate
        :param max_results_per_query: Maximum search results per query
        :param max_pages: Maximum pages to search
        :return: List of all CompanyInfo objects (existing + new)
        """
        # Load existing results
        existing_companies = self.load_existing_results(existing_filepath)
        self.all_companies.extend(existing_companies)

        # Run normal pipeline
        new_companies = self.run(user_query, num_queries, max_results_per_query, max_pages, location)

        return self.all_companies
