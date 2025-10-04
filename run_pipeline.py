#!/usr/bin/env python3
"""
Main script to run the scraping pipeline
"""

import argparse
from core.configs import get_config
from core.pipeline import ScrapingPipeline
from modules.query_generator.query_generator import QueryGenerator
from modules.search.serper_search import SerperSearch
from modules.crawl.web_scraper import WebScraper
from utils.logger import create_scoped_logger


logger = create_scoped_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run the company scraping pipeline")
    parser.add_argument("query", help="Search query for companies (e.g., 'roofing contractors in Texas')")
    parser.add_argument("--num-queries", type=int, default=12, help="Number of expanded queries to generate")
    parser.add_argument("--max-results", type=int, default=70, help="Maximum search results per query")
    parser.add_argument("--max-pages", type=int, default=2, help="Maximum pages to search")
    parser.add_argument("--batch-size", type=int, default=50, help="Batch size for saving results")
    parser.add_argument("--output-dir", default="output", help="Output directory for results")
    parser.add_argument("--model", default="gpt-5-nano", help="LLM model to use")
    parser.add_argument("--continue-from", help="Continue from existing results file")
    parser.add_argument("--location", default="NOT PROVIDED", help="Location context for scraping")
    parser.add_argument("--max-workers", type=int, default=5, help="Number of threads for concurrent processing")
    parser.add_argument("--sites-per-batch", type=int, default=10, help="Number of sites to process in each threaded batch")
    parser.add_argument("--scraper-workers", type=int, default=10, help="Number of threads for web scraper")
    parser.add_argument("--request-delay", type=float, default=0.5, help="Delay between requests in seconds")

    args = parser.parse_args()

    config = get_config()

    if not config.OPENAI_API_KEY:
        logger.error("OPENAI_API_KEY not found in environment variables")
        return

    if not config.SERPER_API_KEY:
        logger.error("SERPER_API_KEY not found in environment variables")
        return

    logger.info("Initializing pipeline components...")

    query_generator = QueryGenerator(
        api_key=config.OPENAI_API_KEY,
        model="gpt-4.1-mini",
        temperature=0.5,
        # llm_parameters={"reasoning_effort": "low"}
    )

    search_engine = SerperSearch(api_key=config.SERPER_API_KEY)

    web_scraper = WebScraper(
        api_key=config.OPENAI_API_KEY,
        model=args.model,
        temperature=1,
        llm_parameters={"reasoning_effort": "low"},
        max_workers=args.scraper_workers,
        request_delay=args.request_delay
    )

    pipeline = ScrapingPipeline(
        query_generator=query_generator,
        search_engine=search_engine,
        web_scraper=web_scraper,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        sites_per_batch=args.sites_per_batch
    )

    try:
        if args.continue_from:
            logger.info(f"Continuing from existing results: {args.continue_from}")
            companies = pipeline.continue_from_existing(
                existing_filepath=args.continue_from,
                user_query=args.query,
                num_queries=args.num_queries,
                max_results_per_query=args.max_results,
                max_pages=args.max_pages,
                location=args.location
            )
        else:
            logger.info("Starting fresh pipeline run")
            companies = pipeline.run(
                user_query=args.query,
                num_queries=args.num_queries,
                max_results_per_query=args.max_results,
                max_pages=args.max_pages,
                location=args.location
            )

        print(f"\n{'='*50}")
        print(f"PIPELINE COMPLETED SUCCESSFULLY")
        print(f"{'='*50}")
        print(f"Total companies found: {len(companies)}")
        print(f"Companies with phone: {len([c for c in companies if c.phone])}")
        print(f"Companies with address: {len([c for c in companies if c.address])}")
        print(f"Companies with LinkedIn: {len([c for c in companies if c.linkedin])}")
        print(f"Output directory: {args.output_dir}")
        print(f"{'='*50}")

    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        print(f"\nPipeline interrupted. Partial results saved in {args.output_dir}")
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        print(f"Pipeline failed. Check logs for details. Error: {e}")


if __name__ == "__main__":
    main()
