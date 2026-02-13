#!/usr/bin/env python3
"""
Main script to run the scraping pipeline
"""

import argparse
from core.configs import get_config
from core.config_loader import build_dynamic_model
from core.pipeline import ScrapingPipeline
from modules.query_generator.query_generator import QueryGenerator
from modules.search.serper_search import SerperSearch
from modules.crawl.web_scraper import WebScraper
from modules.crawl.models import resolve_extract_fields
from utils.logger import create_scoped_logger


logger = create_scoped_logger(__name__)


def _build_field_guidance_overrides(pipeline_config) -> dict | None:
    """Convert YAML extract_fields config into a flat {field: guidance} dict."""
    if not pipeline_config.extract_fields:
        return None
    return {
        name: cfg.guidance
        for name, cfg in pipeline_config.extract_fields.items()
        if cfg.guidance
    }


def _build_prompt_templates(pipeline_config) -> dict:
    """Collect non-None prompt overrides into a dict keyed by prompt name."""
    prompts = pipeline_config.prompts
    templates = {}
    if prompts.query_expansion:
        templates["query_expansion"] = prompts.query_expansion
    if prompts.site_type_analysis:
        templates["site_type_analysis"] = prompts.site_type_analysis
    if prompts.ranking_extraction:
        templates["ranking_extraction"] = prompts.ranking_extraction
    if prompts.company_info_extraction:
        templates["company_info_extraction"] = prompts.company_info_extraction
    return templates


def main():
    parser = argparse.ArgumentParser(description="Run the company scraping pipeline")
    parser.add_argument("query", nargs='?', default=None, help="Search query for companies (e.g., 'roofing contractors in Texas'). Not required when using --urls or --urls-file.")
    parser.add_argument("--num-queries", type=int, default=12, help="Number of expanded queries to generate")
    parser.add_argument("--max-results", type=int, default=70, help="Maximum search results per query")
    parser.add_argument("--max-pages", type=int, default=2, help="Maximum pages to search")
    parser.add_argument("--batch-size", type=int, default=50, help="Batch size for saving results")
    parser.add_argument("--output-dir", default="output", help="Output directory for results")
    parser.add_argument("--model", default=None, help="LLM model to use (overrides config)")
    parser.add_argument("--continue-from", help="Continue from existing results file")
    parser.add_argument("--location", default="NOT PROVIDED", help="Location context for scraping")
    parser.add_argument("--max-workers", type=int, default=5, help="Number of threads for concurrent processing")
    parser.add_argument("--sites-per-batch", type=int, default=10, help="Number of sites to process in each threaded batch")
    parser.add_argument("--scraper-workers", type=int, default=10, help="Number of threads for web scraper")
    parser.add_argument("--request-delay", type=float, default=0.5, help="Delay between requests in seconds")

    # Configuration file
    parser.add_argument("--config", default=None, help="Path to YAML pipeline config (default: configs/default.yaml)")

    # URL-based scraping options
    parser.add_argument("--urls", nargs='+', help="List of URLs to scrape directly (skips query generation and search)")
    parser.add_argument("--urls-file", help="Path to a file with URLs to scrape (JSON array or one URL per line)")

    # Which fields to extract and save
    parser.add_argument(
        "--fields",
        default="full",
        help="Fields to extract: 'full' (all from config), 'minimal' (first 4), or comma-separated list"
    )

    args = parser.parse_args()

    # Determine the mode of operation
    urls_mode = args.urls is not None or args.urls_file is not None
    query_mode = args.query is not None

    if not urls_mode and not query_mode:
        parser.error("Either provide a search query or use --urls / --urls-file to provide URLs directly.")

    config = get_config(config_path=args.config)
    pcfg = config.pipeline  # PipelineConfig from YAML

    # Resolve fields from config
    available_fields = list(pcfg.extract_fields.keys())

    try:
        extract_fields = resolve_extract_fields(args.fields, available_fields)
    except ValueError as e:
        parser.error(str(e))

    if not config.OPENAI_API_KEY:
        logger.error("OPENAI_API_KEY not found in environment variables")
        return

    if not urls_mode and not config.SERPER_API_KEY:
        logger.error("SERPER_API_KEY not found in environment variables")
        return

    logger.info("Initializing pipeline components...")

    # Build dynamic Pydantic model from config fields (only requested fields)
    selected_field_configs = {k: v for k, v in pcfg.extract_fields.items() if k in extract_fields}
    dynamic_model_class = build_dynamic_model(selected_field_configs)

    # Resolve model settings from config
    qg_cfg = pcfg.models.query_generator
    ws_cfg = pcfg.models.web_scraper
    prompt_templates = _build_prompt_templates(pcfg)
    field_guidance_overrides = _build_field_guidance_overrides(pcfg)

    # Query generator and search engine are only needed in query mode
    query_generator = None
    search_engine = None

    if not urls_mode:
        query_generator = QueryGenerator(
            api_key=config.OPENAI_API_KEY,
            model=qg_cfg.model,
            temperature=qg_cfg.temperature,
            llm_parameters=qg_cfg.parameters or None,
            prompt_template=prompt_templates.get("query_expansion"),
        )
        search_engine = SerperSearch(api_key=config.SERPER_API_KEY)

    scraper_model = args.model or ws_cfg.model
    web_scraper = WebScraper(
        api_key=config.OPENAI_API_KEY,
        model=scraper_model,
        temperature=ws_cfg.temperature,
        llm_parameters=ws_cfg.parameters or None,
        max_workers=args.scraper_workers,
        request_delay=args.request_delay,
        extract_fields=extract_fields,
        field_configs=selected_field_configs,
        dynamic_model_class=dynamic_model_class,
        prompt_templates=prompt_templates,
        field_guidance_overrides=field_guidance_overrides,
        skip_site_analysis=pcfg.skip_site_analysis,
    )

    pipeline = ScrapingPipeline(
        query_generator=query_generator,
        search_engine=search_engine,
        web_scraper=web_scraper,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        sites_per_batch=args.sites_per_batch,
        extract_fields=extract_fields,
    )

    try:
        if urls_mode:
            # Collect URLs from --urls and/or --urls-file
            all_urls = []

            if args.urls:
                all_urls.extend(args.urls)
                logger.info(f"Received {len(args.urls)} URLs from command line")

            if args.urls_file:
                file_urls = ScrapingPipeline.load_urls_from_file(args.urls_file)
                all_urls.extend(file_urls)
                logger.info(f"Loaded {len(file_urls)} URLs from file: {args.urls_file}")

            if not all_urls:
                logger.error("No URLs provided")
                return

            logger.info(f"Starting URL-based pipeline with {len(all_urls)} URLs")
            companies = pipeline.run_from_urls(
                urls=all_urls,
                location=args.location,
                user_query=args.query or "NOT PROVIDED"
            )

        elif args.continue_from:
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
        print(f"Fields extracted: {', '.join(extract_fields)}")

        # Dynamic per-field stats
        for field_name in extract_fields:
            count = len([c for c in companies if c.get(field_name)])
            print(f"Companies with {field_name}: {count}")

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
