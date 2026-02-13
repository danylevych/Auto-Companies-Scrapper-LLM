"""
Web scraper module for extracting company information from websites.

Uses dynamic Pydantic models (built from YAML config) for LLM tool calling
and regex patterns (also from config) as fallback extraction.
"""

import re
import yaml
import requests
from pathlib import Path
from fake_useragent import UserAgent
from typing import Dict, List, Optional, Set, Type
from bs4 import BeautifulSoup
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import time

from tenacity import (
    retry,
    wait_exponential,
    stop_after_attempt,
    retry_if_exception_type,
)

from modules.llm.prompts import (
    get_site_type_analysis_prompt,
    get_ranking_extraction_prompt,
    get_company_info_extraction_prompt,
)

from modules.llm.utils import invoke_with_model

from .base_crawl import BaseCrawler
from .models import (
    SiteAnalysis,
    SiteType,
    RankingExtractionResult,
)

from core.config_loader import FieldConfig
from utils.logger import create_scoped_logger


logger = create_scoped_logger(__name__)

# Default path for the excluded domains config
_EXCLUDED_DOMAINS_PATH = Path(__file__).resolve().parent.parent.parent / "configs" / "excluded_domains.yaml"


def _load_excluded_domains(path: Path = _EXCLUDED_DOMAINS_PATH) -> Set[str]:
    """
    Load excluded domains from a YAML config file.
    Each top-level key maps to a list of domain strings.

    :param path: Path to the YAML file.
    :return: Flat set of all excluded domain strings.
    """
    if not path.exists():
        logger.warning(f"Excluded domains file not found at {path}, using empty set")
        return set()

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        domains: Set[str] = set()
        for category, domain_list in raw.items():
            if isinstance(domain_list, list):
                for d in domain_list:
                    d = str(d).strip().lower()
                    domains.add(d)
                    domains.add(f"www.{d}")
        logger.info(f"Loaded {len(domains)} excluded domains from {path}")
        return domains
    except Exception as e:
        logger.error(f"Error loading excluded domains: {e}")
        return set()


class WebScraper(BaseCrawler):
    """
    Scrapes company information from individual company websites and ranking pages.

    Uses LLM (via dynamic Pydantic model) as the primary extraction method,
    with regex patterns from the field config as fallback.
    Excluded domains are loaded from ``configs/excluded_domains.yaml``.
    """

    def __init__(self,
                 api_key: str,
                 model: str = "gpt-4",
                 temperature: float = 0.1,
                 llm_parameters: Optional[dict] = None,
                 max_workers: int = 10,
                 request_delay: float = 0.5,
                 extract_fields: Optional[List[str]] = None,
                 field_configs: Optional[Dict[str, FieldConfig]] = None,
                 dynamic_model_class: Optional[Type[BaseModel]] = None,
                 prompt_templates: Optional[Dict[str, str]] = None,
                 field_guidance_overrides: Optional[Dict[str, str]] = None,
                 skip_site_analysis: bool = False,
                 excluded_domains_path: Optional[str] = None,
                ):
        """
        Initialize the WebScraper.

        :param api_key: OpenAI API key.
        :param model: LLM model name.
        :param temperature: LLM temperature.
        :param llm_parameters: Extra LLM parameters (e.g. reasoning_effort).
        :param max_workers: Thread count for concurrent processing.
        :param request_delay: Delay between HTTP requests (in seconds).
        :param extract_fields: Which field names to extract.
        :param field_configs: Full field definitions from config (for regex patterns).
        :param dynamic_model_class: Pydantic model class built from config for LLM tool calling.
        :param prompt_templates: Prompt template overrides keyed by prompt name.
        :param field_guidance_overrides: Per-field guidance strings from config.
        :param skip_site_analysis: If True, skip LLM site type analysis and treat all URLs as company pages.
        :param excluded_domains_path: Optional path to excluded domains YAML (defaults to configs/excluded_domains.yaml).
        """
        self.ua = UserAgent()
        self.max_workers = max_workers
        self.request_delay = request_delay
        self._request_lock = Lock()
        self.extract_fields = list(extract_fields) if extract_fields else []
        self.field_configs = field_configs or {}
        self.dynamic_model_class = dynamic_model_class
        self.prompt_templates = prompt_templates or {}
        self.field_guidance_overrides = field_guidance_overrides
        self.skip_site_analysis = skip_site_analysis

        # Load excluded domains from YAML
        ed_path = Path(excluded_domains_path) if excluded_domains_path else _EXCLUDED_DOMAINS_PATH
        self.excluded_domains = _load_excluded_domains(ed_path)

        self.llm = ChatOpenAI(
            api_key=api_key,
            model=model,
            temperature=temperature,
            **(llm_parameters or {})
        )

    # ── Domain filtering ──────────────────────────────────────────

    def _is_excluded_domain(self, url: str) -> bool:
        """
        Check whether the URL's domain is in the excluded set.

        :param url: URL to check.
        :return: True if the domain should be excluded.
        """
        try:
            from urllib.parse import urlparse
            domain = urlparse(url.lower()).netloc
            domain_clean = domain.replace('www.', '')

            for excluded in self.excluded_domains:
                excluded_clean = excluded.replace('www.', '')
                if (domain == excluded or
                    domain_clean == excluded_clean or
                    domain.endswith('.' + excluded) or
                    domain_clean.endswith('.' + excluded_clean)):
                    return True
            return False
        except Exception as e:
            logger.warning(f"Error checking domain for {url}: {e}")
            return False

    def _filter_excluded_urls(self, urls: List[str]) -> List[str]:
        """
        Remove URLs whose domains are excluded.

        :param urls: URL list to filter.
        :return: Filtered URL list.
        """
        filtered = []
        excluded_count = 0

        for url in urls:
            if self._is_excluded_domain(url):
                excluded_count += 1
                logger.debug(f"Excluded URL with blocked domain: {url}")
            else:
                filtered.append(url)

        if excluded_count > 0:
            logger.info(f"Filtered out {excluded_count} URLs with excluded domains")
        return filtered

    # ── HTTP ──────────────────────────────────────────────────────

    @retry(
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(2),
        retry=retry_if_exception_type((requests.RequestException, ValidationError)),
        reraise=False
    )
    def _get_html_content(self, url: str) -> Optional[str]:
        """
        Fetch HTML content from a URL with rate limiting.

        :param url: Website URL.
        :return: Raw HTML string or None on failure.
        """
        with self._request_lock:
            time.sleep(self.request_delay)

        headers = {
            'User-Agent': self.ua.random,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1'
        }
        response = requests.get(url, headers=headers, timeout=45)
        response.raise_for_status()
        return response.text

    # ── Site type analysis ────────────────────────────────────────

    def analyze_site_type(self, url: str, title: str) -> SiteAnalysis:
        """
        Classify a website as a company page or a ranking/listing page.

        :param url: Website URL.
        :param title: Website title from search results.
        :return: SiteAnalysis with site_type and confidence score.
        """
        return SiteAnalysis(site_type=SiteType.COMPANY, confidence=1.0)
        data = {"url": url, "title": title}
        result = invoke_with_model(
            get_site_type_analysis_prompt(template_override=self.prompt_templates.get("site_type_analysis")),
            self.llm, SiteAnalysis, data
        )
        if result:
            return result
        logger.error(f"Failed to analyze site type for {url}")
        return SiteAnalysis(site_type=SiteType.UNKNOWN, confidence=0.0)

    # ── Dynamic regex extraction ──────────────────────────────────

    def _extract_by_regex(self, soup: BeautifulSoup, field_name: str) -> List[str]:
        """
        Extract values for a field using its regex_patterns from config.

        :param soup: Parsed HTML.
        :param field_name: Field name to extract.
        :return: Deduplicated list of matched values.
        """
        cfg = self.field_configs.get(field_name)
        if not cfg or not cfg.regex_patterns:
            return []

        text = soup.get_text(" ", strip=True)
        links = [a.get('href', '') for a in soup.find_all('a', href=True)]
        all_content = " ".join([text] + links)

        results = []
        for pattern in cfg.regex_patterns:
            try:
                results.extend(re.findall(pattern, all_content, re.IGNORECASE))
            except re.error as e:
                logger.warning(f"Invalid regex for field '{field_name}': {pattern} — {e}")

        # Filter common false positives for email fields
        if field_name == "email":
            skip = {'example.com', 'sentry.io', 'wixpress.com', 'schema.org', 'yimg.com'}
            results = [r for r in results if r.split('@')[-1].lower() not in skip]

        return list(set(results))

    # ── LLM extraction ────────────────────────────────────────────

    def _extract_by_llm(self, soup: BeautifulSoup, location: str, user_query: str) -> Optional[dict]:
        """
        Extract company information using the dynamic Pydantic model via LLM tool calling.

        :param soup: Parsed HTML.
        :param location: Location context.
        :param user_query: Original user query.
        :return: Dict of extracted fields, or None on failure.
        """
        if not self.dynamic_model_class:
            logger.error("No dynamic model class configured — cannot extract via LLM")
            return None

        try:
            text = soup.get_text(" ", strip=True)[:12_000]
            response = invoke_with_model(
                get_company_info_extraction_prompt(
                    self.extract_fields,
                    template_override=self.prompt_templates.get("company_info_extraction"),
                    field_guidance_overrides=self.field_guidance_overrides,
                ),
                self.llm,
                self.dynamic_model_class,
                {"html_content": text, "location": location, "user_query": user_query}
            )
            return response.model_dump() if response else None
        except Exception as e:
            logger.error(f"Error invoking LLM for company info extraction: {e}")
            return None

    # ── Main extraction logic ─────────────────────────────────────

    def extract_company_info(self, url: str, title: str, location: str = "NOT PROVIDED", user_query: str = "NOT PROVIDED") -> Optional[dict]:
        """
        Extract company information from a website.
        Returns a dict with all requested fields + ``website_url``.

        Extraction order: LLM first, then regex fallback for any missing values.

        :param url: Website URL.
        :param title: Website title.
        :param location: Location context.
        :param user_query: Original user query.
        :return: Company data dict, or None on failure.
        """
        try:
            html_content = self._get_html_content(url)
            if not html_content:
                return None

            soup = BeautifulSoup(html_content, 'html.parser')

            # Regex fallbacks for fields that have patterns defined
            regex_results: Dict[str, List[str]] = {}
            for field_name in self.extract_fields:
                matches = self._extract_by_regex(soup, field_name)
                if matches:
                    regex_results[field_name] = matches

            # Primary extraction via LLM
            llm_data = self._extract_by_llm(soup, location, user_query)

            # Merge: prefer LLM values, fall back to regex
            result = {"website_url": url}

            for field_name in self.extract_fields:
                llm_value = llm_data.get(field_name) if llm_data else None
                regex_fallback = regex_results.get(field_name, [])

                if llm_value:
                    result[field_name] = llm_value
                elif regex_fallback:
                    cfg = self.field_configs.get(field_name)
                    if cfg and cfg.type.startswith("list"):
                        result[field_name] = regex_fallback
                    else:
                        result[field_name] = regex_fallback[0]
                else:
                    result[field_name] = None

            # Ensure company_name always has a value
            if "company_name" in result and not result["company_name"]:
                result["company_name"] = title

            return result

        except Exception as e:
            logger.error(f"Error extracting company info from {url}: {e}")
            return None

    # ── Ranking page extraction ───────────────────────────────────

    def extract_ranking_urls(self, url: str, title: str) -> RankingExtractionResult:
        """
        Extract company URLs from a ranking or listing page.

        :param url: Ranking page URL.
        :param title: Page title.
        :return: RankingExtractionResult with company URLs.
        """
        try:
            html_content = self._get_html_content(url)
            if not html_content:
                return RankingExtractionResult(company_urls=[])

            soup = BeautifulSoup(html_content, 'html.parser')
            for script in soup(["script", "style"]):
                script.decompose()

            text_content = soup.get_text(" ", strip=True)[:24_000]

            ranking_result = invoke_with_model(
                get_ranking_extraction_prompt(template_override=self.prompt_templates.get("ranking_extraction")),
                self.llm,
                RankingExtractionResult,
                {"html_content": text_content}
            )

            if not ranking_result:
                logger.error(f"Failed to extract ranking URLs for {url}")
                return RankingExtractionResult(company_urls=[])

            # Validate and normalize URLs
            valid_urls = []
            for candidate in ranking_result.company_urls:
                if candidate.startswith(('http://', 'https://')):
                    valid_urls.append(candidate)
                elif candidate.startswith('www.'):
                    valid_urls.append(f"https://{candidate}")

            return RankingExtractionResult(company_urls=self._filter_excluded_urls(valid_urls))

        except Exception as e:
            logger.error(f"Error extracting URLs from ranking site {url}: {e}")
            return RankingExtractionResult(company_urls=[])

    # ── Site processing ───────────────────────────────────────────

    def process_site(self, url: str, title: str, location: str, user_query: str) -> List[dict]:
        """
        Process a website: classify its type and extract company data.

        :param url: Website URL.
        :param title: Website title.
        :param location: Location context.
        :param user_query: Original user query.
        :return: List of company data dicts extracted from this site.
        """
        if self._is_excluded_domain(url):
            logger.info(f"Skipping excluded domain: {url}")
            return []

        logger.info(f"Processing site: {url} - {title}")

        company_infos = []

        if self.skip_site_analysis:
            # Treat every URL as a company page (skip LLM classification)
            company_info = self.extract_company_info(url, title, location, user_query)
            if company_info:
                company_infos.append(company_info)
            return company_infos

        analysis = self.analyze_site_type(url, title)
        logger.info(f"Site analysis: {analysis.site_type} (confidence: {analysis.confidence})")

        if analysis.confidence < 0.3:
            logger.warning(f"Low confidence in site type analysis for {url}")
            return []

        if analysis.site_type == SiteType.COMPANY:
            company_info = self.extract_company_info(url, title, location, user_query)
            if company_info:
                company_infos.append(company_info)

        elif analysis.site_type == SiteType.RANKING:
            ranking_result = self.extract_ranking_urls(url, title)
            logger.info(f"Found {len(ranking_result.company_urls)} company URLs in ranking site")
            company_infos.extend(self._process_company_urls_threaded(ranking_result.company_urls, location, user_query))

        logger.info(f"Extracted {len(company_infos)} company records from {url}")
        return company_infos

    # ── Threaded helpers ──────────────────────────────────────────

    def _process_single_company_url(self, company_url: str, location: str, user_query: str) -> Optional[dict]:
        """Process a single company URL from a ranking page."""
        try:
            if self._is_excluded_domain(company_url):
                logger.debug(f"Skipping excluded company URL: {company_url}")
                return None

            html_content = self._get_html_content(company_url)
            if html_content:
                soup = BeautifulSoup(html_content, 'html.parser')
                company_title = soup.title.string if soup.title else company_url
                return self.extract_company_info(company_url, company_title, location=location, user_query=user_query)
        except Exception as e:
            logger.error(f"Error processing company URL {company_url}: {e}")
        return None

    def _process_company_urls_threaded(self, company_urls: List[str], location: str, user_query: str) -> List[dict]:
        """Process multiple company URLs concurrently."""
        company_infos = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_url = {
                executor.submit(self._process_single_company_url, url, location, user_query): url
                for url in company_urls
            }
            for future in as_completed(future_to_url):
                url = future_to_url[future]
                try:
                    info = future.result()
                    if info:
                        company_infos.append(info)
                except Exception as e:
                    logger.error(f"Error processing URL {url} in thread: {e}")

        logger.info(f"Processed {len(company_urls)} URLs, extracted {len(company_infos)} records")
        return company_infos

    def process_sites_batch(self, sites_data: List[tuple], location: str, user_query: str) -> List[dict]:
        """
        Process multiple sites concurrently.

        :param sites_data: List of (url, title) tuples.
        :param location: Location context.
        :param user_query: Original user query.
        :return: All extracted company dicts.
        """
        all_infos = []

        def process_single(site_data):
            url, title = site_data
            try:
                return self.process_site(url, title, location, user_query)
            except Exception as e:
                logger.error(f"Error processing site {url}: {e}")
                return []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_site = {
                executor.submit(process_single, sd): sd for sd in sites_data
            }
            completed = 0
            total = len(future_to_site)

            for future in as_completed(future_to_site):
                completed += 1
                url, title = future_to_site[future]
                try:
                    infos = future.result(timeout=300)
                    all_infos.extend(infos)
                    logger.info(f"[{completed}/{total}] Processed {url}: {len(infos)} companies")
                except Exception as e:
                    logger.error(f"[{completed}/{total}] Error processing {url}: {e}")

        logger.info(f"Batch: {len(sites_data)} sites → {len(all_infos)} companies")
        return all_infos
