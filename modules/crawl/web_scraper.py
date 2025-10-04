import re
import requests
from fake_useragent import UserAgent
from typing import List, Optional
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
    BaseCompanyInfo,
    CompanyInfo,
    SiteAnalysis,
    SiteType,
    RankingExtractionResult
)
from utils.logger import create_scoped_logger


logger = create_scoped_logger(__name__)


class WebScraper(BaseCrawler):
    def __init__(self,
                 api_key: str,
                 model: str = "gpt-4",
                 temperature: float = 0.1,
                 llm_parameters: Optional[dict] = None,
                 max_workers: int = 10,
                 request_delay: float = 0.5
                ):
        self.ua = UserAgent()
        self.max_workers = max_workers
        self.request_delay = request_delay
        self._request_lock = Lock()

        self.llm = ChatOpenAI(
            api_key=api_key,
            model=model,
            temperature=temperature,
            **(llm_parameters or {})
        )

    @retry(
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(2),
        retry=retry_if_exception_type((requests.RequestException, ValidationError, )),
        reraise=False
    )
    def _get_html_content(self, url: str) -> Optional[str]:
        """
        Fetch HTML content from URL with rate limiting

        :param url: Website URL
        :return: HTML content as string or None if failed
        """
        # Rate limiting to be respectful to servers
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

    def analyze_site_type(self, url: str, title: str) -> SiteAnalysis:
        """
        Analyze whether the site is a company site or ranking site

        :param url: Website URL
        :param title: Website title
        :return: SiteAnalysis object with site type and confidence
        """
        data = {
            "url": url,
            "title": title
        }
        result = invoke_with_model(get_site_type_analysis_prompt(), self.llm, SiteAnalysis, data)
        if result:
            return result
        else:
            logger.error(f"Failed to analyze site type for {url}")
            return SiteAnalysis(site_type=SiteType.UNKNOWN, confidence=0.0)

    def _extract_phone_numbers(self, soup: BeautifulSoup) -> List[str]:
        """
        Extract phone numbers using regex

        :param text: Text content to search
        :return: List of extracted phone numbers
        """
        text = soup.get_text(" ", strip=True)
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace

        # Multiple phone number patterns
        patterns = [
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',  # 123-456-7890, 123.456.7890, 1234567890
            r'\(\d{3}\)\s*\d{3}[-.]?\d{4}',   # (123) 456-7890
            r'\+1[-.]?\d{3}[-.]?\d{3}[-.]?\d{4}',  # +1-123-456-7890
            r'\b\d{3}\s\d{3}\s\d{4}\b'        # 123 456 7890
        ]

        phones = []
        for pattern in patterns:
            phones.extend(re.findall(pattern, text))

        return list(set(phones))


    def _extract_linkedin_urls(self, soup: BeautifulSoup) -> List[str]:
        """
        Extract LinkedIn URLs using regex from all links in the page

        :param soup: BeautifulSoup object
        :return: List of extracted LinkedIn URLs
        """
        links = [a.get('href') for a in soup.find_all('a', href=True)]
        text = soup.get_text(" ", strip=True)
        all_content = " ".join([text] + links)

        pattern = r'https?://(?:www\.)?linkedin\.com/(?:company|in)/[a-zA-Z0-9_-]+'
        return list(set(re.findall(pattern, all_content)))

    def _extract_addresses(self, soup: BeautifulSoup) -> List[str]:
        """
        Extract addresses using regex (basic implementation)

        :param text: Text content to search
        :return: List of extracted addresses
        """
        text = soup.get_text(" ", strip=True)

        # This is a simplified address extraction - can be improved
        patterns = [
            r'\d+\s+[A-Za-z\s]+(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd|Way|Court|Ct|Place|Pl)\s*,?\s*[A-Za-z\s]+,?\s*[A-Z]{2}\s*\d{5}',
            r'\d+\s+[A-Za-z\s]+,\s*[A-Za-z\s]+,\s*[A-Z]{2}\s*\d{5}'
        ]

        addresses = []
        for pattern in patterns:
            addresses.extend(re.findall(pattern, text, re.IGNORECASE))

        return list(set(addresses))

    def _extract_by_llm(self, soup: BeautifulSoup, location: str, user_query: str) -> Optional[BaseCompanyInfo]:
        """
        Extract company information using LLM

        :param text: Text content to analyze
        :param location: Location context for the company
        :return: BaseCompanyInfo object or None if extraction failed
        """
        try:
            text = soup.get_text(" ", strip=True)[:12_000]
            response = invoke_with_model(
                get_company_info_extraction_prompt(),
                self.llm,
                BaseCompanyInfo,
                {"html_content": text, "location": location, "user_query": user_query}
            )
            return response
        except Exception as e:
            logger.error(f"Error invoking LLM for company info extraction: {e}")
            return None

    def extract_company_info(self, url: str, title: str, location: str="NOT PROVIDED", user_query: str="NOT PROVIDED") -> Optional[CompanyInfo]:
        """
        Extract company information from a company website

        :param url: Website URL
        :param title: Website title
        :return: CompanyInfo object or None if extraction failed
        """
        try:
            html_content = self._get_html_content(url)
            if not html_content:
                return None

            soup = BeautifulSoup(html_content, 'html.parser')

            # Extract information using regex
            phones = self._extract_phone_numbers(soup)
            linkedin_urls = self._extract_linkedin_urls(soup)
            addresses = self._extract_addresses(soup)

            # Extract company name from title or h1 tag
            company_name = title

            base_company_info = self._extract_by_llm(soup, location, user_query)
            if base_company_info:
                return CompanyInfo(
                    phone=base_company_info.phone or (phones[0] if phones else None),
                    address=base_company_info.address or (addresses[0] if addresses else None),
                    company=base_company_info.company or company_name,
                    description=base_company_info.description,
                    website=url,
                    linkedin=base_company_info.linkedin or (linkedin_urls[0] if linkedin_urls else None),
                    size=base_company_info.size or None,
                    is_relevant=base_company_info.is_relevant or None
                )

            return CompanyInfo(
                phone=phones[0] if phones else None,
                address=addresses[0] if addresses else None,
                company=company_name,
                website=url,
                linkedin=linkedin_urls[0] if linkedin_urls else None
            )
        except Exception as e:
            logger.error(f"Error extracting company info from {url}: {e}")
            return None

    def extract_ranking_urls(self, url: str, title: str) -> RankingExtractionResult:
        """
        Extract company URLs from a ranking/listing website

        :param url: Website URL
        :param title: Website title
        :return: RankingExtractionResult with list of company URLs
        """
        try:
            html_content = self._get_html_content(url)
            if not html_content:
                return RankingExtractionResult(company_urls=[])

            # Limit HTML content to avoid token limits
            soup = BeautifulSoup(html_content, 'html.parser')

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            # Get text content and limit it
            text_content = soup.get_text(" ", strip=True)[:24_000]  # Limit to 24k characters

            ranking_result = invoke_with_model(
                get_ranking_extraction_prompt(),
                self.llm,
                RankingExtractionResult,
                {"html_content": text_content}
            )

            if not ranking_result:
                logger.error(f"Failed to extract ranking URLs for {url}")
                return RankingExtractionResult(company_urls=[])

            # Filter and validate URLs
            valid_urls = []
            for url_candidate in ranking_result.company_urls:
                if url_candidate.startswith(('http://', 'https://')):
                    valid_urls.append(url_candidate)
                elif url_candidate.startswith('www.'):
                    valid_urls.append(f"https://{url_candidate}")

            return RankingExtractionResult(company_urls=valid_urls)

        except Exception as e:
            logger.error(f"Error extracting URLs from ranking site {url}: {e}")
            return RankingExtractionResult(company_urls=[])

    def process_site(self, url: str, title: str, location: str, user_query: str) -> List[CompanyInfo]:
        """
        Main method to process a site and return company information

        :param url: Website URL
        :param title: Website title
        :return: List of CompanyInfo objects extracted from the site
        """
        logger.info(f"Processing site: {url} - {title}")
        analysis = self.analyze_site_type(url, title)
        logger.info(f"Site analysis: {analysis.site_type} (confidence: {analysis.confidence})")

        if analysis.confidence < 0.3:
            logger.warning(f"Low confidence in site type analysis for {url}")
            return []

        company_infos = []

        if analysis.site_type == SiteType.COMPANY:
            company_info = self.extract_company_info(url, title, location, user_query)
            if company_info:
                company_infos.append(company_info)

        elif analysis.site_type == SiteType.RANKING:
            ranking_result = self.extract_ranking_urls(url, title)
            logger.info(f"Found {len(ranking_result.company_urls)} company URLs in ranking site")

            # Process company URLs in parallel
            company_infos.extend(self._process_company_urls_threaded(ranking_result.company_urls, location, user_query))

        logger.info(f"Extracted {len(company_infos)} company records from {url}")
        return company_infos

    def _process_single_company_url(self, company_url: str, location: str, user_query: str) -> Optional[CompanyInfo]:
        """
        Process a single company URL and extract company information

        :param company_url: Company website URL
        :param location: Location context
        :return: CompanyInfo object or None if extraction failed
        """
        try:
            html_content = self._get_html_content(company_url)
            if html_content:
                soup = BeautifulSoup(html_content, 'html.parser')
                company_title = soup.title.string if soup.title else company_url
                return self.extract_company_info(company_url, company_title, location=location, user_query=user_query)
        except Exception as e:
            logger.error(f"Error processing company URL {company_url}: {e}")
        return None

    def _process_company_urls_threaded(self, company_urls: List[str], location: str, user_query: str) -> List[CompanyInfo]:
        """
        Process multiple company URLs concurrently using threads

        :param company_urls: List of company URLs to process
        :param location: Location context
        :return: List of extracted CompanyInfo objects
        """
        company_infos = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_url = {
                executor.submit(self._process_single_company_url, url, location, user_query): url
                for url in company_urls
            }

            # Collect results as they complete
            for future in as_completed(future_to_url):
                url = future_to_url[future]
                try:
                    company_info = future.result()
                    if company_info:
                        company_infos.append(company_info)
                except Exception as e:
                    logger.error(f"Error processing URL {url} in thread: {e}")

        logger.info(f"Processed {len(company_urls)} URLs, extracted {len(company_infos)} company records")
        return company_infos

    def process_sites_batch(self, sites_data: List[tuple], location: str, user_query: str) -> List[CompanyInfo]:
        """
        Process multiple sites concurrently using threads

        :param sites_data: List of tuples containing (url, title) for each site
        :param location: Location context
        :return: List of all extracted CompanyInfo objects
        """
        all_company_infos = []

        def process_single_site(site_data):
            url, title = site_data
            try:
                return self.process_site(url, title, location, user_query)
            except Exception as e:
                logger.error(f"Error processing site {url}: {e}")
                return []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all site processing tasks
            future_to_site = {
                executor.submit(process_single_site, site_data): site_data
                for site_data in sites_data
            }

            # Collect results as they complete with progress tracking
            completed = 0
            total = len(future_to_site)

            for future in as_completed(future_to_site):
                completed += 1
                site_data = future_to_site[future]
                url, title = site_data
                try:
                    company_infos = future.result(timeout=300)  # 5 minute timeout per site
                    all_company_infos.extend(company_infos)
                    logger.info(f"[{completed}/{total}] Processed site {url}: extracted {len(company_infos)} companies")
                except Exception as e:
                    logger.error(f"[{completed}/{total}] Error processing site {url}: {e}")

        logger.info(f"Batch processed {len(sites_data)} sites, total companies extracted: {len(all_company_infos)}")
        return all_company_infos


if __name__ == "__main__":
    from modules.search.serper_search import SearchResult
    from core.configs import get_config

    search_results = [
        # SearchResult(title='Find A Licensed Texas Roofing Company – RCAT', website='https://www.rcat.net/consumers.html', snippet='To find a RCAT Licensed Roofing Contractors in your area, search our directory by your zip code using the "Find A Contractor" link on this page.', position=1, page=1),
        # SearchResult(title='Holden Roofing - A Texas roofing company since 1961', website='https://holdenroofing.com/', snippet='From small repairs to complete roof replacements, Holden Roofing has stood for quality in Texas roofing workmanship for over 50 years.', position=2, page=1),
        # SearchResult(title='Roofing Contractor | Ntrca | Texas', website='https://www.ntrca.com/', snippet='Looking for a professional roofing contractor in North Texas? Use our directory to find certified roofing contractors near you. Trust NTRCA for reliable ...', position=3, page=1),
        SearchResult(title='Best Commercial Roofing Company in DFW - Texas Roof ...', website='https://texasroof.com/', snippet='Texas Roof Management INC was awarded Best Roofing Company 2022 by Construction Business Review. Read the article.', position=4, page=1),
        # SearchResult(title='The 20 Best Roofing Companies Serving Dallas Fort Worth Houston', website='https://www.cedur.com/best-roofing-companies-dallas-fort-worth-texas', snippet='1. Kidd Roofing | Your Trusted Professional Roofing Company in Texas · 2. Huddleston Roofing | Dallas Fort Worth Roofer · 3. Haro Roofing | Luxury Roofing ...', position=5, page=1)
    ]

    config = get_config()
    scraper = WebScraper(
        api_key=config.OPENAI_API_KEY,
        model="gpt-5-nano",
        temperature=1,
        llm_parameters={"reasoning_effort": "low"}
    )

    company_infos = []
    for search_result in search_results:
        company_infos.extend(scraper.process_site(search_result.website, search_result.title, location="Texas"))

    if company_infos:
        for company_info in company_infos:
            print(f"Title: {company_info.company}")
            print(f"Website: {company_info.website}")
            print(f"Phone: {company_info.phone}")
            print(f"Address: {company_info.address}")
            print(f"Description: {company_info.description}")
            print(f"LinkedIn: {company_info.linkedin}")
            print(f"Size: {company_info.size}")
            print("-----")
    else:
        print("Failed to extract company info.")

