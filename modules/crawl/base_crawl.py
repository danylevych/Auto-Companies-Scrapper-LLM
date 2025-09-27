from abc import ABC, abstractmethod
from typing import List, Optional
from .models import CompanyInfo, SiteAnalysis, RankingExtractionResult


class BaseCrawler(ABC):
    @abstractmethod
    def analyze_site_type(self, url: str, title: str) -> SiteAnalysis:
        """Analyze whether the site is a company site or ranking site"""
        pass

    @abstractmethod
    def extract_company_info(self, url: str, title: str) -> Optional[CompanyInfo]:
        """Extract company information from a company website"""
        pass

    @abstractmethod
    def extract_ranking_urls(self, url: str, title: str) -> RankingExtractionResult:
        """Extract company URLs from a ranking/listing website"""
        pass

    @abstractmethod
    def process_site(self, url: str, title: str) -> List[CompanyInfo]:
        """Main method to process a site and return company information"""
        pass
