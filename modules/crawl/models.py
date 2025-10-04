from typing import Optional, List
from pydantic import BaseModel, Field
from enum import Enum


class SiteType(str, Enum):
    COMPANY = "company"
    RANKING = "ranking"
    UNKNOWN = "unknown"


class CompanySize(str, Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    ENTERPRISE = "enterprise"
    UNKNOWN = "unknown"


class BaseCompanyInfo(BaseModel):
    phone: Optional[str] = Field(None, description="Company phone number (extract)")
    address: Optional[str] = Field(None, description="Company address (extract)")
    company: Optional[str] = Field(None, description="Company name (extract or aggregate)")
    description: Optional[str] = Field(None, description="Company description up to 200 characters (aggregate)")
    linkedin: Optional[str] = Field(None, description="LinkedIn profile URL (extract)")
    size: Optional[CompanySize] = Field(None, description="Company size (extract or aggregate)")
    is_relevant: Optional[int] = Field(None, description="Is relevant to the location? (1 for yes, 0 for no)")


class CompanyInfo(BaseCompanyInfo):
    website: str = Field(..., description="Company website URL")


class SiteAnalysis(BaseModel):
    site_type: SiteType = Field(..., description="Type of the website")
    confidence: float = Field(..., description="Confidence score for site type classification (0.0 to 1.0)")


class RankingExtractionResult(BaseModel):
    company_urls: List[str] = Field(default_factory=list, description="List of company URLs extracted from ranking site")
