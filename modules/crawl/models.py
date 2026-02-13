from typing import Optional, List, Dict, Tuple

from pydantic import BaseModel, Field
from enum import Enum


class SiteType(str, Enum):
    COMPANY = "company"
    RANKING = "ranking"
    UNKNOWN = "unknown"


class SiteAnalysis(BaseModel):
    site_type: SiteType = Field(..., description="Type of the website")
    confidence: float = Field(..., description="Confidence score for site type classification (0.0 to 1.0)")


class RankingExtractionResult(BaseModel):
    company_urls: List[str] = Field(default_factory=list, description="List of company URLs extracted from ranking site")


def resolve_extract_fields(fields_arg: str, available_fields: List[str]) -> List[str]:
    """
    Resolve --fields argument to a list of field names.
    Validates against the fields defined in the pipeline config.

    Accepts: 'full' (all config fields), 'minimal' (first 4 fields),
    or comma-separated list e.g. 'description,phone,address'.

    :param fields_arg: User-provided value for --fields
    :param available_fields: List of field names from config
    :return: List of field names
    :raises ValueError: If field name not in config
    """
    if not fields_arg or not fields_arg.strip() or fields_arg.strip().lower() == "full":
        return list(available_fields)

    value = fields_arg.strip().lower()

    if value == "minimal":
        # Take up to first 4 fields as "minimal" preset
        return available_fields[:4] if len(available_fields) >= 4 else list(available_fields)

    # Comma or space separated list
    names = [s.strip() for s in value.replace(",", " ").split() if s.strip()]
    invalid = [n for n in names if n not in available_fields]
    if invalid:
        raise ValueError(
            f"Invalid field name(s): {invalid}. "
            f"Available fields from config: {', '.join(available_fields)}."
        )
    return names
