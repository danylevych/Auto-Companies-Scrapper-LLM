from typing import Dict, List, Optional
from langchain.prompts import PromptTemplate

# Per-field guidance for company info extraction (used when extract_fields is limited)
# These are the built-in defaults; they can be overridden via YAML config.
DEFAULT_FIELD_GUIDANCE = {
    "company_name": '- "company_name": Prefer the official company name from header, footer, or About page.',
    "phone": '- "phone": Extract a main, generic phone number (avoid direct personal mobile numbers unless that is the only option).',
    "address": '- "address": Extract ONLY ONE main address (head office or primary address).',
    "email": '- "email": Extract company email if available (info@, contact@, main contact). Prefer generic/company emails over personal.',
    "description": '- "description": Aggregate a concise 2–3 sentence description (max ~200 characters). Focus on what the company does and in which sectors/markets it operates.',
    "linkedin_url": '- "linkedin_url": Prefer the LinkedIn COMPANY PAGE, not personal profiles. If multiple are present, choose the one that clearly corresponds to the company.',
    "company_size": '- "company_size": Estimate based on wording (small/medium/large/enterprise/unknown).',
    "company_type": '- "company_type": Use developer, general_contractor, property_management, construction_engineering, or other.',
    "business_segments": '- "business_segments": Include relevant: residential, office, commercial, institutional, industrial.',
    "is_relevant_to_location": '- "is_relevant_to_location": Set 1 if the company operates in or is associated with the given location, else 0.',
}

# Keep the old name as an alias for backward compatibility
COMPANY_INFO_FIELD_GUIDANCE = DEFAULT_FIELD_GUIDANCE


# ── Built-in prompt templates (fallbacks when config does not override) ──

_DEFAULT_QUERY_EXPANSION = """
You are a search query expansion expert.

Your job is to take a user search query and expand it into multiple highly-targeted,
search-engine-ready queries that will help find relevant companies across the ENTIRE region
specified by the user – including all provinces, territories, and major cities.

# Your Tasks
* Generate EXACTLY {number_of_queries} expanded search queries.
* Each query MUST:
  - be short (3–8 words),
  - include the business type from the user query,
  - include a specific location within the country/region,
  - be a real search query (not a sentence).

User query (base style to imitate):
{user_query}

The high-level location is: {location}

# Geographic Coverage Requirement
Your expanded queries MUST cover **all major regions of the location**, including:
- provinces,
- territories,
- major cities,
- important population centers.

For example, if the location is "Canada", your queries should include:
- Ontario, Quebec, Alberta, British Columbia, Manitoba, Saskatchewan,
- Nova Scotia, New Brunswick, Newfoundland and Labrador, Prince Edward Island,
- Northwest Territories, Yukon, Nunavut,
- major cities like Toronto, Vancouver, Calgary, Edmonton, Ottawa, Montreal, Winnipeg, Halifax, etc.

# Best Practices
* Follow the style of the user's query (e.g., "general contractors in Alberta Canada").
* Keep the focus on finding companies, not jobs or news.
* You may use segments or industry terms from the user query.
* Make the queries diverse, not repetitive.

# Output Format
* Output ONLY the expanded queries.
* One query per line.
* No numbering, no bullets, no commentary.
"""

_DEFAULT_SITE_TYPE_ANALYSIS = """
You are an expert web analyst. Analyze the website title and determine if this is:
1. A company website (individual business/company)
2. A ranking/listing website (contains lists/rankings of multiple companies like "Top 10 companies", "Best companies", directories)

Website URL: {url}
Website Title: {title}

Based on the title, classify this website and provide your confidence level (0.0 to 1.0).
"""

_DEFAULT_RANKING_EXTRACTION = """
You are tasked with extracting company website URLs from HTML content of a ranking/listing page.
Look for links that point to actual company websites (not social media, not internal links).

HTML Content:
{html_content}

Extract all company website URLs you can find. Look for:
- Direct links to company websites
- URLs in the content that look like company domains
- Links that are clearly pointing to business websites
"""

_DEFAULT_COMPANY_INFO_EXTRACTION = """
You are an expert web scraper.
Your task is to extract company information from the HTML content of a company website.

The initial query was about: {user_query}
The location context is: {location}.

HTML Content:
{html_content}

Extract ONLY the following fields if available. Leave any other fields null.
# Field-specific guidance

{field_guidance}
"""


# ── Public API ───────────────────────────────────────────────────

def get_query_expansion_prompt(template_override: Optional[str] = None) -> PromptTemplate:
    template = template_override or _DEFAULT_QUERY_EXPANSION
    return PromptTemplate.from_template(template)


def get_site_type_analysis_prompt(template_override: Optional[str] = None) -> PromptTemplate:
    template = template_override or _DEFAULT_SITE_TYPE_ANALYSIS
    return PromptTemplate.from_template(template)


def get_ranking_extraction_prompt(template_override: Optional[str] = None) -> PromptTemplate:
    template = template_override or _DEFAULT_RANKING_EXTRACTION
    return PromptTemplate.from_template(template)


def get_company_info_extraction_prompt(
    extract_fields: List[str] = None,
    template_override: Optional[str] = None,
    field_guidance_overrides: Optional[Dict[str, str]] = None,
) -> PromptTemplate:
    """
    Build prompt for company info extraction.

    :param extract_fields: Which fields to request (default: all).
    :param template_override: Full prompt template from YAML config (optional).
    :param field_guidance_overrides: Per-field guidance strings from YAML config (optional).
    """
    guidance_map = field_guidance_overrides if field_guidance_overrides else DEFAULT_FIELD_GUIDANCE

    if not extract_fields:
        extract_fields = list(guidance_map.keys())

    guidance_lines = [guidance_map[f] for f in extract_fields if f in guidance_map]
    guidance_block = "\n".join(guidance_lines) if guidance_lines else "Extract whatever company information is available."

    template = template_override or _DEFAULT_COMPANY_INFO_EXTRACTION
    return PromptTemplate.from_template(template).partial(field_guidance=guidance_block)
