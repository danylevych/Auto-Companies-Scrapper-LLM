from langchain.prompts import PromptTemplate


def get_query_expansion_prompt() -> PromptTemplate:
    return PromptTemplate.from_template("""
You are a search query expansion expert. Given a user query about finding businesses,
expand it into multiple search-ready queries that will help find relevant companies.

# Your Tasks
* Make the {number_of_queries} search queries more specific by including location, keywords.
* Ensure the queries are concise and focused on specific aspects of the business.

User query: {user_query}
The location is: {location}

# Best Practices
* Try to include the location to the queries (for example: user asks about "roofing contractors in Texas" you could suggest queries which include various cities in Texas: "roofing contractors in Houston", "roofing contractors in Dallas", etc.)
* The query should be up to 3-5 words long.
* Try to add the location to the queries.
""")


def get_site_type_analysis_prompt() -> PromptTemplate:
    return PromptTemplate.from_template("""
You are an expert web analyst. Analyze the website title and determine if this is:
1. A company website (individual business/company)
2. A ranking/listing website (contains lists/rankings of multiple companies like "Top 10 companies", "Best companies", directories)

Website URL: {url}
Website Title: {title}

Based on the title, classify this website and provide your confidence level (0.0 to 1.0).
""")


def get_ranking_extraction_prompt() -> PromptTemplate:
    return PromptTemplate.from_template("""
You are tasked with extracting company website URLs from HTML content of a ranking/listing page.
Look for links that point to actual company websites (not social media, not internal links).

HTML Content:
{html_content}

Extract all company website URLs you can find. Look for:
- Direct links to company websites
- URLs in the content that look like company domains
- Links that are clearly pointing to business websites
""")


def get_company_info_extraction_prompt() -> PromptTemplate:
    return PromptTemplate.from_template("""
You are an expert web scraper.
Your task is to extract company information from the HTML content of a company website.

The initial query was about: {user_query}
The state of the company is {location}.

HTML Content:
{html_content}

Extract/aggregate the following details if available:
- Company Name (extract or aggregate)
- Phone Number (extract)
- Address (extract ONLY ONE RELATED address if multiple found)
- Description (aggregate 2-3 sentences, up to 200 characters)
- LinkedIn Profile URL (extract)
- Company Size (extract or aggregate: small, medium, large, enterprise, unknown) (try to avoid "unknown", and set it based on the description, if possible)
- Is relevant to {location}? (1 for yes, 0 for no)
""")
