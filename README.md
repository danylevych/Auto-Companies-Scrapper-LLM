# Auto-Scrapper-LLM (f.k.a. AI Companies Scraper)

> 🚀 **Turn search queries into structured company data using LLMs.**

*An autonomous, highly-configurable web scraping pipeline that discovers companies, analyzes their websites, and extracts structured information (B2B leads, contact details, revenue, etc.) using OpenAI models.*

---

## 🌟 Why this project?

Finding structured B2B data is hard. Most scrapers break when layouts change or require writing custom parsers for every site. **Auto-Scrapper-LLM** solves this by using LLMs as the "universal parser":

1.  **Smart Discovery**: Expands vague queries (e.g. "roofers in Texas") into dozens of precise search terms covering every city/region.
2.  **Universal Extraction**: Uses a dynamic schema (defined in YAML) to extract *any* field you want—revenue, tech stack, contact info—without writing a single line of code.
3.  **Intelligent Filtering**: Automatically distinguishes between company websites and directories/ranking pages, following links to find the actual business.
4.  **Production Ready**: Handles rate limiting, retries, concurrent threading, and excluded domains out of the box.

---

![Pipeline Overview](assets/pipeline.png)

## ⚡ Features

- **Query Expansion**: Generates diverse, location-aware search queries from a single user prompt.
- **Dynamic Field Extraction**: Add new fields (e.g., `funding_round`, `proprietary_tech`) just by editing `configs/default.yaml`.
- **Hybrid Extraction**: Combines the precision of Regex with the understanding of LLMs.
- **Anti-Blocking**: Built-in user-agent rotation and rate limiting.
- **Smart Classification**: Detects "Listicle" / "Ranking" pages and crawls them to find the real company URLs.
- **Fully Configurable**: All prompts, models, and logic are defined in YAML.

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
# Edit .env and add your API keys:
#   OPENAI_API_KEY=sk-...
#   SERPER_API_KEY=...
```

### 3. Run the pipeline

```bash
# Search-based scraping (Discover & Extract)
python main.py "roofing contractors in Texas" --location "Texas, USA"

# URL-based scraping (Extract only)
python main.py --urls https://example-company.com https://another-company.com

# Custom configuration (Extract specific fields)
python main.py "AI startups in San Francisco" --config configs/custom.yaml
```

---

## 🛠 Configuration

All pipeline behavior is controlled through YAML config files.

### Pipeline Config (`configs/default.yaml`)

| Section | Purpose |
|---------|---------|
| `models` | LLM model name, temperature, and parameters for each stage |
| `prompts` | Full prompt templates with `{placeholder}` variables |
| `extract_fields` | Dynamic field definitions (type, description, guidance, regex) |
| `skip_site_analysis` | Skip company/ranking classification (treats all URLs as companies) |

### Excluded Domains (`configs/excluded_domains.yaml`)

Domains to skip during scraping (social media, job boards, aggregators, etc.), organized by category. Edit freely — changes take effect immediately.

### Adding a Custom Field

To add a new field (e.g. `revenue`), simply add it to `configs/default.yaml`:

```yaml
extract_fields:
  revenue:
    type: "str"
    description: "Annual revenue"
    guidance: '- "revenue": Extract annual revenue if mentioned on the page.'
```

No code changes needed — the pipeline dynamically generates the Pydantic model, LLM tool schema, and output format.

---

## 📚 CLI Reference

```bash
python main.py [query] [options]
```

| Argument | Default | Description |
|----------|---------|-------------|
| `query` | — | Search query (not needed with `--urls`) |
| `--config` | `configs/default.yaml` | Path to pipeline YAML config |
| `--model` | from config | Override LLM model (takes priority over config) |
| `--location` | `NOT PROVIDED` | Location context for extraction |
| `--fields` | `full` | Fields to extract: `full`, `minimal`, or comma-separated |
| `--urls` | — | URLs to scrape directly (skips search) |
| `--urls-file` | — | File with URLs (JSON array or one per line) |
| `--num-queries` | `12` | Number of expanded search queries |
| `--max-results` | `70` | Max search results per query |
| `--output-dir` | `output` | Output directory |
| `--max-workers` | `5` | Pipeline thread count |

## 📂 Project Structure

```
auto-scrapper/
├── assets/                     # Static assets (diagrams, images)
├── configs/
│   ├── default.yaml            # Main pipeline configuration
│   └── excluded_domains.yaml   # Domains to skip
├── core/
│   ├── config_loader.py        # YAML config loading & dynamic model builder
│   └── pipeline.py             # Main scraping pipeline orchestrator
├── modules/
│   ├── crawl/                  # Scraping & Extraction logic
│   ├── llm/                    # Prompt management
│   ├── query_generator/        # Search query expansion
│   └── search/                 # Search API integration
├── main.py                     # CLI entry point
├── requirements.txt
└── LICENSE
```

## Output

Results are saved to the `output/` directory as JSON:

- `companies_final_<timestamp>.json` — all extracted companies
- `companies_batch_<NNN>_<timestamp>.json` — incremental batch saves
- `pipeline_stats_<timestamp>.json` — extraction statistics

## License

MIT — see [LICENSE](LICENSE) for details.
