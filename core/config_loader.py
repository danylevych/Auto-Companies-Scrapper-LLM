"""
YAML-based pipeline configuration loader.

Loads prompts, model settings, and field definitions from a YAML file
so the pipeline is fully customisable without code changes.
"""

import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, Field, create_model
from utils.logger import create_scoped_logger


logger = create_scoped_logger(__name__)

# Path to the default config shipped with the project
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"

# Mapping from YAML type strings to Python types
_TYPE_MAP = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list[str]": List[str],
}


# ── Pydantic models ──────────────────────────────────────────────

class ModelConfig(BaseModel):
    """Settings for a single LLM stage (model name, temperature, extra params)."""
    model: str = "gpt-5-nano"
    temperature: float = 1.0
    parameters: Dict[str, str] = Field(default_factory=dict)


class ModelsConfig(BaseModel):
    """LLM settings for every pipeline stage."""
    query_generator: ModelConfig = Field(default_factory=ModelConfig)
    web_scraper: ModelConfig = Field(default_factory=ModelConfig)


class PromptsConfig(BaseModel):
    """Prompt templates (with {placeholder} variables)."""
    query_expansion: Optional[str] = None
    site_type_analysis: Optional[str] = None
    ranking_extraction: Optional[str] = None
    company_info_extraction: Optional[str] = None


class FieldConfig(BaseModel):
    """Full definition of a single extraction field."""
    type: str = "str"
    description: str = ""
    guidance: str = ""
    regex_patterns: List[str] = Field(default_factory=list)


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration."""
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    prompts: PromptsConfig = Field(default_factory=PromptsConfig)
    extract_fields: Dict[str, FieldConfig] = Field(default_factory=dict)
    skip_site_analysis: bool = False


# ── Dynamic model builder ────────────────────────────────────────

def _resolve_python_type(type_str: str) -> type:
    """Convert a YAML type string (e.g. 'str', 'int', 'list[str]') to a Python type."""
    resolved = _TYPE_MAP.get(type_str.lower().strip())
    if resolved is None:
        logger.warning(f"Unknown type '{type_str}', falling back to str")
        return str
    return resolved


def build_dynamic_model(
    fields: Dict[str, FieldConfig],
    model_name: str = "DynamicExtractedInfo",
) -> Type[BaseModel]:
    """
    Build a Pydantic model at runtime from field definitions in the config.

    Every field is ``Optional`` with a default of ``None`` (or ``[]`` for list types).

    :param fields: Mapping of field_name -> FieldConfig from pipeline config.
    :param model_name: Name for the generated Pydantic class.
    :return: A new Pydantic model class.
    """
    field_definitions: Dict[str, Any] = {}

    for name, cfg in fields.items():
        python_type = _resolve_python_type(cfg.type)

        if python_type is list or (hasattr(python_type, '__origin__') and python_type.__origin__ is list):
            # List types default to empty list
            field_definitions[name] = (
                Optional[python_type],
                Field(default_factory=list, description=cfg.description),
            )
        else:
            field_definitions[name] = (
                Optional[python_type],
                Field(default=None, description=cfg.description),
            )

    dynamic_model = create_model(model_name, **field_definitions)
    logger.info(f"Built dynamic model '{model_name}' with {len(field_definitions)} fields: {list(field_definitions.keys())}")
    return dynamic_model


# ── Loader ───────────────────────────────────────────────────────

def load_pipeline_config(config_path: Optional[str] = None) -> PipelineConfig:
    """
    Load and validate a pipeline YAML config.

    :param config_path: Path to YAML file.  Falls back to ``configs/default.yaml``.
    :return: Validated ``PipelineConfig`` instance.
    """
    path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH

    if not path.exists():
        logger.warning(f"Config file not found at {path}, using built-in defaults")
        return PipelineConfig()

    logger.info(f"Loading pipeline config from {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    config = PipelineConfig(**raw)

    # Brief summary
    prompt_count = sum(
        1 for p in [
            config.prompts.query_expansion,
            config.prompts.site_type_analysis,
            config.prompts.ranking_extraction,
            config.prompts.company_info_extraction,
        ] if p
    )
    logger.info(
        f"Config loaded — "
        f"query_generator model: {config.models.query_generator.model}, "
        f"web_scraper model: {config.models.web_scraper.model}, "
        f"prompts: {prompt_count}, "
        f"extract_fields: {len(config.extract_fields)}"
    )
    return config
