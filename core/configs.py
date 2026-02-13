import os
from typing import Optional
from dotenv import load_dotenv

from core.config_loader import load_pipeline_config, PipelineConfig

load_dotenv()


class Configs:
    OPENAI_API_KEY : str = os.getenv("OPENAI_API_KEY")
    SERPER_API_KEY : str = os.getenv("SERPER_API_KEY")
    BRAVE_API_KEY  : str = os.getenv("BRAVE_API_KEY")

    def __init__(self, pipeline_config: Optional[PipelineConfig] = None):
        self.pipeline = pipeline_config or PipelineConfig()


# TODO: ADD RELU CACHE
def get_config(config_path: Optional[str] = None) -> Configs:
    pipeline_config = load_pipeline_config(config_path)
    return Configs(pipeline_config=pipeline_config)
