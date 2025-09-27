import os
from dotenv import load_dotenv

load_dotenv()


class Configs:
    OPENAI_API_KEY : str = os.getenv("OPENAI_API_KEY")
    SERPER_API_KEY : str = os.getenv("SERPER_API_KEY")
    BRAVE_API_KEY  : str = os.getenv("BRAVE_API_KEY")

# TODO: ADD RELU CACHE
def get_config() -> Configs:
    return Configs()
