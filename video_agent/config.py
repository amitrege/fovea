"""Central config, loaded from .env."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    tl_api_key: str | None = os.getenv("TWELVELABS_API_KEY")
    tl_index_id: str | None = os.getenv("TWELVELABS_INDEX_ID")
    tl_knowledge_store_id: str | None = os.getenv("TWELVELABS_KNOWLEDGE_STORE_ID")

    model_provider: str = os.getenv("MODEL_PROVIDER", "anthropic")
    model_id: str = os.getenv("MODEL_ID", "claude-sonnet-5")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")

    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "devpassword")
    neo4j_database: str = os.getenv("NEO4J_DATABASE", "neo4j")


cfg = Config()


def build_model():
    """Return a Strands model object for the configured provider."""
    if cfg.model_provider == "anthropic":
        from strands.models.anthropic import AnthropicModel

        return AnthropicModel(
            client_args={"api_key": cfg.anthropic_api_key},
            model_id=cfg.model_id,
            max_tokens=8192,
        )
    from strands.models import BedrockModel

    return BedrockModel(model_id=cfg.model_id)
