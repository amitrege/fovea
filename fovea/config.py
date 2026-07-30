"""Configuration and the price book.

Every price the system displays comes from here, and every price is labeled
either EXACT (published per-minute rates) or EST (per-call estimates the plan
doesn't publish). Honesty about which is which survives judge Q&A.
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class PriceBook:
    """All prices in cents."""

    # Published: $0.021/min analyze (Pegasus), $0.042/min indexing (Marengo).
    analyze_per_min: float = _f("FOVEA_PRICE_ANALYZE_PER_MIN", 2.1)
    index_per_min: float = _f("FOVEA_PRICE_INDEX_PER_MIN", 4.2)
    # Not published per-call — estimates, overridable, labeled EST in the UI.
    search_call: float = _f("FOVEA_PRICE_SEARCH_CALL", 0.5)
    embed_call: float = _f("FOVEA_PRICE_EMBED_CALL", 0.05)

    est_kinds: tuple = ("glance", "verify", "embed")

    # LLM loop pricing (EST, per Mtok — for the receipt's honesty line).
    llm_in_per_mtok_cents: float = _f("FOVEA_PRICE_LLM_IN", 300.0)
    llm_out_per_mtok_cents: float = _f("FOVEA_PRICE_LLM_OUT", 1500.0)

    def llm_cents(self, tokens_in: int, tokens_out: int) -> float:
        return round(tokens_in / 1e6 * self.llm_in_per_mtok_cents
                     + tokens_out / 1e6 * self.llm_out_per_mtok_cents, 2)

    def saccade_cents(self, seconds: float) -> float:
        return round(seconds / 60.0 * self.analyze_per_min, 3)

    def index_cents(self, seconds: float) -> float:
        return round(seconds / 60.0 * self.index_per_min, 3)


@dataclass(frozen=True)
class FoveaConfig:
    tl_api_key: str | None = os.getenv("TWELVELABS_API_KEY")
    retina_index_id: str | None = os.getenv("FOVEA_RETINA_INDEX_ID")

    model_provider: str = os.getenv("MODEL_PROVIDER", "anthropic")
    model_id: str = os.getenv("MODEL_ID", "claude-sonnet-5")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")

    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "devpassword")
    neo4j_database: str = os.getenv("NEO4J_DATABASE", "neo4j")

    # Embeddings for perceptual-space recall. Disabled automatically if the
    # embed call fails; keyword recall takes over.
    embed_model: str = os.getenv("FOVEA_EMBED_MODEL", "marengo3.0")
    embeds_enabled: bool = os.getenv("FOVEA_EMBEDS", "1") not in ("0", "false")

    # Safety rails.
    session_cap_cents: float = _f("FOVEA_SESSION_CAP_CENTS", 200.0)
    default_budget_cents: float = _f("FOVEA_DEFAULT_BUDGET_CENTS", 12.0)
    confidence_target: float = _f("FOVEA_CONFIDENCE_TARGET", 0.85)
    max_tool_calls: int = int(_f("FOVEA_MAX_TOOL_CALLS", 24))

    # Saccade discipline (seconds). Short saccades = tight fovea = the story.
    saccade_min_s: float = 4.0
    saccade_max_s: float = 60.0

    prices: PriceBook = field(default_factory=PriceBook)


cfg = FoveaConfig()


def build_model():
    """Strands model object for the configured provider."""
    if cfg.model_provider == "anthropic":
        from strands.models.anthropic import AnthropicModel

        return AnthropicModel(
            client_args={"api_key": cfg.anthropic_api_key},
            model_id=cfg.model_id,
            max_tokens=4096,
        )
    from strands.models import BedrockModel

    return BedrockModel(model_id=cfg.model_id)
