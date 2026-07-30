"""Strands tools for TwelveLabs, written against the twelvelabs 1.3.x SDK.

NOTE: we deliberately do NOT use `strands_tools.search_video` / `chat_video`.
Those ship against the old 0.4.x TwelveLabs SDK and raise TypeError on 1.3.x
(they call `client.search.query(options=...)` and `client.task.create(...)`,
neither of which exists any more). See README "Known issues".
"""

from typing import Any

from strands import tool
from twelvelabs import TwelveLabs

from .config import cfg


def _client() -> TwelveLabs:
    if not cfg.tl_api_key:
        raise RuntimeError("TWELVELABS_API_KEY is not set")
    return TwelveLabs(api_key=cfg.tl_api_key)


@tool
def search_video(
    query: str,
    index_id: str | None = None,
    search_options: list[str] | None = None,
    group_by: str = "clip",
    page_limit: int = 10,
) -> str:
    """Semantically search an indexed video library for moments matching a query.

    Powered by TwelveLabs Marengo. Returns ranked clips with start/end timestamps.
    Use this to FIND moments. Use analyze_video to then describe or reason about one.

    Args:
        query: Natural language description of the moment to find.
        index_id: TwelveLabs index to search. Defaults to TWELVELABS_INDEX_ID.
        search_options: Modalities to search. Any of "visual", "audio", "transcription".
        group_by: "clip" for individual moments, "video" to group hits per video.
        page_limit: Max results to return (1-50).
    """
    index_id = index_id or cfg.tl_index_id
    if not index_id:
        return "Error: no index_id given and TWELVELABS_INDEX_ID is unset."

    with _client() as client:
        pager = client.search.query(
            index_id=index_id,
            query_text=query,
            search_options=search_options or ["visual", "audio"],
            group_by=group_by,
            page_limit=page_limit,
        )
        items = list(pager)

    if not items:
        return f"No matches for {query!r} in index {index_id}."

    lines = [f"{len(items)} match(es) for {query!r}:"]
    for i, it in enumerate(items, 1):
        start, end = getattr(it, "start", None), getattr(it, "end", None)
        lines.append(
            f"{i}. video_id={getattr(it, 'video_id', '?')} "
            f"[{start}s - {end}s] score={getattr(it, 'score', '?')} "
            f"confidence={getattr(it, 'confidence', '?')}"
        )
    return "\n".join(lines)


@tool
def analyze_video(
    prompt: str,
    video_id: str | None = None,
    video_url: str | None = None,
    temperature: float = 0.2,
    start_time: float | None = None,
    end_time: float | None = None,
) -> str:
    """Ask a free-form question about ONE video and get a text answer.

    Powered by TwelveLabs Pegasus. Give either video_id (already indexed) or
    video_url (public URL — no indexing needed on Pegasus 1.5). Optionally clip
    to a time range, e.g. after search_video returns a moment worth inspecting.

    Args:
        prompt: The question or instruction, e.g. "Summarize what happens".
        video_id: ID of an indexed video.
        video_url: Public URL of a video, as an alternative to video_id.
        temperature: Sampling temperature, 0.0-1.0.
        start_time: Optional clip start in seconds.
        end_time: Optional clip end in seconds.
    """
    if not video_id and not video_url:
        return "Error: provide either video_id or video_url."

    # pegasus1.5 is direct-input only (URL/asset). Indexed videos, addressed by
    # video_id, must use pegasus1.2 — the only Pegasus valid as an index model.
    kwargs: dict[str, Any] = {
        "model_name": "pegasus1.2" if video_id else "pegasus1.5",
        "prompt": prompt,
        "temperature": temperature,
    }
    if video_id:
        kwargs["video_id"] = video_id
    else:
        from twelvelabs.types.video_context import VideoContext_Url

        kwargs["video"] = VideoContext_Url(url=video_url)
    if start_time is not None or end_time is not None:
        if video_id:
            return (
                "Error: clipping (start_time/end_time) needs Pegasus 1.5, which "
                "only accepts video_url. For an indexed video_id, analyze the "
                "whole video instead."
            )
        if start_time is not None:
            kwargs["start_time"] = start_time
        if end_time is not None:
            kwargs["end_time"] = end_time

    with _client() as client:
        resp = client.analyze(**kwargs)

    return getattr(resp, "data", None) or str(resp)


@tool
def ask_video_corpus(question: str, session_id: str | None = None) -> str:
    """Ask a question that spans an ENTIRE video collection, with cited moments.

    Powered by TwelveLabs Jockey (research preview). Unlike search_video, which
    returns a flat ranked list, this plans its own multi-step retrieval and
    reasoning across the whole knowledge store. Use it for questions like
    "which videos mention X and how do they relate" or "track this person
    across the archive". Requires TWELVELABS_KNOWLEDGE_STORE_ID.

    Args:
        question: The corpus-level question.
        session_id: Optional session ID to continue a prior conversation.
    """
    if not cfg.tl_knowledge_store_id:
        return (
            "Error: TWELVELABS_KNOWLEDGE_STORE_ID is unset. Jockey is a research "
            "preview — request access, then run the bootstrap script."
        )

    from twelvelabs.types.response_input_item import ResponseInputItem

    kwargs: dict[str, Any] = {
        "knowledge_store_id": cfg.tl_knowledge_store_id,
        "input": [ResponseInputItem(type="message", role="user", content=question)],
    }
    if session_id:
        kwargs["session_id"] = session_id

    with _client() as client:
        resp = client.responses.create(**kwargs)

    return str(getattr(resp, "output", None) or resp)


TWELVELABS_TOOLS = [search_video, analyze_video, ask_video_corpus]
