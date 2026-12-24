"""LLM providers for trails (ARCHITECTURE §6).

The model only ever sees article ids and chunk ids from our own tables and must answer with
ids chosen from them. URLs are never shown to it and never taken from it.
"""

import json
import logging
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from rabbithole.config import Settings
from rabbithole.scoring.labels import first_sentence

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidateArticle:
    id: int
    title: str
    lead: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    article_id: int
    title: str
    text: str


@dataclass(frozen=True)
class TrailRequest:
    rabbit_hole: str  # community label
    interests: list[str]
    articles: list[CandidateArticle]  # suggested order: gentle -> deep (or the fixed chain)
    chain: bool = False  # True: articles are a chain of links, explain each hop


class DraftStep(BaseModel):
    article_id: int
    chunk_id: int | None = None  # the chunk the "why" is based on (None for template)
    why: str = Field(max_length=400)


class TrailDraft(BaseModel):
    intro: str = Field(default="", max_length=600)
    steps: list[DraftStep]


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    extra: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())


class LLMProvider(Protocol):
    name: str

    def generate_trail(
        self, request: TrailRequest, context: list[RetrievedChunk]
    ) -> tuple[TrailDraft, Usage]: ...


class TemplateProvider:
    """No LLM: the suggested gentle -> deep order, each step explained by its own lead."""

    name = "template"

    def generate_trail(
        self, request: TrailRequest, context: list[RetrievedChunk]
    ) -> tuple[TrailDraft, Usage]:
        steps = [
            DraftStep(
                article_id=a.id,
                why=first_sentence(a.lead, max_chars=200)
                or "One of the best-known pages in this rabbit hole.",
            )
            for a in request.articles[:7]
        ]
        intro = f"A gentle way into {request.rabbit_hole}, most-read pages first."
        return TrailDraft(intro=intro, steps=steps), Usage(self.name)


TRAIL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intro": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "article_id": {"type": "integer"},
                    "chunk_id": {"type": "integer"},
                    "why": {"type": "string"},
                },
                "required": ["article_id", "chunk_id", "why"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["intro", "steps"],
    "additionalProperties": False,
}

TRAIL_SYSTEM = """You design reading trails through Wikipedia for curious people.
You get a topic cluster, the reader's interests, candidate articles (in a suggested
gentle-to-deep order) and numbered text passages from those articles.

Return 5 to 7 steps, ordered from easy entry points to deeper material. For each step:
- article_id: one of the candidate article ids, each used at most once.
- chunk_id: the passage your explanation is based on; it must belong to that article.
- why: one or two sentences (under 40 words) saying why this article is worth reading next,
  using only facts stated in that passage. Connect to the reader's interests where the
  passage allows; never invent facts, dates or names that are not in the passage.
intro: one sentence introducing the trail. Do not write URLs anywhere."""

CHAIN_SYSTEM = """You write the captions for a Wikipedia rabbit-hole trail. The trail is a
fixed chain of pages; each page is linked from the one before it, and readers really click
these links. You also get numbered text passages from those pages.

Return one step per page, in the given order, with the same article ids. For each step:
- article_id: the page's id.
- chunk_id: the passage your caption is based on. It must belong to this page or, from the
  second step on, to the page just before it.
- why: under 35 words. For the first page, why it is a good way in. For every later page,
  the surprising but true connection from the previous page to this one, as a curious
  friend would say it ("The film's ghostly ballplayer was a real outfielder, banned after
  the 1919 World Series."). Use only facts stated in the passage; never invent names,
  dates or events. Do not write URLs.
intro: one sentence that teases where the chain ends up."""

# Models that accept server-side refusal fallbacks ("default" routing); Haiku does not.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-sonnet-5-5"}


def structured_call(
    client: Any,
    model: str,
    system: str,
    user: str,
    schema: dict[str, Any],
    max_tokens: int = 4000,
    effort: str = "low",
) -> tuple[dict[str, Any] | None, Usage]:
    """One Messages call constrained to a JSON schema. Returns (None, usage) on a refusal
    or unparseable output so callers can fall back instead of crashing."""
    kwargs: dict[str, Any] = {}
    if model in FALLBACK_MODELS:
        kwargs = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    response = client.beta.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        **kwargs,
    )
    usage = Usage(
        model=response.model,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        extra={"request_id": getattr(response, "_request_id", None)},
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        log.warning("structured call stopped: %s", response.stop_reason)
        return None, usage
    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        return json.loads(text), usage
    except json.JSONDecodeError:
        log.warning("structured call returned invalid JSON")
        return None, usage


def trail_prompt(request: TrailRequest, context: list[RetrievedChunk]) -> str:
    """Ids and text only. Titles are given so the model can reason, URLs are not."""
    articles = "\n".join(f"[article {a.id}] {a.title.replace('_', ' ')}" for a in request.articles)
    order = (
        "Trail, in order (each page links to the next)"
        if request.chain
        else ("Candidate articles, gentle -> deep")
    )
    passages = "\n\n".join(
        f"[chunk {c.chunk_id} | article {c.article_id}]\n{c.text}" for c in context
    )
    return (
        f"Topic cluster: {request.rabbit_hole}\n"
        f"Reader's interests: {', '.join(request.interests) or '(none given)'}\n\n"
        f"{order}:\n{articles}\n\nPassages:\n{passages}"
    )


class AnthropicProvider:
    """Claude via the official SDK: JSON-schema output, validated again with Pydantic."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        if client is None:
            import anthropic

            key = settings.anthropic_api_key
            client = anthropic.Anthropic(
                api_key=key.get_secret_value() if key else None, timeout=30.0, max_retries=1
            )
        self.client = client
        self.name = settings.llm_model

    def generate_trail(
        self, request: TrailRequest, context: list[RetrievedChunk]
    ) -> tuple[TrailDraft, Usage]:
        import anthropic

        try:
            data, usage = structured_call(
                self.client,
                self.name,
                CHAIN_SYSTEM if request.chain else TRAIL_SYSTEM,
                trail_prompt(request, context),
                TRAIL_SCHEMA,
            )
        except anthropic.APIError as exc:  # no credit, bad key, outage: serve the template
            log.warning("LLM call failed: %s", exc)
            return TrailDraft(steps=[]), Usage(self.name, extra={"error": str(exc)})
        try:
            return TrailDraft.model_validate(data or {"steps": []}), usage
        except ValidationError:
            log.warning("trail draft failed validation")
            return TrailDraft(steps=[]), usage


Post = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


def http_post(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


class OpenAICompatibleProvider:
    """OpenRouter (free models) or any other OpenAI-style /chat/completions endpoint.
    Same prompts, JSON schema and validation as the Claude provider."""

    def __init__(self, key: str, model: str, base_url: str, post: Post = http_post) -> None:
        self.models = [m.strip() for m in model.split(",")]
        self.name = self.models[0]  # cache key; Usage.model records who actually answered
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.post = post

    def generate_trail(
        self, request: TrailRequest, context: list[RetrievedChunk]
    ) -> tuple[TrailDraft, Usage]:
        body = {
            "model": self.models[0],
            # "models" is OpenRouter's fallback list; left out for other endpoints.
            **({"models": self.models} if len(self.models) > 1 else {}),
            "max_tokens": 8000,  # reasoning models spend part of this before answering
            "messages": [
                {"role": "system", "content": CHAIN_SYSTEM if request.chain else TRAIL_SYSTEM},
                {"role": "user", "content": trail_prompt(request, context)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "trail", "strict": True, "schema": TRAIL_SCHEMA},
            },
        }
        if "openrouter.ai" in self.url:
            body["reasoning"] = {"effort": "low"}  # captions need little thought; wait less
        try:
            data = self.post(self.url, self.headers, body)
            content: str | None = data["choices"][0]["message"]["content"]
            if not content:  # a reasoning model that spent every token thinking
                raise ValueError(f"empty reply from {data.get('model')}")
        # HTTP errors (daily limit, bad key), timeouts, or an error body with status 200.
        except (OSError, ValueError, KeyError, IndexError) as exc:
            detail = str(exc)
            if isinstance(exc, urllib.error.HTTPError):
                detail = f"{exc}: {exc.read().decode(errors='replace')[:300]}"
            log.warning("LLM call failed: %s", detail)
            return TrailDraft(steps=[]), Usage(self.name, extra={"error": detail})
        tokens = data.get("usage") or {}
        usage = Usage(self.name, tokens.get("prompt_tokens", 0), tokens.get("completion_tokens", 0))
        text = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            return TrailDraft.model_validate_json(text), usage
        except ValidationError:
            log.warning("trail draft failed validation: %s", text[:200])
            return TrailDraft(steps=[]), usage


def make_provider(settings: Settings) -> LLMProvider:
    """OpenRouter if its key is set, else Anthropic, else the template trail."""
    free = settings.openrouter_api_key
    if free and free.get_secret_value():
        return OpenAICompatibleProvider(
            free.get_secret_value(), settings.openrouter_model, settings.openrouter_base_url
        )
    if settings.anthropic_api_key and settings.anthropic_api_key.get_secret_value():
        return AnthropicProvider(settings)
    return TemplateProvider()
