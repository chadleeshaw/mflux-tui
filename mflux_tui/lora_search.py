"""Search Civitai and Hugging Face for LoRAs that fit a model family."""

import re
import urllib.parse
from dataclasses import dataclass, field

from .catalog import Entry
from .common import get_json

SOURCE_NAMES = {"civitai": "Civitai", "hf": "Hugging Face"}
# Sort choices → (Civitai period, Hugging Face sort). HF has no all-time sort, and its
# "downloads" is already the last 30 days. Civitai only reports all-time counts, but
# orders by downloads within the period.
SORTS = {
    "Top this month": ("Month", "downloads"),
    "Top this week": ("Week", "trendingScore"),
    "Top all time": ("AllTime", "downloads"),
}
# Civitai nsfwLevel is a bitmask of its image ratings: 1 PG, 2 PG-13, 4 R, 8 X, 16 XXX.
# Its plain "nsfw" flag misses most adult models, so treat any X/XXX rating as NSFW.
CIVITAI_ADULT = 8 | 16


@dataclass
class LoraResult:
    source_label: str  # display name: "Civitai", "Hugging Face"
    name: str
    author: str
    downloads: int
    nsfw: bool
    rank: float  # sort key within its source: API order for Civitai, score for HF
    page: str
    files: list[tuple[str, str]] = field(default_factory=list)  # (filename, download url)
    trigger: list[str] = field(default_factory=list)
    description: str = ""


def is_trending(source: str, sort: str) -> bool:
    return source == "hf" and SORTS[sort][1] == "trendingScore"


def count_column_title(source: str, sort: str) -> str:
    """Name the figure each source actually ranks by; the APIs report different windows."""
    if source == "civitai":
        return "DLs for this model"
    return "Trending" if is_trending(source, sort) else "30-day DLs"


def ranking_basis(source: str, sort: str) -> str:
    if source == "civitai":
        return f"ranked by Civitai downloads, {sort.removeprefix('Top ').lower()}"
    return "ranked by Hugging Face trending score" if is_trending(source, sort) else "ranked by 30-day downloads"


def hf_params(base: str, query: str, sort_field: str) -> dict:
    params = {"filter": f"base_model:adapter:{base}", "sort": sort_field,
              "limit": 30, "full": "true", "cardData": "true"}
    if query:
        params["search"] = query
    return params


def hf_result(item: dict, sort_field: str) -> LoraResult:
    repo_id = item["id"]
    filenames = [s["rfilename"] for s in item.get("siblings", []) if s["rfilename"].endswith(".safetensors")]
    prompt = (item.get("cardData") or {}).get("instance_prompt")
    return LoraResult(
        source_label=SOURCE_NAMES["hf"], name=repo_id.split("/")[-1], author=repo_id.split("/")[0],
        downloads=item.get("downloads", 0), nsfw="not-for-all-audiences" in item.get("tags", []),
        rank=item.get(sort_field) or 0,
        page=f"https://huggingface.co/{repo_id}",
        files=[(name, f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(name)}")
               for name in filenames],
        trigger=[prompt] if isinstance(prompt, str) else [],
    )


def search_hf(model: Entry, query: str, nsfw: bool, sort: str) -> list[LoraResult]:
    sort_field = SORTS[sort][1]
    results: dict[str, LoraResult] = {}
    for base in model.hf_bases:
        url = "https://huggingface.co/api/models?" + urllib.parse.urlencode(hf_params(base, query, sort_field))
        for item in get_json(url):
            if item["id"] in results:
                continue
            result = hf_result(item, sort_field)
            if nsfw or not result.nsfw:
                results[item["id"]] = result
    # Two base repos are queried separately: merge them on the same score.
    return sorted(results.values(), key=lambda r: r.rank, reverse=True)


def civitai_params(model: Entry, query: str, nsfw: bool, sort: str) -> list[tuple[str, str]]:
    params = [("types", "LORA"), ("limit", "40"), ("sort", "Most Downloaded"), ("period", SORTS[sort][0])]
    params += [("baseModels", base) for base in model.civitai_bases]
    if query:
        params.append(("query", query))
    if not nsfw:
        params.append(("nsfw", "false"))
    return params


def strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def is_adult(item: dict) -> bool:
    return bool(item.get("nsfw")) or bool((item.get("nsfwLevel") or 0) & CIVITAI_ADULT)


def safetensors_files(version: dict) -> list[tuple[str, str]]:
    return [(f["name"], f["downloadUrl"]) for f in version.get("files", []) if f["name"].endswith(".safetensors")]


def download_count(version: dict) -> int:
    return (version.get("stats") or {}).get("downloadCount", 0)


def civitai_result(item: dict, position: int, bases: tuple[str, ...]) -> LoraResult | None:
    """None when the model has no version built on one of our bases."""
    versions_for_us = [v for v in item.get("modelVersions", []) if v.get("baseModel") in bases]
    if not versions_for_us:
        return None
    newest = versions_for_us[0]
    return LoraResult(
        source_label=SOURCE_NAMES["civitai"], name=item["name"],
        author=(item.get("creator") or {}).get("username", "?"),
        # Downloads of the versions made for this model, which is what Civitai ranks
        # on; the model-wide total also counts versions for other bases.
        downloads=sum(download_count(v) for v in versions_for_us),
        nsfw=is_adult(item),
        rank=-position,
        page=f"https://civitai.com/models/{item['id']}",
        files=safetensors_files(newest),
        trigger=newest.get("trainedWords") or [],
        description=strip_html(item.get("description") or "")[:400],
    )


def search_civitai(model: Entry, query: str, nsfw: bool, sort: str) -> list[LoraResult]:
    if not model.civitai_bases:
        raise ValueError(f"no Civitai category known for {model.key}; try Hugging Face")
    data = get_json("https://civitai.com/api/v1/models?"
                    + urllib.parse.urlencode(civitai_params(model, query, nsfw, sort)))
    results = (civitai_result(item, position, model.civitai_bases)
               for position, item in enumerate(data.get("items", [])))
    # Already ranked by Civitai for the period.
    return [result for result in results if result and (nsfw or not result.nsfw)]


FINDERS = {"civitai": search_civitai, "hf": search_hf}
