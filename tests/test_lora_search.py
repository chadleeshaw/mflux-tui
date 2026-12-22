"""LoRA search against Civitai and Hugging Face (network stubbed)."""

import pytest
from samples import CIVITAI, HF_ITEMS, make_entry

from mflux_tui import lora_search


def test_search_hf_filters_nsfw_and_builds_results(monkeypatch):
    monkeypatch.setattr(lora_search, "get_json", lambda url: HF_ITEMS)
    entry = make_entry()
    results = lora_search.search_hf(entry, "", nsfw=False, sort="Top this month")
    assert [r.name for r in results] == ["cool-lora"]
    only = results[0]
    assert (only.author, only.source_label, only.trigger, only.nsfw) == ("alice", "Hugging Face", ["cool style"], False)
    assert only.files == [("a b.safetensors",
                           "https://huggingface.co/alice/cool-lora/resolve/main/a%20b.safetensors")]
    assert len(lora_search.search_hf(entry, "", nsfw=True, sort="Top this month")) == 2


def test_search_hf_dedupes_across_bases_and_sorts_by_rank(monkeypatch):
    monkeypatch.setattr(lora_search, "get_json", lambda url: HF_ITEMS)
    entry = make_entry()
    entry.upstream = "x/Thing-Turbo"  # two bases -> two queries, same items
    results = lora_search.search_hf(entry, "q", nsfw=True, sort="Top this week")
    assert [r.name for r in results] == ["cool-lora", "adult-lora"]  # rank = trendingScore, 9 then 0


def test_search_civitai_results(monkeypatch):
    monkeypatch.setattr(lora_search, "get_json", lambda url: CIVITAI)
    results = lora_search.search_civitai(make_entry(), "", nsfw=False, sort="Top this month")
    assert [r.name for r in results] == ["Good"]
    good = results[0]
    assert (good.author, good.downloads, good.trigger, good.description) == ("carol", 7, ["trig"], "Hello there")
    assert good.files == [("g.safetensors", "http://x/g")]
    assert good.page == "https://civitai.com/models/1"


def test_search_civitai_nsfw_level_and_ranking(monkeypatch):
    monkeypatch.setattr(lora_search, "get_json", lambda url: CIVITAI)
    results = lora_search.search_civitai(make_entry(), "", nsfw=True, sort="Top this month")
    assert [(r.name, r.nsfw, r.author) for r in results] == [("Good", False, "carol"), ("Adult", True, "?")]
    assert results[0].rank > results[1].rank


def test_search_civitai_unknown_family_raises():
    entry = make_entry()
    entry.key = "unknown"
    with pytest.raises(ValueError):
        lora_search.search_civitai(entry, "", nsfw=False, sort="Top this month")


def test_search_civitai_request_params(monkeypatch):
    urls = []
    monkeypatch.setattr(lora_search, "get_json", lambda url: urls.append(url) or {"items": []})
    lora_search.search_civitai(make_entry(), "cats", nsfw=False, sort="Top all time")
    url = urls[0]
    assert "period=AllTime" in url and "query=cats" in url and "nsfw=false" in url
    assert url.count("baseModels=") == 2


def test_ranking_text_per_source():
    assert lora_search.count_column_title("civitai", "Top this week") == "DLs for this model"
    assert lora_search.count_column_title("hf", "Top this week") == "Trending"
    assert lora_search.count_column_title("hf", "Top this month") == "30-day DLs"
    assert lora_search.ranking_basis("civitai", "Top all time") == "ranked by Civitai downloads, all time"
    assert lora_search.ranking_basis("hf", "Top this week") == "ranked by Hugging Face trending score"
