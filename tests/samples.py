"""Fixtures shared by several test modules."""

from mflux_tui import catalog



def make_entry(**quants):
    return catalog.Entry(
        "flux2-klein-4b", "mflux-generate-flux2", "black-forest-labs/FLUX.2-klein-4B",
        {bits: {"repo": f"org/m-{bits}", "size": size} for bits, size in quants.items()},
    )


HF_ITEMS = [
    {"id": "alice/cool-lora", "downloads": 5, "tags": [], "trendingScore": 9,
     "siblings": [{"rfilename": "a b.safetensors"}, {"rfilename": "readme.md"}],
     "cardData": {"instance_prompt": "cool style"}},
    {"id": "bob/adult-lora", "downloads": 50, "tags": ["not-for-all-audiences"], "siblings": []},
]


CIVITAI = {"items": [
    {"id": 1, "name": "Good", "creator": {"username": "carol"}, "nsfw": False, "nsfwLevel": 1,
     "description": "<p>Hello   <b>there</b></p>",
     "modelVersions": [
         {"baseModel": "Other", "stats": {"downloadCount": 1000}},
         {"baseModel": "Flux.2 Klein 4B", "trainedWords": ["trig"], "stats": {"downloadCount": 7},
          "files": [{"name": "g.safetensors", "downloadUrl": "http://x/g"},
                    {"name": "g.zip", "downloadUrl": "http://x/z"}]}]},
    {"id": 2, "name": "Adult", "nsfw": False, "nsfwLevel": 8,
     "modelVersions": [{"baseModel": "Flux.2 Klein 4B", "files": []}]},
    {"id": 3, "name": "WrongBase", "modelVersions": [{"baseModel": "Other"}]},
]}
