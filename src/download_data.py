from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import shutil

REVISION = "cc97294c35939b99347da1c60090d7994de7076f"
BASE = f"https://huggingface.co/datasets/cambridge-climb/BabyLM/resolve/{REVISION}/clean"
SOURCES = ("aochildes", "bnc_spoken", "cbt", "children_stories", "gutenberg",
           "open_subtitles", "qed", "simple_wikipedia", "switchboard", "wikipedia")


def fetch(path):
    if path.exists() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/{path.parent.name}/{path.name}"
    for attempt in range(3):
        try:
            tmp = path.with_suffix(".tmp")
            with urlopen(url, timeout=45) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            if not tmp.stat().st_size:
                raise IOError(f"Empty file at {url}")
            tmp.replace(path)
            return
        except OSError:
            if attempt == 2:
                raise


def prepare():
    paths = [Path("data") / split / f"{name}.txt"
             for split in ("10M", "dev") for name in SOURCES]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, paths))


def lines(split, source):
    """Keep the original order within a single source, skipping the file header."""
    with Path(f"data/{split}/{source}.txt").open(encoding="utf-8-sig") as file:
        for index, line in enumerate(file):
            if index == 0 and line.strip() == f"{source}.txt":
                continue
            if line.strip():
                yield line.strip()


if __name__ == "__main__":
    prepare()
