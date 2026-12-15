"""Read the VDR multilingual training set: parquet files of pages with an id, a question and the ids of wrong pages."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
from huggingface_hub import list_repo_files


def document_of(page_id: str) -> str:
    """Return the document hash in a VDR page id, `<language>_<page>_<document hash>`.

    Args:
        page_id (str): VDR page id.

    Returns:
        str: Document hash.
    """
    return page_id.rsplit("_", 1)[-1]


def training_files(repo: str, revision: str, languages: list[str]) -> dict[str, list[str]]:
    """List the VDR parquet files of each language.

    Args:
        repo (str): Dataset repo.
        revision (str): Dataset revision.
        languages (list[str]): Language folders.

    Returns:
        dict[str, list[str]]: File paths in the repo, per language.
    """
    names = list_repo_files(repo, repo_type="dataset", revision=revision)
    files = {lang: sorted(n for n in names if re.fullmatch(rf"{lang}/[^/]+\.parquet", n)) for lang in languages}
    missing = [lang for lang, paths in files.items() if not paths]
    if missing:
        raise SystemExit(f"No parquet files for {missing} in {repo}.")
    return files


def iter_training_images(path: Path, page_ids: set[str] | None = None) -> Iterator[tuple[str, bytes]]:
    """Stream the encoded page images of a VDR file.

    Args:
        path (Path): Parquet file.
        page_ids (set[str] | None): Pages to yield; None = all.

    Returns:
        Iterator[tuple[str, bytes]]: (page id, image bytes).
    """
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=32, columns=["id", "image"]):
            ids, images = batch.column("id"), batch.column("image")
            for i in range(batch.num_rows):
                page_id = ids[i].as_py()
                if page_ids is None or page_id in page_ids:
                    yield page_id, images[i].as_py()["bytes"]
