"""The text task of the Long Range Arena benchmark (Tay et al., 2021): IMDB movie
reviews (Maas et al., 2011) classified as positive or negative from their bytes.

Each review is encoded as its UTF-8 bytes, byte ``b`` as id ``b + 1`` (id 0 is padding
in the original pipeline; this example packs batches and never pads), and truncated to
``max_len`` bytes; the Long Range Arena paper uses 4K. There are 25,000 training and
25,000 test reviews, half of each class. As in the Long Range Arena code, the test
split is the evaluation split.

The archive (84 MB) downloads on first use into ``root`` (default
``$SCORCH_DATA_DIR``, else ``~/.cache/scorch/data``) and is checked against its
SHA-256. The reviews are read from the archive directly; nothing is extracted. The
encoded splits are cached next to it as ``imdb_bytes.pt``.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

import torch

URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
SHA256 = "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe"
VOCAB_SIZE = 257


def default_root() -> Path:
    env = os.environ.get("SCORCH_DATA_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "scorch" / "data"


@dataclass
class Split:
    """Encoded reviews: review ``i`` is ``data[offsets[i]:offsets[i + 1]]``."""

    # uint8 bytes of all reviews, one after another; int64 offsets, one more than
    # there are reviews; int64 labels, 0 for negative and 1 for positive.
    data: torch.Tensor
    offsets: torch.Tensor
    labels: torch.Tensor

    def __len__(self) -> int:
        return int(self.labels.numel())

    def tokens(self, i: int, max_len: int) -> torch.Tensor:
        a = int(self.offsets[i])
        b = min(int(self.offsets[i + 1]), a + max_len)
        return self.data[a:b].long() + 1


@dataclass
class Batch:
    """Packed reviews: ``tokens`` holds the token ids of every review, one after
    another; ``lengths[i]`` is the length of review ``i``."""

    tokens: torch.Tensor
    lengths: List[int]
    labels: torch.Tensor


def _download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != SHA256:
        tmp.unlink()
        raise RuntimeError(f"{URL}: SHA-256 {digest}, expected {SHA256}")
    tmp.rename(path)


def _encode(archive: Path) -> dict:
    texts = {s: {0: [], 1: []} for s in ("train", "test")}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            # aclImdb/<split>/<pos|neg>/<id>_<rating>.txt
            parts = member.name.split("/")
            if (
                member.isfile()
                and len(parts) == 4
                and parts[1] in texts
                and parts[2] in ("pos", "neg")
            ):
                f = tar.extractfile(member)
                assert f is not None
                texts[parts[1]][int(parts[2] == "pos")].append((parts[3], f.read()))
    out = {}
    for split, by_label in texts.items():
        items = [
            (name, text, label) for label in (0, 1) for name, text in by_label[label]
        ]
        # A fixed order, independent of the archive's.
        items.sort(key=lambda t: (t[2], t[0]))
        lengths = torch.tensor([len(t[1]) for t in items], dtype=torch.long)
        offsets = torch.zeros(len(items) + 1, dtype=torch.long)
        offsets[1:] = torch.cumsum(lengths, 0)
        data = torch.frombuffer(
            bytearray(b"".join(t[1] for t in items)), dtype=torch.uint8
        )
        out[split] = {
            "data": data.clone(),
            "offsets": offsets,
            "labels": torch.tensor([t[2] for t in items], dtype=torch.long),
        }
    return out


def load_imdb(root: Optional[Path] = None) -> dict:
    """``{"train": Split, "test": Split}``, downloading and encoding on first use."""
    root = Path(root) if root is not None else default_root()
    cache = root / "imdb" / "imdb_bytes.pt"
    if not cache.exists():
        archive = root / "imdb" / "aclImdb_v1.tar.gz"
        if not archive.exists():
            _download(archive)
        torch.save(_encode(archive), cache)
    raw = torch.load(cache)
    return {k: Split(**v) for k, v in raw.items()}


def batches(
    split: Split,
    batch_size: int,
    max_len: int,
    shuffle: bool,
    generator: Optional[torch.Generator] = None,
) -> Iterator[Batch]:
    """Packed batches over one pass of ``split``."""
    order = (
        torch.randperm(len(split), generator=generator)
        if shuffle
        else torch.arange(len(split))
    )
    for start in range(0, len(split), batch_size):
        idx = order[start : start + batch_size].tolist()
        toks = [split.tokens(i, max_len) for i in idx]
        yield Batch(torch.cat(toks), [t.numel() for t in toks], split.labels[idx])


def synthetic_split(
    num: int = 64, min_len: int = 20, max_len: int = 300, seed: int = 0
) -> Split:
    """Random byte strings whose label is whether byte 1 is more frequent than byte 2,
    for tests and smoke runs."""
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(min_len, max_len + 1, (num,), generator=g)
    data = torch.randint(0, 4, (int(lengths.sum()),), generator=g).to(torch.uint8)
    offsets = torch.zeros(num + 1, dtype=torch.long)
    offsets[1:] = torch.cumsum(lengths, 0)
    labels = torch.tensor(
        [
            int((data[a:b] == 1).sum() > (data[a:b] == 2).sum())
            for a, b in zip(offsets[:-1].tolist(), offsets[1:].tolist())
        ]
    )
    return Split(data, offsets, labels)


def batch_from(split: Split, indices: Sequence[int], max_len: int) -> Batch:
    toks = [split.tokens(i, max_len) for i in indices]
    return Batch(
        torch.cat(toks), [t.numel() for t in toks], split.labels[list(indices)]
    )
