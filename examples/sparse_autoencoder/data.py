"""GPT-2 small activations and OpenAI's TopK sparse autoencoders for them.

* Autoencoders: the ``v5_32k`` (32,768 latents) and ``v5_128k`` (131,072 latents)
  families OpenAI released with Gao et al. (2024), TopK with ``k = 32``, trained on
  the residual stream of GPT-2 small; one file per layer (202 MB and 808 MB), checked
  against the MD5 the storage service publishes for it.
* Activations: the residual stream after block ``layer`` of GPT-2 small
  (``transformers``' ``"gpt2"``), layer 8 by default as in the paper, on contexts of
  64 tokens as in the paper.
* Text: the paper does not name the text its activations came from. This example uses
  the 25,000 test reviews of the IMDB movie-review archive (Maas et al., 2011),
  English web text that the Long Range Arena example downloads too, concatenated
  with GPT-2's end-of-text token between reviews.

Everything downloads on first use into ``root`` (default ``$SCORCH_DATA_DIR``, else
``~/.cache/scorch/data``); GPT-2 goes to the Hugging Face cache. Activations are
cached as ``gpt2_layer<L>_<tokens>.pt``.
"""

from __future__ import annotations

import hashlib
import os
import tarfile
import urllib.request
from pathlib import Path
from typing import List, Optional

import torch

SAE_URL = (
    "https://openaipublic.blob.core.windows.net/sparse-autoencoder/gpt2-small/"
    "{location}_{family}/autoencoders/{layer}.pt"
)
SAE_MD5 = {  # resid_post_mlp, layer 8
    ("v5_32k", 8): "34fd00923dcdf50d3882660c0058fc6d",
    ("v5_128k", 8): "05e0e0b1e249cbf066718cc573f7a079",
}
FAMILIES = {"v5_32k": 32768, "v5_128k": 131072}
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
IMDB_SHA256 = "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe"
CONTEXT = 64


def default_root() -> Path:
    env = os.environ.get("SCORCH_DATA_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "scorch" / "data"


def _fetch(url: str, path: Path, algorithm: str, digest: Optional[str]) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, tmp)
    h = hashlib.new(algorithm)
    with open(tmp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if digest is not None and h.hexdigest() != digest:
        tmp.unlink()
        raise RuntimeError(f"{url}: {algorithm} {h.hexdigest()}, expected {digest}")
    tmp.rename(path)
    return path


def load_sae_state(family: str = "v5_32k", layer: int = 8, root: Optional[Path] = None):
    """The state dict of one released autoencoder (``resid_post_mlp`` location)."""
    if family not in FAMILIES:
        raise ValueError(
            f"unknown family {family!r}; choose from {', '.join(FAMILIES)}"
        )
    root = Path(root) if root is not None else default_root()
    url = SAE_URL.format(location="resid_post_mlp", family=family, layer=layer)
    path = _fetch(
        url,
        root / "openai_sae" / family / f"{layer}.pt",
        "md5",
        SAE_MD5.get((family, layer)),
    )
    return torch.load(path, map_location="cpu", weights_only=True)


def imdb_texts(root: Optional[Path] = None, split: str = "test") -> List[str]:
    """The reviews of one split of the IMDB archive, in a fixed order."""
    root = Path(root) if root is not None else default_root()
    archive = _fetch(
        IMDB_URL, root / "imdb" / "aclImdb_v1.tar.gz", "sha256", IMDB_SHA256
    )
    texts = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if (
                member.isfile()
                and len(parts) == 4
                and parts[1] == split
                and parts[2] in ("pos", "neg")
            ):
                f = tar.extractfile(member)
                assert f is not None
                texts.append((parts[2], parts[3], f.read().decode("utf-8")))
    texts.sort()
    return [t[2] for t in texts]


@torch.no_grad()
def gpt2_activations(
    num_tokens: int, layer: int = 8, root: Optional[Path] = None, batch: int = 64
) -> torch.Tensor:
    """``(num_tokens, 768)`` residual-stream activations after block ``layer`` of
    GPT-2 small, from contexts of 64 tokens of IMDB test reviews."""
    if not 0 <= layer <= 10:
        # transformers applies the final LayerNorm to the last hidden state, so the
        # residual stream after block 11 is not available from hidden_states.
        raise ValueError(f"layer must be 0 to 10, got {layer}")
    root = Path(root) if root is not None else default_root()
    cache = root / "gpt2_activations" / f"gpt2_layer{layer}_{num_tokens}.pt"
    if cache.exists():
        return torch.load(cache)
    from transformers import GPT2Model, GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2Model.from_pretrained("gpt2").eval()
    n_ctx = -(-num_tokens // CONTEXT)
    ids: List[int] = []
    for text in imdb_texts(root):
        ids.extend(tok(text)["input_ids"] + [tok.eos_token_id])
        if len(ids) >= n_ctx * CONTEXT:
            break
    contexts = torch.tensor(ids[: n_ctx * CONTEXT]).view(n_ctx, CONTEXT)
    out = []
    for start in range(0, n_ctx, batch):
        hidden = model(contexts[start : start + batch], output_hidden_states=True)
        # hidden_states[0] is the embedding; [i] is the output of block i - 1.
        out.append(hidden.hidden_states[layer + 1].reshape(-1, 768))
    acts = torch.cat(out)[:num_tokens].contiguous()
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(acts, cache)
    return acts
