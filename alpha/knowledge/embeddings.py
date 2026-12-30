"""SentenceTransformer embedding backend implementing the Embedder protocol.

Provides local, open-source sentence embeddings (e.g. all-MiniLM-L6-v2) without
requiring external API keys.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from alpha.config import Settings


class SentenceTransformerEmbedder:
    """Embedding backend backed by sentence-transformers.

    Implements alpha.llm.Embedder protocol:
        dim: int
        embed(texts: list[str], *, is_query: bool = False) -> list[list[float]]
    """

    def __init__(
        self,
        settings: Settings | None = None,
        model_name: str | None = None,
        batch_size: int = 64,
        device: str | None = None,
    ) -> None:
        from alpha.config import get_settings

        self._s = settings or get_settings()
        self.model_name = (
            model_name
            or getattr(self._s, "sentence_transformer_model", None)
            or "all-MiniLM-L6-v2"
        )
        self.batch_size = batch_size
        self.device = device
        self._model: Any = None
        self._dim: int = getattr(self._s, "embedding_dim", 384)

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as err:
                raise ImportError(
                    "sentence-transformers is required to use SentenceTransformerEmbedder. "
                    "Install it via: pip install sentence-transformers"
                ) from err
            self._model = SentenceTransformer(self.model_name, device=self.device)
            try:
                self._dim = int(self._model.get_sentence_embedding_dimension())
            except Exception:
                pass
        return self._model

    @property
    def dim(self) -> int:
        if self._model is not None:
            try:
                return int(self._model.get_sentence_embedding_dimension())
            except Exception:
                return self._dim
        return self._dim

    @dim.setter
    def dim(self, value: int) -> None:
        self._dim = value

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []

        model = self._get_model()
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            embeddings = model.encode(
                batch,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            # convert numpy ndarray / tensors to list[list[float]]
            if hasattr(embeddings, "tolist"):
                out.extend(embeddings.tolist())
            else:
                out.extend([list(map(float, vec)) for vec in embeddings])
        return out


class FastEmbedEmbedder:
    """Lightweight ONNX Runtime embedding backend (no PyTorch required).

    Designed for online CPU deployment inside compact containers such as
    Render Starter (512 MB RAM). Defaults to BAAI/bge-small-en-v1.5 (384-dim).
    """

    def __init__(
        self,
        settings: Settings | None = None,
        model_name: str | None = None,
        cache_dir: str | None = None,
        batch_size: int = 64,
    ) -> None:
        from alpha.config import get_settings

        self._s = settings or get_settings()
        self.model_name = (
            model_name
            or getattr(self._s, "fastembed_model", None)
            or "BAAI/bge-small-en-v1.5"
        )
        self.cache_dir = cache_dir or getattr(self._s, "fastembed_cache_dir", None) or None
        self.batch_size = batch_size
        self._model: Any = None
        # bge-small-en-v1.5 & all-MiniLM-L6-v2 are 384-dim; bge-base is 768; bge-large is 1024
        default_dim = 384
        lower = self.model_name.lower()
        if "large" in lower:
            default_dim = 1024
        elif "base" in lower:
            default_dim = 768
        self._dim: int = default_dim

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as err:
                raise ImportError(
                    "fastembed is required for FastEmbedEmbedder. "
                    "Install it via: pip install 'alpha-pipeline[embed_local]'"
                ) from err
            kwargs: dict[str, Any] = {"model_name": self.model_name}
            if self.cache_dir:
                kwargs["cache_dir"] = self.cache_dir
            self._model = TextEmbedding(**kwargs)
        return self._model

    @property
    def dim(self) -> int:
        return self._dim

    @dim.setter
    def dim(self, value: int) -> None:
        self._dim = int(value)

    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        # fastembed distinguishes query_embed vs passage_embed for BGE asymmetric retrieval
        if is_query and hasattr(model, "query_embed"):
            gen = model.query_embed(texts)
        else:
            gen = model.embed(texts, batch_size=self.batch_size)
        out: list[list[float]] = []
        for vec in gen:
            arr = vec.tolist() if hasattr(vec, "tolist") else [float(x) for x in vec]
            out.append(arr)
        if out:
            self._dim = len(out[0])
        return out
