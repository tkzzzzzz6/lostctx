"""Optional-dependency NLI and QA faithfulness checker adapters (SummaC, AlignScore, QAFactEval)."""

from __future__ import annotations

from typing import Any, Callable

from .base import CheckerResult, FaithfulnessChecker


class SummacChecker(FaithfulnessChecker):
    """NLI-based SummaC consistency checker adapter (optional `summac` dependency)."""

    name = "summac"

    def __init__(
        self,
        *,
        model_name: str = "vitc",
        granularity: str = "sentence",
        threshold: float = 0.5,
        device: str = "cuda",
        scorer_fn: Callable[[str, str], float] | None = None,
    ) -> None:
        self.model_name = model_name
        self.granularity = granularity
        self.threshold = float(threshold)
        self.device = device
        self._scorer_fn = scorer_fn
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from summac.model_summac import SummaCConv  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "SummacChecker requires the optional `summac` package "
                "(install in the checker environment or pass `scorer_fn` for testing)."
            ) from exc
        self._model = SummaCConv(
            models=[self.model_name],
            bins="percentile",
            granularity=self.granularity,
            device=self.device,
        )
        return self._model

    def check(self, memory_text: str, source_window: str, **kwargs: Any) -> CheckerResult:
        if self._scorer_fn is not None:
            score = float(self._scorer_fn(source_window, memory_text))
        else:
            model = self._ensure_model()
            out = model.score([source_window], [memory_text])
            score = float(out["scores"][0])
        score = max(0.0, min(1.0, score))
        return CheckerResult(
            score=score,
            faithful_pred=score >= self.threshold,
            meta={"checker": self.name, "model_name": self.model_name, "threshold": self.threshold},
        )


class AlignScoreChecker(FaithfulnessChecker):
    """AlignScore factual consistency checker adapter (optional `alignscore` dependency)."""

    name = "alignscore"

    def __init__(
        self,
        *,
        ckpt_path: str = "",
        model_name: str = "roberta-large",
        evaluation_mode: str = "nli_sp",
        threshold: float = 0.5,
        device: str = "cuda",
        scorer_fn: Callable[[str, str], float] | None = None,
    ) -> None:
        self.ckpt_path = ckpt_path
        self.model_name = model_name
        self.evaluation_mode = evaluation_mode
        self.threshold = float(threshold)
        self.device = device
        self._scorer_fn = scorer_fn
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from alignscore import AlignScore  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "AlignScoreChecker requires the optional `alignscore` package "
                "(install in the checker environment or pass `scorer_fn` for testing)."
            ) from exc
        self._model = AlignScore(
            model=self.model_name,
            batch_size=8,
            device=self.device,
            ckpt_path=self.ckpt_path,
            evaluation_mode=self.evaluation_mode,
        )
        return self._model

    def check(self, memory_text: str, source_window: str, **kwargs: Any) -> CheckerResult:
        if self._scorer_fn is not None:
            score = float(self._scorer_fn(source_window, memory_text))
        else:
            model = self._ensure_model()
            scores = model.score(contexts=[source_window], claims=[memory_text])
            score = float(scores[0])
        score = max(0.0, min(1.0, score))
        return CheckerResult(
            score=score,
            faithful_pred=score >= self.threshold,
            meta={"checker": self.name, "mode": self.evaluation_mode, "threshold": self.threshold},
        )


class QAFactEvalChecker(FaithfulnessChecker):
    """QA-based QAFactEval faithfulness checker adapter (optional `qafacteval` dependency)."""

    name = "qafacteval"

    def __init__(
        self,
        *,
        model_folder: str = "",
        threshold: float = 0.5,
        cuda_device: int = 0,
        scorer_fn: Callable[[str, str], float] | None = None,
    ) -> None:
        self.model_folder = model_folder
        self.threshold = float(threshold)
        self.cuda_device = cuda_device
        self._scorer_fn = scorer_fn
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from qafacteval import QAFactEval  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "QAFactEvalChecker requires the optional `qafacteval` package "
                "(install in the checker environment or pass `scorer_fn` for testing)."
            ) from exc
        self._model = QAFactEval(
            cuda_device=self.cuda_device,
            use_lerc_quip=True,
            verbose=False,
            generation_batch_size=8,
            answering_batch_size=8,
            lerc_batch_size=8,
            model_folder=self.model_folder,
        )
        return self._model

    def check(self, memory_text: str, source_window: str, **kwargs: Any) -> CheckerResult:
        if self._scorer_fn is not None:
            score = float(self._scorer_fn(source_window, memory_text))
        else:
            model = self._ensure_model()
            results = model.score_batch_qafacteval([source_window], [[memory_text]], return_qa_pairs=False)
            raw_entry = results[0][0]
            score = float(raw_entry.get("qa-eval", {}).get("lerc_quip", 0.0))
        score = max(0.0, min(1.0, score))
        return CheckerResult(
            score=score,
            faithful_pred=score >= self.threshold,
            meta={"checker": self.name, "threshold": self.threshold},
        )
