"""测试 SFT Action、泄漏、重复、长度和分布审计。"""

from copy import deepcopy

from src.agent.expert_planner import ExpertPlanner
from src.environment.capabilities import EnvironmentCapabilities
from src.environment.literature_env import LiteratureEnvironment
from src.evaluation.tasks import RetrievalTask
from src.retrieval.corpus import PaperCorpus
from src.training.sft_audit import audit_sft_samples
from src.training.sft_examples import trajectory_to_sft_examples


def _samples(
    environment: LiteratureEnvironment,
    corpus: PaperCorpus,
    task: RetrievalTask,
):  # type: ignore[no-untyped-def]
    """生成一组合法 fixture samples。"""

    plan = ExpertPlanner(environment).plan(task)
    assert plan.primary is not None
    return [
        example.to_dict()
        for example in trajectory_to_sft_examples(
            plan.primary, corpus, EnvironmentCapabilities.scifact()
        )
    ]


def test_valid_samples_pass_action_and_leakage_audit(
    fixture_environment: LiteratureEnvironment,
    fixture_corpus: PaperCorpus,
) -> None:
    """正常样本必须 100% parse/validate 且无标签泄漏。"""

    task = RetrievalTask("bm25", "BM25 lexical keyword document ranking", ["p-bm25"])
    report = audit_sft_samples(_samples(fixture_environment, fixture_corpus, task), [task])
    assert report.parse_success_rate == 1.0
    assert report.validation_success_rate == 1.0
    assert report.invalid_target_count == 0 and report.leakage_count == 0
    assert report.max_prompt_chars > 0 and report.max_prompt_words > 0


def test_injected_truth_field_is_detected(
    fixture_environment: LiteratureEnvironment,
    fixture_corpus: PaperCorpus,
) -> None:
    """serializer 外部注入 relevant_paper_ids 字段必须被 audit 捕获。"""

    task = RetrievalTask("bm25", "BM25 lexical keyword document ranking", ["p-bm25"])
    samples = deepcopy(_samples(fixture_environment, fixture_corpus, task))
    samples[0]["messages"][1]["content"] += "\nrelevant_paper_ids: [p-bm25]"
    assert audit_sft_samples(samples, [task]).leakage_count > 0

