"""Study profiles, test-split selection, deterministic sampling, and preparation."""

import copy
from collections import Counter

import pytest

from scripts.setup_common import ROOT
from src.artifacts import read
from src.data import prepare, select_questions
from src.plotting import study_label
from src.run_experiments import validate_config


@pytest.mark.parametrize("name", ["pilot", "full_study"])
def test_profiles_preserve_scientific_protocol(name):
    config = read(ROOT / f"config/{name}.json")
    validate_config(config)
    assert config["question_split"] == ("test" if name == "full_study" else "validation")
    if name == "full_study":
        assert config["sample_counts"] == {"mmlu_pro": 1000, "arc_challenge": 500}
        evaluations = sum(config["sample_counts"].values()) * (
            1 + (len(config["context_budgets"]) - 1) * len(config["distractor_seeds"]))
        assert evaluations == 24000
        pilot = read(ROOT / "config/pilot.json")
        changed = {k for k in config if config[k] != pilot[k]}
        assert changed == {"purpose", "question_split", "sample_counts"}


@pytest.mark.parametrize("name", ["pilot", "full_study"])
@pytest.mark.parametrize("change", [
    {"question_split": "train"}, {"purpose": "unlabeled results"},
    {"enable_thinking": True}, {"quantization": True}, {"dtype": "float32"},
    {"distractor_seeds": [10]}, {"context_budgets": [0, 2048]},
    {"sample_counts": {"mmlu_pro": 0, "arc_challenge": 500}},
    {"sample_counts": {"mmlu_pro": True, "arc_challenge": 500}},
    {"sample_counts": []}, {"selection_seed": True}, {"batch_size": True},
    {"batch_size": 8}, {"minimum_vram_gib": float("nan")},
    {"minimum_vram_gib": 0}, {"expected_gpu": "A40"}, {"maximum_memory_fraction": .75},
    {"unexpected": 1},
])
def test_reject_unsupported_configuration(name, change):
    config = read(ROOT / f"config/{name}.json")
    config.update(change)
    with pytest.raises(ValueError):
        validate_config(config)


def test_pilot_cannot_be_mislabeled_as_full_study():
    config = read(ROOT / "config/pilot.json")
    config["question_split"] = "test"
    with pytest.raises(ValueError, match="purpose"):
        validate_config(config)
    config = read(ROOT / "config/full_study.json")
    config["question_split"] = "validation"
    with pytest.raises(ValueError, match="purpose"):
        validate_config(config)


def datasets_for_test():
    mmlu = [{"question_id": i, "question": f"Question {i}", "options": ["A", "B"],
             "answer": "A", "answer_index": 0, "category": "math" if i < 900 else "history"}
            for i in range(1200)]
    arc = [{"id": str(i), "question": f"Question {i}",
            "choices": {"text": ["A", "B"], "label": ["A", "B"]}, "answerKey": "A"}
           for i in range(600)]
    return {"mmlu_pro": mmlu, "arc_challenge": arc}


def test_full_sample_eligibility_stratification_and_determinism(monkeypatch):
    from src import data
    monkeypatch.setattr(data, "render_question", lambda tokenizer, question, background:
                        {"input_tokens": 2048 if question["question_id"] == "0" else 10})
    config = read(ROOT / "config/full_study.json")
    datasets = datasets_for_test()
    questions, report = select_questions(None, datasets, config)
    again, again_report = select_questions(None, datasets, config)
    assert questions == again and report == again_report
    assert Counter(q["dataset"] for q in questions.values()) == config["sample_counts"]
    assert {q["split"] for q in questions.values()} == {"test"}
    assert "mmlu_pro:0" not in questions and "arc_challenge:0" not in questions
    assert report["mmlu_pro"]["sample_subject_counts"] == {"math": 750, "history": 250}
    assert len(report["arc_challenge"]["excluded"]) == 1
    for item in report.values():
        assert sum(item["sample_subject_counts"].values()) == len(item["selected_ids"])


def test_preparation_loads_test_splits_and_builds_paired_matrix(monkeypatch):
    import datasets
    from src import data
    loaded = []
    sources = datasets_for_test()
    sources["wiki"] = [{"text": "background"}]
    def load(path):
        loaded.append(path)
        return sources[path]
    monkeypatch.setattr(datasets, "load_from_disk", load)
    monkeypatch.setattr(data, "render_question", lambda *args: {"input_tokens": 10})
    monkeypatch.setattr(data, "make_stream", lambda *args: {"text": "background"})
    monkeypatch.setattr(data, "make_case", lambda tokenizer, q, sid, stream, budget, seed, offsets=None:
                        {"evaluation_id": f"{q['question_key']}:{budget}:{seed}",
                         "question_key": q["question_key"], "split": q["split"],
                         "context_budget": budget, "distractor_seed": seed})
    config = copy.deepcopy(read(ROOT / "config/full_study.json"))
    config["sample_counts"] = {"mmlu_pro": 2, "arc_challenge": 2}
    validate_config(config)
    resources = {"datasets": [{"key": key, "revision": "pinned", "splits": {
        "test": {"prepared_path": key}, "validation": {"prepared_path": "must-not-load"}}}
        for key in config["sample_counts"]] + [
        {"key": "wikitext", "revision": "pinned", "splits": {"train": {"prepared_path": "wiki"}}}]}
    tokenizer = lambda *args, **kwargs: {"offset_mapping": [(0, 1)]}
    questions, selection, streams, plan = prepare(tokenizer, resources, config)
    assert loaded == ["mmlu_pro", "arc_challenge", "wiki"]
    assert len(plan) == 64 and len(streams) == 12
    for qkey in questions:
        cases = [c for c in plan if c["question_key"] == qkey]
        assert len([c for c in cases if c["context_budget"] == 0]) == 1
        assert {(c["context_budget"], c["distractor_seed"]) for c in cases if c["context_budget"]} == {
            (budget, seed) for budget in config["context_budgets"][1:] for seed in config["distractor_seeds"]}
        assert {c["split"] for c in cases} == {"test"}


@pytest.mark.parametrize("purpose,label", [
    ("full study; held-out test splits", "full study"),
    ("scientific pilot; validation split only; not main-study results", "pilot"),
    ("SYNTHETIC TEST ONLY; no model inference", "synthetic validation"),
])
def test_plot_labels_distinguish_full_study_from_pilot(purpose, label):
    assert study_label(purpose) == label
