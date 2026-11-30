"""No network or real email: exercise dynamic counts, resume and SMTP boundaries."""

import json
from unittest.mock import MagicMock

import pytest

from src import notifications as module
from src.notifications import Notifications, send_email


@pytest.fixture
def delivered(monkeypatch):
    messages = []
    monkeypatch.setattr(module, "send_email", lambda subject, body: messages.append((subject, body)) or True)
    return messages


def plan_for(count):
    # Unequal evaluations per question: completion must use each question's plan.
    return [{"evaluation_id": f"q{q}-{i}", "question_key": f"q{q}",
             "distractor_seed": 99 + i, "context_budget": 100 * i}
            for q in range(count) for i in range(1 + q % 3)]


def records_for(plan, questions):
    return {c["evaluation_id"]: {**c, "amortized_forward_and_score_seconds": 2}
            for c in plan if c["question_key"] in questions}


@pytest.mark.parametrize("count", [1, 3, 7, 40, 101, 1500])
def test_dynamic_milestones_and_resume(tmp_path, delivered, count):
    plan = sorted(plan_for(count), key=lambda case: case["context_budget"])
    notifier = Notifications(tmp_path)
    notifier.begin(plan, {})
    for case in plan:
        notifier.checkpoint({case["evaluation_id"]: case}, case)
    notifier.finished()
    assert len(notifier.complete) == count
    assert len(notifier.seen) == len(plan)
    assert {f"inference:{p}" for p in (25, 50, 75)
            if 100 * (len(plan) - 1) >= p * len(plan)} <= notifier.sent
    assert len(delivered) <= 5  # initial transition plus at most four emails
    assert f"{count}/{count}" in delivered[-1][1]
    assert f"{len(plan)}/{len(plan)}" in delivered[-1][1]
    assert "Inference finished" in delivered[-1][0]
    before = len(delivered)
    resumed = Notifications(tmp_path)
    resumed.begin(plan, records_for(plan, {f"q{q}" for q in range(count)}), resumed=True)
    resumed.finished()
    assert len(delivered) == before


def test_partial_question_not_complete_and_coalescing(tmp_path, delivered):
    plan = plan_for(4)
    notifier = Notifications(tmp_path)
    notifier.begin(plan, {})
    partial = [c for c in plan if c["question_key"] == "q2"][:2]
    notifier.checkpoint({c["evaluation_id"]: c for c in partial})
    assert not notifier.complete
    assert "25%" in delivered[-1][1]
    assert "Completed questions: 0/4" in delivered[-1][1]
    notifier.checkpoint(records_for(plan, {"q0", "q1", "q2"}))
    assert len(delivered) == 3
    assert "50%, 75%" in delivered[-1][1]
    resumed = Notifications(tmp_path)
    resumed.begin(plan, records_for(plan, {"q0", "q1", "q2"}), resumed=True)
    assert "Resuming" in delivered[-1][0]
    before = len(delivered)
    resumed.checkpoint(records_for(plan, {"q0", "q1", "q2"}))
    assert len(delivered) == before
    resumed.checkpoint(records_for(plan, {"q0", "q1", "q2", "q3"}))
    assert len(delivered) == before
    resumed.finished()
    assert "Inference finished" in delivered[-1][0]


def test_time_based_inference_update_between_milestones(tmp_path, delivered, monkeypatch):
    plan = plan_for(40)
    notifier = Notifications(tmp_path)
    notifier.begin(plan, {})
    start = notifier.last_inference_update
    case = plan[0]
    monkeypatch.setattr(module.time, "monotonic", lambda: start + module.INFERENCE_UPDATE_SECONDS - 1)
    notifier.checkpoint({case["evaluation_id"]: case}, case)
    assert len(delivered) == 1
    monkeypatch.setattr(module.time, "monotonic", lambda: start + module.INFERENCE_UPDATE_SECONDS)
    notifier.checkpoint({}, case)
    notifier.checkpoint({}, case)
    assert len(delivered) == 2
    assert f"1/{len(plan)} evaluations saved" in delivered[-1][0]


def test_failure_is_not_marked_sent_and_retried_on_resume(tmp_path, monkeypatch, delivered):
    plan = plan_for(1)
    monkeypatch.setattr(module, "send_email", lambda *args: False)
    notifier = Notifications(tmp_path)
    notifier.begin(plan, {})
    notifier.checkpoint(records_for(plan, {"q0"}))
    notifier.finished()
    assert not notifier.sent
    assert not notifier.path.exists()
    messages = []
    monkeypatch.setattr(module, "send_email", lambda *args: messages.append(args) or True)
    resumed = Notifications(tmp_path)
    resumed.begin(plan, records_for(plan, {"q0"}), resumed=True)
    resumed.finished()
    assert len(messages) == 1
    assert "Inference finished" in messages[0][0]


def test_eta_requires_timings_for_remaining_context_lengths(tmp_path, delivered):
    plan = plan_for(4)
    notifier = Notifications(tmp_path)
    notifier.begin(plan, {})
    notifier.checkpoint(records_for(plan, {"q0"}))
    assert "collecting timing" in notifier.eta()
    notifier.checkpoint(records_for(plan, {"q0", "q1", "q2"}))
    assert "provisional" in notifier.eta()


def test_errors_and_requested_stop_preserve_results(tmp_path, delivered):
    notifier = Notifications(tmp_path)
    notifier.begin(plan_for(4), {})
    notifier.stopped_early()
    assert "stopped early" in delivered[-1][0]
    notifier.phase = "calibration"
    with pytest.raises(ValueError, match="private-details"):
        with notifier.watch():
            raise ValueError("private-details")
    assert "Stopped during calibration" in delivered[-1][0]
    assert "private-details" not in delivered[-1][1]


def test_state_write_failure_does_not_stop_work(tmp_path, delivered, monkeypatch):
    monkeypatch.setattr(module, "write_json", MagicMock(side_effect=OSError("disk")))
    Notifications(tmp_path).emit("test", "Title", "Body")
    assert delivered


@pytest.mark.parametrize("security", ["ssl", "starttls"])
@pytest.mark.parametrize("recipients", [("reader@example.org",), ("reader@example.org", "team@example.org")])
def test_smtp_tls_delivery(monkeypatch, security, recipients):
    monkeypatch.setenv("TC_EMAIL_ENABLED", "1")
    monkeypatch.setenv("TC_SMTP_HOST", "smtp.example.org")
    monkeypatch.setenv("TC_EMAIL_FROM", "sender@example.org")
    monkeypatch.setenv("TC_SMTP_USERNAME", "sender@example.org")
    monkeypatch.setenv("TC_SMTP_PASSWORD", "secret")
    monkeypatch.setenv("TC_SMTP_SECURITY", security)
    monkeypatch.delenv("TC_SMTP_PORT", raising=False)
    monkeypatch.setenv("TC_EMAIL_TO", ", ".join(recipients))
    client = MagicMock()
    factory = MagicMock(return_value=client)
    monkeypatch.setattr(module.smtplib, "SMTP_SSL" if security == "ssl" else "SMTP", factory)
    assert send_email("Title", "Body")
    factory.assert_called_once()
    assert factory.call_args.args[1] == (465 if security == "ssl" else 587)
    connection = client
    assert connection.starttls.called == (security == "starttls")
    connection.login.assert_called_once_with("sender@example.org", "secret")
    message = connection.send_message.call_args.args[0]
    assert tuple(address.addr_spec for address in message["To"].addresses) == recipients
    assert message["Subject"] == "Title"


def test_disabled_and_bad_credentials_do_not_raise(monkeypatch, caplog):
    monkeypatch.setenv("TC_EMAIL_ENABLED", "0")
    factory = MagicMock(side_effect=RuntimeError("private-secret"))
    monkeypatch.setattr(module.smtplib, "SMTP_SSL", factory)
    assert not send_email("Title", "Body")
    factory.assert_not_called()
    monkeypatch.setenv("TC_EMAIL_ENABLED", "1")
    monkeypatch.setenv("TC_SMTP_HOST", "smtp.example.org")
    monkeypatch.setenv("TC_EMAIL_FROM", "sender@example.org")
    monkeypatch.setenv("TC_EMAIL_TO", "reader@example.org")
    monkeypatch.setenv("TC_SMTP_SECURITY", "ssl")
    assert not send_email("Title", "Body")
    factory.assert_called_once()
    assert "private-secret" not in caplog.text


@pytest.mark.parametrize("recipients", [None, "", "  "])
def test_enabled_email_requires_explicit_recipients(monkeypatch, caplog, recipients):
    monkeypatch.setenv("TC_EMAIL_ENABLED", "1")
    monkeypatch.setenv("TC_SMTP_HOST", "smtp.example.org")
    monkeypatch.setenv("TC_EMAIL_FROM", "sender@example.org")
    if recipients is None:
        monkeypatch.delenv("TC_EMAIL_TO", raising=False)
    else:
        monkeypatch.setenv("TC_EMAIL_TO", recipients)
    smtp = MagicMock()
    monkeypatch.setattr(module.smtplib, "SMTP", smtp)
    monkeypatch.setattr(module.smtplib, "SMTP_SSL", smtp)

    assert not send_email("Title", "Body")
    smtp.assert_not_called()
    assert "TC_EMAIL_TO" in caplog.text


def test_preparation_estimate_uses_previous_timing(tmp_path, delivered, monkeypatch):
    directory = tmp_path / "runs" / "first"
    directory.mkdir(parents=True)
    notifier = Notifications(directory)
    config = {"sample_counts": {"a": 7, "b": 10}, "distractor_seeds": [123],
              "context_budgets": [0, 99]}
    notifier.preparing(config)
    assert "17 questions" in delivered[-1][1]
    assert "unavailable" in delivered[-1][1]
    (directory / "preparation.json").write_text(json.dumps({"questions": 17, "evaluations": 34}))
    monkeypatch.setattr(module.time, "monotonic", lambda: notifier.started + 120)
    notifier.prepared(directory, True)
    assert "awaiting calibration" in delivered[-1][0]
    assert "Inference has not started" in delivered[-1][1]
    second = Notifications(directory.parent / "second")
    second.preparing(config)
    assert "about 2 minutes" in delivered[-1][1]
    assert "provisional" in delivered[-1][1]


@pytest.mark.parametrize("packaging_fails", [False, True])
def test_combined_cli_finishes_after_packaging(tmp_path, delivered, monkeypatch, packaging_fails):
    from src import run_experiments as runner
    from src import analyze_results
    from scripts import package_run
    from scripts.setup_common import write_json
    run = tmp_path / "run"
    output = tmp_path / "analysis"
    archive = tmp_path / "archive.tar.gz"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"sample_counts": {"a": 3}, "distractor_seeds": [17],
                                  "context_budgets": [0, 99]}))
    monkeypatch.setattr("sys.argv", ["runner", "--config", str(config), "--run-dir", str(run),
                                     "--analysis-output", str(output), "--archive", str(archive)])
    monkeypatch.setattr(runner, "configure_paths", lambda: {})
    monkeypatch.setattr(runner, "persistent_path", lambda p: p)
    from contextlib import nullcontext
    monkeypatch.setattr(runner, "writer_lock", lambda p: nullcontext())
    monkeypatch.setattr(runner, "prepare_run", lambda run, *args: write_json(
        run / "preparation.json", {"questions": 3, "evaluations": 6}))
    def execute(run, limit, pause, benchmark, notifications):
        plan = plan_for(3)
        notifications.begin(plan, {})
        notifications.checkpoint(records_for(plan, {"q2"}), plan[-1])
        notifications.checkpoint(records_for(plan, {"q0", "q1", "q2"}), plan[-1])
        return True

    def analyze(run_dir, analysis_dir, settings):
        assert run_dir == run
        assert "Inference progress" in delivered[-1][0]
        analysis_dir.mkdir()

    def package(args):
        assert args.include == [run, output]
        assert output.is_dir()
        assert "Inference progress" in delivered[-1][0]
        if packaging_fails:
            raise OSError("archive failed")
        args.output.touch()

    monkeypatch.setattr(runner, "execute", execute)
    monkeypatch.setattr(analyze_results, "analyze", analyze)
    monkeypatch.setattr(package_run, "package", package)
    if packaging_fails:
        with pytest.raises(OSError, match="archive failed"):
            runner.main()
        assert "Stopped during packaging" in delivered[-1][0]
        assert all("Run finished" not in subject for subject, _ in delivered)
        return
    runner.main()
    assert len(delivered) == 4
    assert "Preparing" in delivered[0][0]
    assert "starting inference" in delivered[1][0]
    assert "Run finished" in delivered[3][0]
    assert str(archive) in delivered[3][1]
    assert archive.is_file()


def test_analysis_cli_keeps_notification_state_outside_output(tmp_path, delivered, monkeypatch):
    from src import analyze_results as analysis
    run, output = tmp_path / "run", tmp_path / "analysis"
    monkeypatch.setattr("sys.argv", ["analysis", "--run", str(run), "--output", str(output)])
    monkeypatch.setattr(analysis, "configure_paths", lambda: {})
    monkeypatch.setattr(analysis, "load_run", lambda *args: ({}, {}, plan_for(7)))
    monkeypatch.setattr(analysis, "analyze", lambda *args: None)
    analysis.main()
    assert "Starting analysis" in delivered[0][0]
    assert "Analysis finished" in delivered[1][0]
    assert not (run / "notifications.json").exists()
    assert not (output / "notifications.json").exists()
    assert (tmp_path / "analysis.notifications" / "notifications.json").exists()


def test_packaging_cli_hooks(tmp_path, delivered, monkeypatch):
    from scripts import package_run
    monkeypatch.setattr("sys.argv", ["packager", "--include", str(tmp_path / "run"),
                                     "--output", str(tmp_path / "backup.tar.gz")])
    monkeypatch.setattr(package_run, "package", lambda args: None)
    package_run.main()
    assert "Starting packaging" in delivered[0][0]
    assert "Packaging finished" in delivered[1][0]


@pytest.mark.parametrize("enabled", [None, "0"])
def test_experiment_lifecycle_without_any_email_setup(tmp_path, monkeypatch, caplog, enabled):
    # A clean instructor environment must not attempt SMTP or request credentials.
    for key in list(module.os.environ):
        if key.startswith(("TC_EMAIL_", "TC_SMTP_")):
            monkeypatch.delenv(key)
    if enabled is not None:
        monkeypatch.setenv("TC_EMAIL_ENABLED", enabled)
    smtp = MagicMock(side_effect=AssertionError("SMTP must not be contacted"))
    monkeypatch.setattr(module.smtplib, "SMTP", smtp)
    monkeypatch.setattr(module.smtplib, "SMTP_SSL", smtp)
    notifier = Notifications(tmp_path)
    with notifier.watch():
        notifier.preparing({"sample_counts": {"dataset": 7}, "distractor_seeds": [99],
                            "context_budgets": [0, 100]})
        plan = plan_for(7)
        notifier.begin(plan, {})
        notifier.checkpoint(records_for(plan, {f"q{q}" for q in range(7)}))
        notifier.emit("analysis-start", "Starting analysis", "Analyze results")
        notifier.emit("analysis-finished", "Analysis finished", "Reports saved")
        notifier.emit("packaging-finished", "Packaging finished", "Archive verified")
    assert len(notifier.complete) == 7
    smtp.assert_not_called()
    assert not caplog.records
    assert not notifier.path.exists()
