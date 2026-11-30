"""Optional, best-effort SMTP notifications; no scientific settings or credentials saved."""

import json
import logging
import math
import os
import smtplib
import ssl
import time
from collections import defaultdict
from contextlib import contextmanager
from email.message import EmailMessage
from pathlib import Path

from scripts.setup_common import write_json

LOG = logging.getLogger(__name__)
INFERENCE_UPDATE_SECONDS = 15 * 60


def duration(seconds):
    return f"about {max(1, math.ceil(seconds / 60))} minutes"


def send_email(subject, body):
    """Return False if disabled or unsuccessful. Never expose SMTP error text/secrets."""
    if os.environ.get("TC_EMAIL_ENABLED", "0").lower() not in {"1", "true", "yes"}:
        return False
    host = os.environ.get("TC_SMTP_HOST", "").strip()
    sender = os.environ.get("TC_EMAIL_FROM", "").strip()
    recipients = os.environ.get("TC_EMAIL_TO", "").strip()
    if not (host and sender and recipients):
        LOG.warning("Email notification skipped. Set TC_SMTP_HOST, TC_EMAIL_FROM, and TC_EMAIL_TO.")
        return False
    try:
        message = EmailMessage()
        message["From"], message["To"], message["Subject"] = sender, recipients, subject
        message.set_content(body)
        mode = os.environ.get("TC_SMTP_SECURITY", "starttls")
        if mode not in {"ssl", "starttls"}:
            raise ValueError("TLS is required")
        port = int(os.environ.get("TC_SMTP_PORT", "465" if mode == "ssl" else "587"))
        context = ssl.create_default_context()
        if mode == "ssl":
            client = smtplib.SMTP_SSL(host, port, timeout=10, context=context)
        else:
            client = smtplib.SMTP(host, port, timeout=10)
        with client:
            if mode == "starttls":
                client.starttls(context=context)
            if os.environ.get("TC_SMTP_USERNAME"):
                client.login(os.environ["TC_SMTP_USERNAME"], os.environ["TC_SMTP_PASSWORD"])
            client.send_message(message)
        return True
    except Exception as error:
        LOG.warning("Email notification failed (%s); continuing. Check SMTP configuration.",
                    type(error).__name__)
        return False


class Notifications:
    def __init__(self, directory, label=None):
        self.directory = Path(directory)
        self.label = label or self.directory.name
        self.path = self.directory / "notifications.json"
        self.sent = set()
        self.attempted = set()
        self.phase = "initializing"
        self.started = time.monotonic()
        self.last_inference_update = self.started
        self.required = defaultdict(set)
        self.seen = set()
        self.complete = set()
        self.timing = defaultdict(list)
        self.plan = []
        try:
            if self.path.exists():
                self.sent = set(json.loads(self.path.read_text())["sent"])
        except Exception as error:
            LOG.warning("Cannot read notification state (%s); continuing.", type(error).__name__)

    def phase_estimate(self, phase, units):
        try:
            history = json.loads((self.directory.parent / "notification-timing.json").read_text())
            previous = history[phase]
            return (duration(previous["seconds"] * units / previous["units"]) +
                    " (scaled from a previous run; provisional)")
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
            return "unavailable until comparable timing data exists"

    def remember_timing(self, phase, units):
        if units <= 0:
            return
        path = self.directory.parent / "notification-timing.json"
        try:
            try:
                history = json.loads(path.read_text())
            except (OSError, ValueError):
                history = {}
            history[phase] = {"seconds": time.monotonic() - self.started, "units": units}
            write_json(path, history)
        except Exception as error:
            LOG.warning("Cannot save notification timing (%s); continuing.", type(error).__name__)

    def emit(self, key, title, body, milestones=()):
        if key in self.sent or key in self.attempted:
            return
        self.attempted.add(key)
        if send_email(f"[Calibration | {self.label}] {title}", body):
            self.sent.update([key, *milestones])
            try:
                write_json(self.path, {"sent": sorted(self.sent)})
            except Exception as error:
                LOG.warning("Cannot save notification state (%s); continuing.", type(error).__name__)

    @contextmanager
    def watch(self):
        try:
            yield self
        except BaseException as error:
            # Preserve the original exception, including a deliberate Ctrl-C.
            self.emit(f"stopped:{time.time_ns()}", f"Stopped during {self.phase}",
                      f"Phase: {self.phase}\n{self.progress_text()}\n"
                      f"Reason: {type(error).__name__}. See local logs for details.\n"
                      f"Saved results are preserved at {self.directory}.\n"
                      "Inspect local logs before rerunning. Calibration resumes saved results after validation; "
                      "preparation without a sealed manifest requires a fresh run directory.")
            raise

    def preparing(self, config):
        self.phase = "preparing questions"
        total = sum(config["sample_counts"].values())
        self.emit("preparing", "Preparing questions",
                  f"Preparing {total} questions.\nDistractor seeds: {config['distractor_seeds']}\n"
                  f"Context budgets: {config['context_budgets']}\n"
                  f"Preparation ETA: {self.phase_estimate('preparation', total)}.\n"
                  "Next: seal inputs, then load model and start calibration unless prepare-only.")

    def prepared(self, run, prepare_only):
        report = json.loads((Path(run) / "preparation.json").read_text())
        self.remember_timing("preparation", report["questions"])
        if prepare_only:
            self.phase = "prepared"
            self.emit("prepared", "Questions ready; awaiting calibration",
                      f"Question preparation finished: {report['questions']} questions, "
                      f"{report['evaluations']} evaluations.\nElapsed: {duration(time.monotonic() - self.started)}\n"
                      f"Saved plan: {run}\nInference has not started. Resume to begin calibration.")

    def begin(self, plan, records, resumed=False):
        self.phase = "loading model and starting inference"
        self.plan = plan
        for case in plan:
            self.required[case["question_key"]].add(case["evaluation_id"])
        self.update(records)
        if len(self.seen) == len(plan):
            return
        prefix = "Resuming inference" if resumed else "Questions ready; starting inference"
        self.emit(f"start:{time.time_ns()}", prefix,
                  f"{'Resuming saved plan.' if resumed else 'Question preparation finished.'}\n"
                  "Loading model and checking GPU before scoring.\n" + self.progress_text() +
                  f"\nEstimated remaining scoring time: {self.eta()}.\nMilestones count saved inference evaluations.")
        self.last_inference_update = time.monotonic()

    def update(self, records):
        new = records.keys() - self.seen
        for eid in new:
            record = records[eid]
            qkey = record["question_key"]
            self.required[qkey].discard(eid)
            if not self.required[qkey]:
                self.complete.add(qkey)
            value = record.get("amortized_forward_and_score_seconds")
            if value is not None and value > 0:
                self.timing[record["context_budget"]].append(value)
        self.seen.update(new)

    def progress_text(self):
        return (f"Completed questions: {len(self.complete)}/{len(self.required)}\n"
                f"Saved evaluations: {len(self.seen)}/{len(self.plan)}\n"
                f"Results: {self.directory}")

    def eta(self):
        pending = [c for c in self.plan if c["evaluation_id"] not in self.seen]
        if any(not self.timing[c["context_budget"]] for c in pending):
            return "collecting timing data for remaining context lengths"
        means = {key: sum(values) / len(values) for key, values in self.timing.items()}
        return duration(sum(means[c["context_budget"]] for c in pending)) + " (scoring only; provisional)"

    def checkpoint(self, records, current=None):
        self.update(records)
        saved, total = len(self.seen), len(self.plan)
        if saved == total:
            return
        elapsed = time.monotonic()
        reported = self.sent | self.attempted
        crossed = [p for p in (25, 50, 75) if 100 * saved >= total * p
                   and f"inference:{p}" not in reported]
        if not crossed and elapsed - self.last_inference_update < INFERENCE_UPDATE_SECONDS:
            return
        subject = f"Inference progress — {saved}/{total} evaluations saved"
        body = self.progress_text() + "\n"
        if crossed:
            body += f"Inference milestones reached: {', '.join(str(p) + '%' for p in crossed)}\n"
        if current:
            body += f"Last saved work: seed={current['distractor_seed']}, context={current['context_budget']} tokens\n"
        body += f"Elapsed this invocation: {duration(elapsed - self.started)}\nEstimated remaining scoring time: {self.eta()}\n"
        milestones = [f"inference:{p}" for p in crossed]
        self.emit(milestones[-1] if milestones else f"inference-update:{saved}", subject, body, milestones)
        self.attempted.update(milestones)
        self.last_inference_update = time.monotonic()

    def finished(self, analysis_output=None, archive=None):
        title = "Inference finished"
        body = self.progress_text() + "\nAll planned inference evaluations saved and validated."
        key = "inference-finished"
        if analysis_output:
            title = "Run finished"
            key = f"run-finished:{analysis_output}:{archive}"
            body += f"\nAnalysis reports and plots: {analysis_output}"
        if archive:
            body += f"\nVerified archive and checksum sidecars: {archive}"
        self.emit(key, title, body + f"\nElapsed this invocation: {duration(time.monotonic() - self.started)}")

    def stopped_early(self):
        self.emit(f"paused:{time.time_ns()}", "Calibration stopped early",
                  self.progress_text() + "\nRequested evaluation limit reached. Saved results are preserved.\n"
                  "Resume the same run to continue after input/environment validation.")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Send one test email using TC_EMAIL_* / TC_SMTP_* settings")
    parser.add_argument("--test-email", action="store_true", required=True)
    parser.parse_args()
    if not send_email("[Calibration] Notification delivery test",
                      "Email notifications are configured. This is a delivery test; no experiment was started."):
        raise SystemExit("Email disabled or delivery failed; check configuration and logs.")
    print("Test email accepted by SMTP server.")


if __name__ == "__main__":
    main()
