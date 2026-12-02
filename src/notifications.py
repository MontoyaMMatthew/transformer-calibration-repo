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


def email_enabled():
    return os.environ.get("TC_EMAIL_ENABLED", "0").lower() in {"1", "true", "yes"}


def duration(seconds):
    return f"about {max(1, math.ceil(seconds / 60))} minutes"


def send_email(subject, body):
    """Return False if disabled or unsuccessful. Never expose SMTP error text/secrets."""
    if not email_enabled():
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
        self.required = defaultdict(set)
        self.complete = set()
        self.saved = set()
        self.inferred = set()
        self.total = 0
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

    def emit(self, key, title, body):
        if key in self.sent or key in self.attempted:
            return
        self.attempted.add(key)
        if send_email(f"[Calibration | {self.label}] {title}", body):
            self.sent.add(key)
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
        self.total = len(plan)
        for case in plan:
            self.required[case["question_key"]].add(case["evaluation_id"])
        for record in records.values():
            self.record_saved(record)
        if resumed:
            self.forward_completed(())  # Recover missed milestones from validated results.
        else:
            self.emit("inference-start", "Questions ready. Starting inference",
                      f"All {len(self.required):,} questions are ready.\n"
                      f"The run has {self.total:,} planned model inputs. The model is loading.\n"
                      f"Saved plan: {self.directory}")

    def record_saved(self, record):
        eid, question = record["evaluation_id"], record["question_key"]
        self.saved.add(eid)
        self.inferred.add(eid)
        self.required[question].discard(eid)
        if not self.required[question]:
            self.complete.add(question)

    def progress_text(self):
        return (f"Completed questions: {len(self.complete)}/{len(self.required)}\n"
                f"Saved evaluations: {len(self.saved)}/{self.total}\n"
                f"Results: {self.directory}")

    def forward_completed(self, cases):
        self.inferred.update(case["evaluation_id"] for case in cases)
        processed = len(self.inferred)
        for percent in (25, 50, 75, 100):
            if self.total and 100 * processed >= percent * self.total:
                body = f"The model has processed {processed:,} of {self.total:,} inputs."
                if percent == 100 and len(self.saved) < self.total:
                    body += "\nFinal scoring and result saving are still in progress."
                self.emit(f"inference:{percent}", f"Inference {percent}% complete", body)

    def finished(self, analysis_output, archive):
        body = f"Evaluation is complete.\nAnalysis reports and plots: {analysis_output}"
        if archive:
            body += f"\nVerified archive and checksum sidecars: {archive}"
        self.emit("run-finished", "Run complete", body)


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
