# Email notifications

The experiment CLI can send inference progress and completion emails to
recipients you choose. Notifications use Python's standard library and SMTP
over TLS.

## Running without email (default)

Email setup is entirely optional. Instructors and other users can run preparation,
calibration, analysis, and packaging without creating an email account or
providing SMTP credentials. Leave all email variables unset, or keep
`TC_EMAIL_ENABLED=0` from `.env.example`. The normal experiment commands remain
the same, and there are no SMTP connections, email warnings, or credential prompts
when email is disabled. Skip the test-email command unless opting in.

The project's ordinary Python, dataset/model, GPU, and storage setup still applies.
Any `.env` used by `scripts/runpod` can contain only the normal path settings;
none of the `TC_EMAIL_*` or `TC_SMTP_*` entries is required.

## Configure your own email notifications

Add the email settings to the ignored `.env` file on the **machine running the
experiment**. Keep the existing storage settings in that file.

1. Choose an SMTP account you can send from. For Gmail, enable 2-Step
   Verification and create an app password if your account supports it. Use
   your full Gmail address as the SMTP username. [Google's app-password instructions](https://support.google.com/accounts/answer/185833)
2. Replace the example addresses and password below with your own values.
   `TC_EMAIL_TO` accepts one address or a comma-separated list. An empty
   recipient list skips delivery.

   ```bash
   TC_EMAIL_ENABLED=1
   TC_EMAIL_TO='reader@example.org,teammate@example.org'
   TC_EMAIL_FROM='sender@example.org'
   TC_SMTP_HOST=smtp.gmail.com
   TC_SMTP_PORT=465
   TC_SMTP_SECURITY=ssl
   TC_SMTP_USERNAME='sender@example.org'
   TC_SMTP_PASSWORD='your-app-password'
   ```

   The block shows Gmail's SMTP settings. Paste a Gmail app password without
   spaces. For another provider, use its host, port, TLS mode, and credentials.
   The supported TLS modes are `ssl` (port 465 by default) and `starttls`
   (port 587 by default). A relay that allows unauthenticated sending can
   leave `TC_SMTP_USERNAME` and `TC_SMTP_PASSWORD` empty.
3. Run the delivery check from the extracted project folder.

   ```bash
   scripts/runpod -m src.notifications --test-email
   ```

   This sends one labeled test message to the configured recipients. Check
   their inboxes or spam folders to confirm receipt after the SMTP server
   accepts it.

4. Start the experiment with the commands in the [reproduction guide](../README.md).
   If running a notebook, also set `ENABLE_EMAIL = True` in its setup cell.

`scripts/runpod` automatically exports `.env`. An explicit `TC_EMAIL_ENABLED`
in the calling environment takes precedence over the file. If you launch Python
directly, export the same settings from Bash by running `set -a`, `source .env`,
and `set +a`. Keep `.env` private and configure it separately on each host.

## When emails are sent

- “Preparing questions” goes out at the start of dataset preparation with the
  question count, seeds, context budgets, and an estimate if timing history exists.
- “Questions ready. Starting inference” goes out after preparation, before model
  loading. A preparation-only run sends “Questions ready; awaiting calibration.”
- “Inference 25% complete,” “Inference 50% complete,” “Inference 75% complete,”
  and “Inference 100% complete” are based on how many planned inputs have
  completed the model forward pass. A batch can reach more than one threshold,
  and each threshold has its own email. Inference progress is entirely event-based.
- “Run complete” goes out once after requested analysis and optional archive
  verification. For an inference-only run, the 100% milestone is the last email.

An exception or Ctrl-C can send a separate stop alert with the phase, saved
progress, and log location. Standalone analysis and packaging commands send
their own phase updates.

## One completion email for the full run

Use `--analysis-output` and `--archive` with the same runner invocation:

```bash
scripts/runpod -m src.run_experiments --config config/smoke.json \
  --run-dir artifacts/runs/smoke-demo \
  --analysis-output artifacts/analyses/smoke-demo-analysis \
  --archive artifacts/backups/smoke-demo.tar.gz
```

The command runs inference, analyzes the saved records, and verifies the archive
and checksums before sending “Run complete.” After interrupted inference, use
`--resume artifacts/runs/smoke-demo` in place of `--config` and `--run-dir`.
If analysis or packaging had already created outputs, choose fresh output
paths. The same flags work with a prepared pilot or full study.

## Inference counts and resume

The saved plan determines the input total. Each planned input contributes once
as soon as its GPU forward pass completes, before answer scoring or result
saving. A question with multiple seeds or context lengths contributes one input
at a time. The startup attention check is outside the plan's inference progress.

Preparation and analysis estimates scale earlier local phase durations by
question count and by evaluation count × bootstrap resamples, respectively.
They are provisional estimates that depend on hardware, context lengths, and
storage. Without timing history, the email reports that the estimate is unavailable.

Each run stores successfully sent event IDs in `notifications.json` beside
its results. Resume uses validated records as the starting progress count and
retries any unsent milestones those records already meet. Delivery failures are
logged and the experiment continues. Each milestone has at most one delivery
attempt per invocation. SMTP acceptance and local
state saving cannot be atomic: interruption between them can cause a duplicate.
Preserve notification state when moving/resuming a run.

Analysis and packaging keep separate `<output-name>.notifications/` sidecars,
outside checksummed outputs, so they cannot overwrite calibration milestone
state. `notification-timing.json` in the corresponding parent directory keeps
optional timing history. These files contain no SMTP credentials.

The notification module works from any plan with question/evaluation IDs.
Both the validation-split pilot and the test-split full study use the same
notification calculation; see [full-study setup](FULL_STUDY.md). As with other code changes, old runs sealed under earlier
source hashes cannot resume under changed code. Use a freshly prepared run;
do not bypass provenance checks or alter old manifests.
