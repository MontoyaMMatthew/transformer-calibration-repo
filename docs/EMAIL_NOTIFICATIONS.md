# Email notifications

The experiment CLI can send phase updates to `montoyam.matthew@gmail.com`.
Notifications use Python's standard library and SMTP over TLS. No additional
Python dependency is needed. The recipient can be overridden with `TC_EMAIL_TO`.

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

## Optional Gmail setup

Only if opting into email, add the email settings from `.env.example` to the
ignored `.env` file on the **machine running the experiment**. This checkout's `.env` has Gmail
settings prepared, with delivery disabled and the password empty.

1. Enable Google 2-Step Verification and create an app password:
   [Google's app-password instructions](https://support.google.com/accounts/answer/185833).
   App passwords may be unavailable for some account configurations.
2. Set `TC_SMTP_PASSWORD` in `.env` to that app password (without the display
   spaces), and set `TC_EMAIL_ENABLED=1`. Use an app password, rather than your
   normal Google account password. If sending from another Gmail account,
   change both `TC_EMAIL_FROM` and `TC_SMTP_USERNAME` to that address.
3. Run the delivery check from the repository root:

   ```bash
   scripts/runpod -m src.notifications --test-email
   ```

   This sends one clearly labeled test email and starts no experiment. Success
   means the SMTP server accepted it; check your inbox/spam folder to confirm
   receipt. The command exits unsuccessfully if disabled or delivery fails.

`scripts/runpod` automatically exports `.env`. For another Python launcher,
export the same variables first (`set -a; source .env; set +a`). Configure the
ignored environment separately on RunPod/Azure; Git does not transfer it.
Keep `.env` private and outside research bundles.

Gmail defaults are `smtp.gmail.com`, port `465`, and `TC_SMTP_SECURITY=ssl`.
Other SMTP providers can use `ssl` or `starttls` (default port `587`).
`TC_SMTP_HOST` and `TC_EMAIL_FROM` are required when enabled. Authentication
uses `TC_SMTP_USERNAME` and `TC_SMTP_PASSWORD` when a username is supplied.
`TC_EMAIL_ENABLED=0` disables sending. Credentials never enter scientific
configuration, saved source snapshots, notification state, or email bodies.

## When emails are sent

- Starting question preparation: requested question count, seeds, context
  budgets, estimated duration if earlier preparation timings exist, and next phase.
- Completing preparation: one combined “questions ready; starting calibration”
  message. With `--prepare-only`, the message instead says inference has not
  started and a separate resume command is needed.
- Starting/resuming calibration: saved progress and model-loading/GPU-check phase.
  An already completed resume sends no start message.
- Reaching 25%, 50%, 75%, and 100% of questions: saved evaluation count,
  completed question count, current seed/context, elapsed invocation time, and
  estimated remaining scoring time. At 100%, the email says calibration
  finished and is ready for the separately invoked analysis command.
- Reaching an explicit `--max-new-records` limit: saved progress and resume guidance.
- Starting and completing separately invoked analysis or packaging: phase and
  output locations. These commands are not launched automatically.
- An exception or Ctrl-C during an observed phase: phase, known progress,
  error class, saved result location, and recovery guidance. Consult the local
  traceback/log for the error details. This process cannot send after SIGKILL,
  power loss, or loss of the host; external host monitoring is separate.

No email is sent for each individual question, seed, context change, or retry.
A normal combined preparation/calibration invocation sends six messages:
preparation start, calibration start, and four milestones. Batches that cross
multiple milestones send a single email listing all crossed thresholds.
Preparation-only and a later resume add a separate transition message.

## Dynamic progress, estimates, and resume

All calibration counts come from the actual saved plan. There are no fixed
question totals, evaluation totals, seed values, or context lengths in the
notification calculation. A question counts only when every evaluation ID
planned for it has a validated result saved to disk. Milestone thresholds are
`ceil(total_questions * percent / 100)`. A tiny run can cross several thresholds
at once. Existing context-length batching is preserved, so completed-question
milestones can be concentrated late in a run.

Preparation and analysis estimates scale earlier local phase durations by
question count and by evaluation count × bootstrap resamples, respectively.
They are rough, provisional estimates; hardware, context lengths, and storage
can change the actual duration. Without history, emails explicitly say an
estimate is unavailable. Calibration estimates use mean measured scoring time
per context length (including saved results on resume), and remain unavailable
until every remaining length has timing observations. They exclude future
loading, disk, and notification overhead. No timing is invented from the
illustrative sample emails.

Each run stores successfully sent event IDs in `notifications.json` beside
its results. Resume reconstructs question completion from validated records
and avoids repeating successful milestones. Missing thresholds are combined
at the next checkpoint. Delivery failures are logged, do not interrupt the
experiment, and are attempted at most once per threshold in an invocation;
unsent thresholds can be retried on the next resume. SMTP acceptance and local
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
