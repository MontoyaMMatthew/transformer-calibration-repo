# RunPod migration quick setup

These are owner-specific migration notes for moving to a new pod with the
same network volume. For the study ZIP, use the [reproduction guide](../README.md).

## 1. On your Mac, update the SSH alias

Open RunPod → **Connect** and copy the IP address and port from **SSH over TCP**. Open your SSH config:

```bash
nano ~/.ssh/config
```

In the existing `Host runpod` block, replace `HostName` and `Port`. Keep your other settings.

```sshconfig
Host runpod
    HostName NEW_POD_IP
    User root
    Port NEW_POD_PORT
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

In nano, press **Ctrl+O**, **Enter**, then **Ctrl+X**. Connect from your Mac:

```bash
ssh runpod
```

## 2. On the pod, paste this entire block

```bash
sh /workspace/restore-tools.sh &&
  . /workspace/codex-env.sh &&
  hash -r &&
  cd /workspace/transformer-calibration-repo &&
  codex --version &&
  claude --version &&
  git ls-remote --exit-code origin HEAD
```

You should see both CLI versions and a Git commit hash followed by `HEAD`. Start either CLI from the project folder with `codex` or `claude`.

If a VS Code remote terminal was already open when you ran setup, run `. /workspace/codex-env.sh` in that terminal too.

## Only when needed

If Claude asks you to sign in, run `claude auth login` on the pod and follow the browser prompts.

To update both CLIs from the pod:

```bash
. /workspace/codex-env.sh &&
  sh /workspace/update-codex.sh &&
  claude update
```

The Codex update script handles the RunPod volume’s archive ownership restrictions.
