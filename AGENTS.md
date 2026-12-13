# Notes for AI coding agents

This repository is public. Follow these rules for every change:

- **Never commit secrets.** That includes tokens, API keys, passwords, private keys,
  `gh`/Hugging Face credentials, and the contents of `~/.config`, `.env` or
  `hosts.yml`. Read secrets from the environment at runtime instead.
- **Never bypass the hooks.** Do not use `git commit --no-verify`, `-n`,
  `SKIP=gitleaks`, or edit or delete `.git/hooks/*`.
  - If gitleaks blocks a commit, remove the secret from the staged change and
    stop to tell the user. Do not weaken `.gitleaks.toml` to make the commit pass.
- **Setup:** `./install-deps.sh dev` installs the hooks. Check with
  `./install-deps.sh status`.
- **Servers bind to 127.0.0.1 only.**
