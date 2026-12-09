# Security

This page says what the install scripts do on your machine, what Xenithium opens to the network by default, how to
keep it local, and how to report a vulnerability. Each claim names the file it can be checked in.

## What the install scripts do

None of them runs unless you start it. Read a script before you run it; they are short.

- **`scripts/install-deps.sh`** (Ubuntu 26.04). Runs `apt` through `sudo` unless you are root. It adds two apt sources
  when they are not configured yet, Intel's oneAPI repository and the `kobuk-team/intel-graphics` PPA. Their signing
  keys ship in `docker/keys/` and are checked by sha256 before they are installed. It pins every package from those
  two sources to the version in `docker/deps.lock` through `/etc/apt/preferences.d/xenithium-deps.pref`. A package that
  has left the PPA's index is fetched as a `.deb` and checked against the sha256 in the lock. The Ubuntu packages (cmake,
  ffmpeg, ...) come from Ubuntu's own archive and are not locked. `XEN_DEPS=latest` skips the lock and the pins.
- **`scripts/build-console.sh`**. Builds the web console and the server. It needs Node.js at build time only. With none
  found it offers to download the current Node.js 24 LTS build from `nodejs.org` into `.cache/node/`, checks it against
  nodejs.org's `SHASUMS256.txt`, and installs nothing system-wide. `--yes` answers that question for you.
- **`scripts/download-model.sh`**. Downloads the Hugging Face repository you name, with `hf`, `huggingface-cli` or a
  shallow `git clone`. It does not pin a revision or check a checksum; you get what the repository holds today.
  Checkpoints and drafters are third-party files, so download only from sources you trust.
- **`scripts/build-host.sh`, `scripts/start-server.sh`, `scripts/console.sh`, `scripts/launch.sh`**. Build and run
  from this checkout as your user.
- **Docker.** `docker compose build` runs the same `scripts/install-deps.sh` inside the image.

## What listens on the network by default

- **The model server** listens on `0.0.0.0` (`XEN_HOST`, `--host`, [docs/server-env.md](docs/server-env.md)), so any
  machine that can reach the port can use it. Without an API key (`--api-key-file`, or `XEN_API_KEYS_FILE` with
  `"require": true`) every `/v1/...` request is served. `/health`, `/version` and `/metrics` never need a key.
  Set `XEN_HOST=127.0.0.1` to keep it on this machine. Put a TLS proxy in front of it before exposing it beyond a
  network you trust; the server speaks plain HTTP.
- **The web console** listens on `0.0.0.0:8800` and asks for a sign-in token that the first start makes
  (`config/console.env`, [docs/console.md](docs/console.md)). Anyone signed in may launch and stop models and change
  settings. It refuses to listen beyond the machine when it has neither a token nor `XEN_CONSOLE_AUTH=off`. For this
  machine only, set `XEN_CONSOLE_ADDR=127.0.0.1:8800` and reach it with an SSH tunnel from elsewhere. Do not use
  `XEN_CONSOLE_AUTH=off` on a network you do not fully trust.
- **Admin routes** of the server (`/xenithium/v1/...`) answer a client on this machine and a request carrying
  `XEN_ADMIN_TOKEN`. A reverse proxy on the same machine makes every client look local, so give such a proxy its own
  access control.
- **Docker.** `compose.yaml` uses the host's network and process table and mounts your home folder. It does not mount
  the Docker socket, and `compose.docker-socket.yaml` is opt-in for `launch` and `tools` only
  (see the comments at the top of `compose.yaml`).
- **Media URLs.** The server fetches an image or video URL when a request names one. `--media-urls 0` turns that off
  and `--media-domains` limits it to a list of host names.

## Model files

A checkpoint is data the engine parses: a malformed one can crash it, and a model chooses what it writes. Treat
checkpoints, drafters and LoRA adapters like any other downloaded program input: take them from the publisher you
trust and keep them out of folders other users can write to.

## Reporting a vulnerability

Please do not open a public issue with the details. Use GitHub's private route: the **Security** tab of this
repository, then **Report a vulnerability**. Say which version (`GET /version`, or `git describe`), what you did and what
happened.
