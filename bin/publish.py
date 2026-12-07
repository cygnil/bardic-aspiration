#!/usr/bin/env python3
"""Publish a campaign's web-facing files to a server over SSH.

Only the files the www/ viewer reads are sent: session summaries, transcripts,
graphs, recaps and the wiki. Raw session audio, speaker samples, reference
voice prints, transcription checkpoints and pipeline bookkeeping stay local.

Server details live in secrets.json under "PUBLISH" (see README.md).
"""

import argparse
import hashlib
import json
import os
import posixpath
import shlex
import shutil
import subprocess
import sys
import tempfile
from fnmatch import fnmatchcase
from pathlib import Path

from utils import CAMPAIGNS_DIR, apply_defaults, load_secrets

# Paths, relative to the campaign folder, that the www/ viewer reads. "*" matches
# within one path segment; a trailing "**" matches everything below a folder.
# Hidden files and folders are never published.
PUBLIC_PATTERNS = (
    "sessions/*/summary.md",
    "sessions/*/graphs.md",
    "sessions/*/session_info.json",
    "sessions/*/transcript.json",
    "sessions/*/transcript_annotated.json",
    "sessions/*/recap.mp3",
    "sessions/*/graphs/*.png",
    "wiki/**",
)

METHODS = ("rsync", "scp")

# Record of what was uploaded where, used by scp to find new and modified files.
STATE_FILE = ".publish_state.json"

CONFIG_EXAMPLE = """\
  "PUBLISH": {
    "default": {
      "host": "example.com",
      "user": "me",
      "identity_file": "~/.ssh/bardic_publish",
      "remote_dir": "/home/me/example.com/campaigns/{campaign}"
    }
  }"""


class PublishError(Exception):
    pass


# --- Choosing files ---------------------------------------------------------

def _match(parts: list[str], pattern_parts: list[str]) -> bool:
    for i, pat in enumerate(pattern_parts):
        if pat == "**":
            return len(parts) > i
        if i >= len(parts) or not fnmatchcase(parts[i], pat):
            return False
    return len(parts) == len(pattern_parts)


def is_public(rel_path: str) -> bool:
    parts = rel_path.split("/")
    if any(part.startswith(".") for part in parts):
        return False
    return any(_match(parts, pattern.split("/")) for pattern in PUBLIC_PATTERNS)


def collect_public_files(campaign_dir: Path) -> list[str]:
    """Return the campaign's publishable files as sorted POSIX relative paths."""
    files = []
    for root, dirs, names in os.walk(campaign_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in names:
            rel = Path(root, name).relative_to(campaign_dir).as_posix()
            if is_public(rel):
                files.append(rel)
    return sorted(files)


def rsync_filter_args() -> list[str]:
    """Translate PUBLIC_PATTERNS into rsync include/exclude rules.

    Filters (rather than an explicit file list) let --delete clean up files
    removed locally, while anything on the server outside the patterns,
    including hidden files such as .htaccess, is left alone.
    """
    rules = ["--exclude=.*"]
    for pattern in PUBLIC_PATTERNS:
        parts = pattern.split("/")
        candidates = ["/" + "/".join(parts[:i]) + "/" for i in range(1, len(parts))]
        if parts[-1] == "**":
            candidates.append("/" + "/".join(parts[:-1]) + "/***")
        else:
            candidates.append("/" + pattern)
        for rule in candidates:
            if f"--include={rule}" not in rules:
                rules.append(f"--include={rule}")
    rules.append("--exclude=*")
    return rules


# --- Configuration ----------------------------------------------------------

def load_publish_config(campaign: str, secrets: dict) -> dict:
    """Merge the "default" PUBLISH entry with the campaign's own entry."""
    entries = secrets.get("PUBLISH") or {}
    if campaign not in entries and "default" not in entries:
        raise PublishError(
            f'No server is configured for "{campaign}". Add a "PUBLISH" section '
            f"to secrets.json, for example:\n{CONFIG_EXAMPLE}"
        )
    cfg = {**entries.get("default", {}), **entries.get(campaign, {})}

    missing = [key for key in ("host", "remote_dir") if not cfg.get(key)]
    if missing:
        raise PublishError(
            f'The PUBLISH config for "{campaign}" is missing: {", ".join(missing)}'
        )

    remote_dir = str(cfg["remote_dir"]).replace("{campaign}", campaign)
    remote_dir = posixpath.normpath(remote_dir)
    if posixpath.basename(remote_dir) in ("", ".", ".."):
        raise PublishError(
            "remote_dir must name the campaign's own folder on the server, "
            f'e.g. ".../campaigns/{campaign}" (got "{cfg["remote_dir"]}")'
        )
    cfg["remote_dir"] = remote_dir

    if cfg.get("identity_file"):
        cfg["identity_file"] = os.path.expanduser(str(cfg["identity_file"]))
    return cfg


def ssh_target(cfg: dict) -> str:
    return f'{cfg["user"]}@{cfg["host"]}' if cfg.get("user") else cfg["host"]


def ssh_options(cfg: dict, port_flag: str) -> list[str]:
    """Connection flags shared by ssh, scp and sftp (the port flag differs)."""
    opts = []
    if cfg.get("port"):
        opts += [port_flag, str(cfg["port"])]
    if cfg.get("identity_file"):
        opts += ["-i", cfg["identity_file"], "-o", "IdentitiesOnly=yes"]
    return opts


# --- Upload record ----------------------------------------------------------

def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_state(campaign_dir: Path) -> dict:
    path = campaign_dir / STATE_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        print(f"⚠️ {path} is unreadable; treating every file as new.")
        return {}


def save_state(campaign_dir: Path, state: dict) -> None:
    path = campaign_dir / STATE_FILE
    tmp = path.with_name(STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def run_tool(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    sys.stdout.flush()  # keep our messages ahead of the tool's own output
    return subprocess.run(cmd, **kwargs)


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB"):
        if size < 1024:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


# --- rsync ------------------------------------------------------------------

def rsync_command(campaign_dir: Path, cfg: dict, dry_run: bool, delete: bool) -> list[str]:
    cmd = [
        "rsync", "--recursive", "--times", "--compress", "--prune-empty-dirs",
        "--perms", "--chmod=D755,F644", "--verbose", "--human-readable",
    ]
    if dry_run:
        cmd.append("--dry-run")
    if delete:
        cmd.append("--delete")
    opts = ssh_options(cfg, "-p")
    if opts:
        cmd += ["-e", shlex.join(["ssh", *opts])]
    cmd += rsync_filter_args()
    cmd += [f"{campaign_dir}/", f'{ssh_target(cfg)}:{cfg["remote_dir"]}/']
    return cmd


def publish_rsync(campaign_dir: Path, cfg: dict, files: list[str], state: dict,
                  dry_run: bool, delete: bool) -> None:
    result = run_tool(rsync_command(campaign_dir, cfg, dry_run, delete))
    if result.returncode != 0:
        raise PublishError(
            f"rsync exited with code {result.returncode}. If the server doesn't "
            "allow rsync (for example a DreamHost user without shell access), "
            'rerun with --method scp or set "method": "scp" in the PUBLISH config.'
        )
    if dry_run:
        return
    # Keep the upload record current so switching to scp later doesn't
    # re-upload everything.
    key = f'{ssh_target(cfg)}:{cfg["remote_dir"]}'
    published = {} if delete else state.get(key, {})
    published.update({rel: file_digest(campaign_dir / rel) for rel in files})
    state[key] = published
    save_state(campaign_dir, state)


# --- scp --------------------------------------------------------------------

def stage_files(campaign_dir: Path, files: list[str], stage_dir: Path) -> None:
    """Copy files into stage_dir with server-friendly permissions."""
    stage_dir.mkdir(parents=True)
    for rel in files:
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(campaign_dir / rel, dst)
        os.chmod(dst, 0o644)
    for path in [stage_dir, *stage_dir.rglob("*")]:
        if path.is_dir():
            os.chmod(path, 0o755)


def scp_upload(campaign_dir: Path, cfg: dict, files: list[str]) -> None:
    """Upload files in one scp call by staging them in a copy of the remote folder.

    "scp -r <name> host:<parent>/" merges into <parent>/<name> on the server,
    creating any missing session or wiki folders on the way.
    """
    remote_parent, remote_name = posixpath.split(cfg["remote_dir"])
    remote_parent = (remote_parent or ".").rstrip("/") + "/"
    with tempfile.TemporaryDirectory(prefix="bardic_publish_") as tmp:
        stage_files(campaign_dir, files, Path(tmp) / remote_name)
        cmd = ["scp", "-r", "-p", *ssh_options(cfg, "-P"),
               remote_name, f"{ssh_target(cfg)}:{remote_parent}"]
        # Run from the staging folder so a Windows drive letter is never
        # mistaken for a host name.
        result = run_tool(cmd, cwd=tmp)
    if result.returncode != 0:
        raise PublishError(
            f"scp exited with code {result.returncode}. Check the connection "
            f'details, and that "{remote_parent}" exists on the server.'
        )


def sftp_delete(cfg: dict, rel_paths: list[str]) -> None:
    # Commands go to sftp's stdin rather than "-b", which would disable
    # password prompts. "-rm" ignores files that are already gone.
    commands = "".join(
        f'-rm "{posixpath.join(cfg["remote_dir"], rel)}"\n' for rel in rel_paths
    )
    cmd = ["sftp", *ssh_options(cfg, "-P"), ssh_target(cfg)]
    result = run_tool(cmd, input=commands + "quit\n", text=True)
    if result.returncode != 0:
        raise PublishError(f"sftp exited with code {result.returncode} while deleting.")


def publish_scp(campaign_dir: Path, cfg: dict, files: list[str], state: dict,
                dry_run: bool, delete: bool, full: bool) -> None:
    key = f'{ssh_target(cfg)}:{cfg["remote_dir"]}'
    published = state.get(key, {})
    current = {rel: file_digest(campaign_dir / rel) for rel in files}
    changed = [rel for rel in files if full or published.get(rel) != current[rel]]
    removed = sorted(set(published) - set(current))

    if changed:
        total = sum((campaign_dir / rel).stat().st_size for rel in changed)
        print(f"📦 {len(changed)} new or modified file(s), {human_size(total)}:")
        for rel in changed:
            print(f"   {rel}")
    else:
        print("✅ No new or modified files to upload.")

    if removed:
        verb = "Would delete" if dry_run and delete else ("Deleting" if delete else "Not deleting")
        print(f"🗑️ {verb} {len(removed)} file(s) removed locally since the last publish:")
        for rel in removed:
            print(f"   {rel}")
        if not delete:
            print("   Rerun with --delete to remove them from the server.")

    if dry_run:
        return

    if changed:
        scp_upload(campaign_dir, cfg, changed)
        published.update({rel: current[rel] for rel in changed})
        state[key] = published
        save_state(campaign_dir, state)

    if removed and delete:
        sftp_delete(cfg, removed)
        for rel in removed:
            published.pop(rel, None)
        state[key] = published
        save_state(campaign_dir, state)


# --- Entry point ------------------------------------------------------------

def publish(campaign: str, method: str | None = None, dry_run: bool = False,
            delete: bool = False, full: bool = False) -> None:
    campaign_dir = CAMPAIGNS_DIR / campaign
    if not campaign_dir.is_dir():
        raise PublishError(f"Campaign folder not found: {campaign_dir}")

    cfg = load_publish_config(campaign, load_secrets())
    method = method or cfg.get("method") or "rsync"
    if method not in METHODS:
        raise PublishError(f'Unknown method "{method}"; use one of: {", ".join(METHODS)}')
    if shutil.which(method) is None:
        hint = " Use --method scp instead." if method == "rsync" else ""
        raise PublishError(f"{method} isn't installed on this machine.{hint}")
    if cfg.get("identity_file") and not os.path.isfile(cfg["identity_file"]):
        raise PublishError(f'SSH key not found: {cfg["identity_file"]}')

    files = collect_public_files(campaign_dir)
    if not files:
        raise PublishError(f"Nothing to publish yet in {campaign_dir}")

    suffix = " (dry run)" if dry_run else ""
    print(f'📤 Publishing {campaign} to {ssh_target(cfg)}:{cfg["remote_dir"]} via {method}{suffix}')
    state = load_state(campaign_dir)
    if method == "rsync":
        if full:
            print("ℹ️ --full only applies to scp; rsync always compares against the server.")
        publish_rsync(campaign_dir, cfg, files, state, dry_run, delete)
    else:
        publish_scp(campaign_dir, cfg, files, state, dry_run, delete, full)
    print("🎉 Dry run complete; nothing was changed." if dry_run else "🎉 Publish complete.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload a campaign's new and modified sessions and wiki entries to its web server.")
    parser.add_argument("campaign", help="Campaign folder name (e.g. netherdeep)")
    parser.add_argument("--method", choices=METHODS,
                        help='Transfer tool (default: "method" in the PUBLISH config, else rsync)')
    parser.add_argument("-n", "--dry-run", action="store_true",
                        help="Show what would be uploaded without changing the server")
    parser.add_argument("--delete", action="store_true",
                        help="Also remove server files that no longer exist locally (e.g. after revert_wiki.py)")
    parser.add_argument("--full", action="store_true",
                        help="scp only: upload every file, ignoring the record of earlier uploads")
    apply_defaults(parser, "publish.py")
    args = parser.parse_args()

    try:
        publish(args.campaign, args.method, args.dry_run, args.delete, args.full)
    except PublishError as e:
        print(f"❌ {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
