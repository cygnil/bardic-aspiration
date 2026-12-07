import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

BIN_DIR = Path(__file__).resolve().parents[1] / "bin"


def import_publish():
    """Import bin/publish.py with a stub utils module (no OpenAI client needed)."""
    stub = types.ModuleType("utils")
    stub.CAMPAIGNS_DIR = Path(tempfile.gettempdir())
    stub.apply_defaults = lambda *args, **kwargs: None
    stub.load_secrets = lambda: {}
    sys.path.insert(0, str(BIN_DIR))
    try:
        with mock.patch.dict(sys.modules, {"utils": stub}):
            sys.modules.pop("publish", None)
            return importlib.import_module("publish")
    finally:
        sys.path.remove(str(BIN_DIR))


publish = import_publish()

PUBLIC = [
    "sessions/011/graphs.md",
    "sessions/011/graphs/analytics_graph.png",
    "sessions/011/recap.mp3",
    "sessions/011/session_info.json",
    "sessions/011/summary.md",
    "sessions/011/transcript.json",
    "sessions/011/transcript_annotated.json",
    "wiki/assets/portrait.png",
    "wiki/index.json",
    "wiki/npcs/lanos.md",
]

PRIVATE = [
    ".htaccess",
    "campaign_registry.json",
    "reference_audio/Kit.mp3",
    "sessions/011/.transcription_checkpoints/abc/00001.asr.json",
    "sessions/011/samples/SPEAKER_00.mp3",
    "sessions/011/source_audio.mp3",
    "sessions/011/summary.2.md",
    "sessions/011/wiki_changes.json",
    "wiki/.DS_Store",
]


def make_campaign(root: Path) -> Path:
    campaign_dir = root / "netherdeep"
    for rel in PUBLIC + PRIVATE:
        path = campaign_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"contents of {rel}", encoding="utf-8")
    return campaign_dir


CFG = {"host": "example.com", "user": "kit", "remote_dir": "/home/kit/site/campaigns/netherdeep"}


class FileSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.campaign_dir = make_campaign(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_viewer_files_are_published(self):
        self.assertEqual(publish.collect_public_files(self.campaign_dir), PUBLIC)

    @unittest.skipUnless(shutil.which("rsync"), "rsync not installed")
    def test_rsync_filters_select_the_same_files(self):
        result = subprocess.run(
            ["rsync", "--recursive", "--prune-empty-dirs", "--list-only",
             *publish.rsync_filter_args(), f"{self.campaign_dir}/"],
            capture_output=True, text=True, check=True,
        )
        listed = sorted(
            line.split(None, 4)[4] for line in result.stdout.splitlines()
            if line.startswith("-")
        )
        self.assertEqual(listed, PUBLIC)


class ConfigTests(unittest.TestCase):
    def test_campaign_entry_overrides_default(self):
        secrets = {"PUBLISH": {
            "default": {"host": "example.com", "user": "kit", "port": 2222,
                        "remote_dir": "/srv/campaigns/{campaign}/"},
            "netherdeep": {"user": "dm"},
        }}
        cfg = publish.load_publish_config("netherdeep", secrets)
        self.assertEqual(cfg["remote_dir"], "/srv/campaigns/netherdeep")
        self.assertEqual(publish.ssh_target(cfg), "dm@example.com")
        self.assertEqual(publish.ssh_options(cfg, "-P"), ["-P", "2222"])

    def test_missing_campaign_explains_how_to_configure(self):
        with self.assertRaisesRegex(publish.PublishError, '"PUBLISH"'):
            publish.load_publish_config("netherdeep", {})

    def test_missing_fields_are_reported(self):
        with self.assertRaisesRegex(publish.PublishError, "remote_dir"):
            publish.load_publish_config("netherdeep", {"PUBLISH": {"netherdeep": {"host": "h"}}})

    def test_remote_dir_must_name_a_folder(self):
        with self.assertRaisesRegex(publish.PublishError, "own folder"):
            publish.load_publish_config("x", {"PUBLISH": {"x": {"host": "h", "remote_dir": "/"}}})

    def test_identity_file_adds_key_options(self):
        cfg = {**CFG, "identity_file": "/keys/id"}
        self.assertEqual(publish.ssh_options(cfg, "-p"),
                         ["-i", "/keys/id", "-o", "IdentitiesOnly=yes"])


class RsyncTests(unittest.TestCase):
    def test_command_targets_remote_folder_with_ssh_options(self):
        cfg = {**CFG, "port": 2222, "identity_file": "/keys/id"}
        cmd = publish.rsync_command(Path("/data/netherdeep"), cfg, dry_run=True, delete=True)
        self.assertIn("--dry-run", cmd)
        self.assertIn("--delete", cmd)
        self.assertEqual(cmd[cmd.index("-e") + 1],
                         "ssh -p 2222 -i /keys/id -o IdentitiesOnly=yes")
        self.assertEqual(cmd[-2:], ["/data/netherdeep/",
                                    "kit@example.com:/home/kit/site/campaigns/netherdeep/"])

    def test_plain_command_has_no_ssh_override(self):
        cmd = publish.rsync_command(Path("/data/netherdeep"), CFG, dry_run=False, delete=False)
        self.assertNotIn("-e", cmd)
        self.assertNotIn("--delete", cmd)


class ScpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.campaign_dir = make_campaign(Path(self.tmp.name))
        self.files = publish.collect_public_files(self.campaign_dir)
        self.calls = []

        def fake_run(cmd, cwd=None, input=None, text=None):
            staged = []
            if cmd[0] == "scp":
                stage = Path(cwd) / cmd[-2]
                staged = sorted(p.relative_to(stage).as_posix()
                                for p in stage.rglob("*") if p.is_file())
            self.calls.append({"cmd": cmd, "staged": staged, "input": input})
            return subprocess.CompletedProcess(cmd, 0)

        patcher = mock.patch.object(publish.subprocess, "run", side_effect=fake_run)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def run_scp(self, **kwargs):
        options = {"dry_run": False, "delete": False, "full": False, **kwargs}
        state = publish.load_state(self.campaign_dir)
        self.files = publish.collect_public_files(self.campaign_dir)
        publish.publish_scp(self.campaign_dir, CFG, self.files, state, **options)

    def test_first_publish_uploads_everything_into_parent_folder(self):
        self.run_scp()
        self.assertEqual(len(self.calls), 1)
        call = self.calls[0]
        self.assertEqual(call["cmd"][-2:], ["netherdeep", "kit@example.com:/home/kit/site/campaigns/"])
        self.assertEqual(call["staged"], PUBLIC)
        state = json.loads((self.campaign_dir / ".publish_state.json").read_text())
        self.assertEqual(sorted(state["kit@example.com:/home/kit/site/campaigns/netherdeep"]), PUBLIC)

    def test_later_publish_sends_only_new_and_modified_files(self):
        self.run_scp()
        self.run_scp()
        self.assertEqual(len(self.calls), 1, "unchanged files should not trigger scp")

        (self.campaign_dir / "wiki/npcs/lanos.md").write_text("updated", encoding="utf-8")
        new_file = self.campaign_dir / "sessions/012/summary.md"
        new_file.parent.mkdir(parents=True)
        new_file.write_text("new session", encoding="utf-8")
        self.run_scp()
        self.assertEqual(self.calls[-1]["staged"], ["sessions/012/summary.md", "wiki/npcs/lanos.md"])

    def test_full_reuploads_everything(self):
        self.run_scp()
        self.run_scp(full=True)
        self.assertEqual(self.calls[-1]["staged"], PUBLIC)

    def test_dry_run_changes_nothing(self):
        self.run_scp(dry_run=True)
        self.assertEqual(self.calls, [])
        self.assertFalse((self.campaign_dir / ".publish_state.json").exists())

    def test_removed_files_are_deleted_only_with_delete(self):
        self.run_scp()
        (self.campaign_dir / "wiki/npcs/lanos.md").unlink()

        self.run_scp()
        self.assertEqual(len(self.calls), 1, "no upload or delete without --delete")

        self.run_scp(delete=True)
        self.assertEqual(self.calls[-1]["cmd"], ["sftp", "kit@example.com"])
        self.assertEqual(self.calls[-1]["input"],
                         '-rm "/home/kit/site/campaigns/netherdeep/wiki/npcs/lanos.md"\nquit\n')
        state = publish.load_state(self.campaign_dir)
        self.assertNotIn("wiki/npcs/lanos.md", state["kit@example.com:/home/kit/site/campaigns/netherdeep"])


if __name__ == "__main__":
    unittest.main()
