"""meta.json input 'producer': the code that wrote a conversion; merge refuses shards of different producers."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dotabc.labels import convert, traj


def fake_pkg(root: Path) -> str:
    (root / "dotabc" / "labels").mkdir(parents=True)
    (root / "dotabc" / "labels" / "traj.py").write_text("")
    (root / "pyproject.toml").write_text('[project]\nname = "dotabc"\nversion = "9.8.7"\n')
    return str(root / "dotabc" / "labels" / "traj.py")


def git(root: Path, *a: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def make_shard(d: Path, producer: dict) -> Path:
    d.mkdir()
    (d / "done").write_text("ok")
    (d / "meta.json").write_text(json.dumps({
        "input": {"episodes_md5": ["x"], "vocab": "v", "producer": producer},
        "T": 301,
        "files": {},
    }))
    return d


class ProducerTest(unittest.TestCase):
    def test_env_override(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(traj, "__file__", fake_pkg(Path(td))), \
                 mock.patch.dict(os.environ, {"DOTABC_COMMIT": "0123456789abcdef0123456789abcdef01234567"}):
                self.assertEqual(traj.producer(), {
                    "name": "dotabc",
                    "commit": "0123456789abcdef0123456789abcdef01234567",
                    "version": "9.8.7",
                    "dirty": False,
                })

    @unittest.skipIf(shutil.which("git") is None, "no git")
    def test_git_checkout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env = {k: v for k, v in os.environ.items() if k != "DOTABC_COMMIT"}
            with mock.patch.dict(os.environ, env, clear=True):
                with mock.patch.object(traj, "__file__", fake_pkg(root / "repo")):
                    p = traj.producer()
                    self.assertEqual((p["commit"], p["dirty"]), ("unknown", True))
                    git(root / "repo", "init", "-q")
                    git(root / "repo", "add", ".")
                    git(root / "repo", "commit", "-qm", "x")
                    sha = git(root / "repo", "rev-parse", "HEAD")
                    self.assertEqual(traj.producer(), {"name": "dotabc", "commit": sha, "version": "9.8.7", "dirty": False})
                    (root / "repo" / "dotabc" / "labels" / "traj.py").write_text("# changed\n")
                    self.assertTrue(traj.producer()["dirty"])
                with mock.patch.object(traj, "__file__", fake_pkg(root / "repo" / "vendored")):
                    self.assertEqual(traj.producer()["commit"], "unknown")

    def test_merge_refuses_mixed_producers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = {"name": "dotabc", "commit": "a" * 40, "version": "0.1.0", "dirty": False}
            a = make_shard(root / "a", p)
            b = make_shard(root / "b", {**p, "commit": "b" * 40})
            with self.assertRaisesRegex(ValueError, "written by"):
                convert.merge(root / "out", [a, b])
            c = make_shard(root / "c", {**p, "dirty": True})
            with self.assertRaisesRegex(ValueError, "written by"):
                convert.merge(root / "out2", [a, c])


if __name__ == "__main__":
    unittest.main()
