"""Persistent, model-independent reference recordings for named voices."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import wave


_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z", re.ASCII)
_REFERENCE = re.compile(r"ref_[0-9]{2,}\.wav\Z", re.ASCII)
_DIGEST = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)


def _validate_name(name):
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("Voice names must be 1–64 lowercase letters, numbers, hyphens, "
                         "or underscores, starting with a letter or number.")
    return name


def validate_reference(path):
    """Return a resolved path after checking all frames of a usable PCM WAV."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Missing reference: {path}")
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels() != 1 or wav.getsampwidth() != 2
                    or wav.getcomptype() != "NONE"):
                raise ValueError(f"Run prepare first: {path} must be mono 16-bit PCM WAV.")
            if wav.getframerate() <= 0:
                raise ValueError(f"Invalid reference sample rate: {path}")
            if wav.getnframes() <= 0 or wav.getnframes() < 3 * wav.getframerate():
                raise ValueError(f"Reference too short: {path}; use at least 3 seconds.")
            expected = wav.getnframes() * 2
            actual = 0
            while data := wav.readframes(65536):
                actual += len(data)
            if actual != expected:
                raise ValueError(f"Truncated reference audio: {path}")
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"Invalid reference WAV: {path}: {exc}") from exc
    return path


def _sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class VoiceLibrary:
    """Store independent WAV copies plus versioned JSON, without loading XTTS."""

    def __init__(self, root=None):
        default = Path.home() / ".voice_cloning" / "voices"
        self.root = Path(default if root is None else root).expanduser().resolve()

    def _directory(self, name):
        return self.root / _validate_name(name)

    def _require_profile_directory(self, name):
        directory = self._directory(name)
        if directory.is_symlink():
            raise ValueError(f"Voice profile '{name}' must be a real library directory.")
        if not directory.is_dir():
            raise ValueError(f"Voice profile '{name}' was not found in {self.root}.")
        return directory

    @contextmanager
    def _lock(self, name):
        """Serialize publication, snapshots, and deletion; process exit unlocks."""
        lock_path = self.root / f".{name}.lock"
        if lock_path.is_symlink():
            raise ValueError(f"Invalid voice library lock: {lock_path}")
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(lock_path, flags, 0o600)
        with os.fdopen(descriptor, "r+b") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError(f"Invalid voice library lock: {lock_path}")
            try:
                if os.name == "nt":
                    import msvcrt
                    # Windows locks a byte range; keep one byte in the lock file.
                    if not handle.read(1):
                        handle.write(b"0")
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError(f"Voice profile '{name}' is busy; try again.") from exc
            try:
                yield
            finally:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def list_names(self):
        """List named directories, including damaged profiles that can be deleted."""
        if not self.root.exists():
            return []
        if not self.root.is_dir():
            raise ValueError(f"Voice library is not a directory: {self.root}")
        return sorted(path.name for path in self.root.iterdir()
                      if _NAME.fullmatch(path.name) and path.is_dir() and not path.is_symlink())

    def save(self, name, refs):
        """Copy validated references and publish a complete profile without overwrite."""
        destination = self._directory(name)
        refs = list(refs)
        if not refs:
            raise ValueError("Provide at least one reference WAV to save a voice.")
        sources = [validate_reference(path) for path in refs]
        self.root.mkdir(parents=True, exist_ok=True)
        with self._lock(name):
            if destination.exists() or destination.is_symlink():
                raise ValueError(f"Voice profile '{name}' already exists; choose another name.")
            created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            manifest = {"schema_version": 1, "name": name, "created_at": created_at,
                        "references": []}
            with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=self.root) as staging:
                staged = Path(staging) / "profile"
                staged.mkdir(mode=0o700)
                for index, source in enumerate(sources, start=1):
                    target = staged / f"ref_{index:02d}.wav"
                    shutil.copyfile(source, target)
                    validate_reference(target)
                    manifest["references"].append({"file": target.name, "sha256": _sha256(target)})
                (staged / "manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
                )
                staged.rename(destination)
            return self.load(name)

    def _read_profile(self, name):
        directory = self._require_profile_directory(name)
        manifest_path = directory / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError(f"Voice profile '{name}' has a missing or invalid manifest.")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Voice profile '{name}' has an invalid JSON manifest.") from exc
        if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
                or manifest["schema_version"] != 1):
            raise ValueError(f"Voice profile '{name}' has an unsupported manifest version.")
        if manifest.get("name") != name:
            raise ValueError(f"Voice profile '{name}' has a mismatched manifest name.")
        try:
            created_at = datetime.fromisoformat(manifest["created_at"])
            if created_at.tzinfo is None:
                raise ValueError("Missing timezone")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Voice profile '{name}' has an invalid creation time.") from exc
        entries = manifest.get("references")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Voice profile '{name}' has no valid reference list.")
        references, digests = [], []
        filenames = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Voice profile '{name}' has an invalid reference entry.")
            filename, digest = entry.get("file"), entry.get("sha256")
            if (not isinstance(filename, str) or not _REFERENCE.fullmatch(filename)
                    or filename in filenames or not isinstance(digest, str)
                    or not _DIGEST.fullmatch(digest)):
                raise ValueError(f"Voice profile '{name}' has an invalid reference entry.")
            filenames.add(filename)
            reference = directory / filename
            if reference.is_symlink() or not reference.is_file():
                raise ValueError(f"Voice profile '{name}' has a missing or invalid reference: {filename}")
            if _sha256(reference) != digest:
                raise ValueError(f"Voice profile '{name}' has a changed reference: {filename}")
            references.append(str(validate_reference(reference)))
            digests.append(digest)
        profile = {"schema_version": 1, "name": name, "created_at": manifest["created_at"],
                   "references": references}
        return profile, digests

    def load(self, name):
        """Validate a profile and return metadata with absolute reference paths."""
        return self._read_profile(name)[0]

    def snapshot(self, name, destination_dir):
        """Copy one consistent profile into an operation's directory for safe reuse."""
        self._require_profile_directory(name)
        with self._lock(name):
            profile, digests = self._read_profile(name)
            destination = Path(destination_dir).expanduser().resolve()
            destination.mkdir(parents=True, exist_ok=True)
            copied = Path(tempfile.mkdtemp(prefix="voice-profile-", dir=destination))
            try:
                references = []
                for index, (source, digest) in enumerate(zip(profile["references"], digests), start=1):
                    target = copied / f"ref_{index:02d}.wav"
                    shutil.copyfile(source, target)
                    if _sha256(target) != digest:
                        raise ValueError(f"Voice profile '{name}' changed while copying its references.")
                    references.append(str(validate_reference(target)))
                return {**profile, "references": references}
            except Exception:
                shutil.rmtree(copied, ignore_errors=True)
                raise

    def delete(self, name):
        """Remove only this named profile, even if its manifest has been damaged."""
        directory = self._require_profile_directory(name)
        with self._lock(name):
            directory = self._require_profile_directory(name)
            with tempfile.TemporaryDirectory(prefix=f".{name}-delete-", dir=self.root) as temp:
                removed = Path(temp) / "profile"
                directory.rename(removed)
                shutil.rmtree(removed)
