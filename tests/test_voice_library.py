"""Persistent voice storage checks using real PCM WAV fixtures."""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import wave

from voice_library import VoiceLibrary, validate_reference


def write_reference(path, *, rate=8000, seconds=3, channels=1, width=2):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x01" * int(rate * seconds) * channels * width)


class VoiceLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = self.root / "source.wav"
        write_reference(self.reference)
        self.library = VoiceLibrary(self.root / "library")

    def manifest_path(self, name="narrator"):
        return self.library.root / name / "manifest.json"

    def write_manifest(self, manifest, name="narrator"):
        self.manifest_path(name).write_text(json.dumps(manifest), encoding="utf-8")

    def test_reads_do_not_create_a_library(self):
        self.assertEqual(self.library.list_names(), [])
        for operation in (lambda: self.library.load("missing"),
                          lambda: self.library.delete("missing"),
                          lambda: self.library.snapshot("missing", self.root / "output")):
            with self.assertRaisesRegex(ValueError, "not found"):
                operation()
        self.assertFalse(self.library.root.exists())
        self.assertFalse((self.root / "output").exists())

    def test_save_copies_exact_audio_and_survives_source_removal_and_restart(self):
        second = self.root / "another.wav"
        write_reference(second, rate=16000)
        originals = [self.reference.read_bytes(), second.read_bytes()]
        profile = self.library.save("narrator", [self.reference, second])
        self.assertEqual(profile["name"], "narrator")
        self.assertEqual(profile["schema_version"], 1)
        self.assertTrue(profile["created_at"].endswith("+00:00"))
        self.assertEqual([Path(path).read_bytes() for path in profile["references"]], originals)
        self.reference.unlink()
        second.unlink()
        restarted = VoiceLibrary(self.library.root)
        self.assertEqual(restarted.load("narrator"), profile)
        self.assertEqual(restarted.list_names(), ["narrator"])
        manifest = json.loads(self.manifest_path().read_text())
        self.assertEqual([entry["file"] for entry in manifest["references"]],
                         ["ref_01.wav", "ref_02.wav"])
        self.assertNotIn(str(self.root), self.manifest_path().read_text())

    def test_names_are_sorted_and_damaged_profiles_remain_removable(self):
        self.library.save("zebra", [self.reference])
        (self.library.root / "broken").mkdir()
        (self.library.root / ".temporary-stage").mkdir()
        (self.library.root / "Not a profile").mkdir()
        self.assertEqual(self.library.list_names(), ["broken", "zebra"])
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.library.load("broken")
        self.library.delete("broken")
        self.assertEqual(self.library.list_names(), ["zebra"])

    def test_duplicate_save_never_changes_original(self):
        profile = self.library.save("narrator", [self.reference])
        manifest = self.manifest_path().read_bytes()
        write_reference(self.reference, rate=16000)
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.library.save("narrator", [self.reference])
        self.assertEqual(self.manifest_path().read_bytes(), manifest)
        self.assertEqual(self.library.load("narrator"), profile)

    def test_invalid_names_cannot_reach_outside_the_library(self):
        for name in ("", "../outside", "a/b", "a\\b", ".hidden", "Upper", "space name",
                     "x" * 65, "日本語", None):
            with self.subTest(name=name):
                for operation in (lambda: self.library.save(name, [self.reference]),
                                  lambda: self.library.load(name),
                                  lambda: self.library.delete(name),
                                  lambda: self.library.snapshot(name, self.root / "output")):
                    with self.assertRaisesRegex(ValueError, "Voice names"):
                        operation()
        self.assertFalse(self.library.root.exists())

    def test_invalid_references_fail_before_persistent_writes(self):
        for settings in ({"seconds": 0}, {"seconds": 2.9}, {"channels": 2}, {"width": 1}):
            with self.subTest(settings=settings):
                write_reference(self.reference, **settings)
                with self.assertRaises(ValueError):
                    self.library.save("narrator", [self.reference])
                self.assertFalse(self.library.root.exists())
        self.reference.write_bytes(b"RIFF")
        with self.assertRaisesRegex(ValueError, "Invalid reference WAV"):
            self.library.save("narrator", [self.reference])
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.library.save("narrator", [])

    def test_truncated_reference_frames_are_rejected(self):
        self.reference.write_bytes(self.reference.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            validate_reference(self.reference)
        self.assertFalse(self.library.root.exists())

    def test_nonpositive_sample_rate_is_rejected_even_for_empty_audio(self):
        for seconds in (0, 3):
            with self.subTest(seconds=seconds):
                write_reference(self.reference, seconds=seconds)
                data = bytearray(self.reference.read_bytes())
                data[24:28] = b"\0" * 4
                self.reference.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "sample rate"):
                    self.library.save("narrator", [self.reference])
                self.assertFalse(self.library.root.exists())

    def test_save_failure_leaves_no_partial_profile_and_can_retry(self):
        copyfile = shutil.copyfile
        count = 0

        def interrupted_copy(source, destination):
            nonlocal count
            count += 1
            copyfile(source, destination)
            if count == 2:
                raise OSError("simulated interrupted copy")

        with patch("voice_library.shutil.copyfile", side_effect=interrupted_copy):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.library.save("narrator", [self.reference, self.reference])
        self.assertEqual(self.library.list_names(), [])
        self.assertEqual([path.name for path in self.library.root.iterdir()], [".narrator.lock"])
        self.library.save("narrator", [self.reference])
        self.assertEqual(self.library.list_names(), ["narrator"])

    def test_concurrent_saves_publish_exactly_one_complete_profile(self):
        barrier = threading.Barrier(2)

        def save():
            barrier.wait(timeout=5)
            try:
                return self.library.save("narrator", [self.reference])
            except ValueError:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: save(), range(2)))
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertEqual(self.library.list_names(), ["narrator"])
        self.assertEqual(Path(self.library.load("narrator")["references"][0]).read_bytes(),
                         self.reference.read_bytes())

    def test_process_exit_releases_the_profile_lock(self):
        self.library.root.mkdir()
        script = (
            "import os, sys; from voice_library import VoiceLibrary; "
            "library = VoiceLibrary(sys.argv[1]); "
            "lock = library._lock('narrator'); lock.__enter__(); os._exit(0)"
        )
        subprocess.run([sys.executable, "-c", script, str(self.library.root)], check=True,
                       cwd=Path(__file__).resolve().parents[1])
        self.library.save("narrator", [self.reference])
        self.assertEqual(self.library.list_names(), ["narrator"])

    def test_malformed_manifests_fail_clearly(self):
        self.library.save("narrator", [self.reference])
        original = json.loads(self.manifest_path().read_text())
        bad = [[], {}, {**original, "schema_version": 2},
               {**original, "schema_version": True}, {**original, "name": "other"},
               {**original, "created_at": "yesterday"},
               {**original, "created_at": "2026-12-03T10:00:00"},
               {**original, "references": []}, {**original, "references": [None]}]
        for manifest in bad:
            with self.subTest(manifest=manifest):
                self.write_manifest(manifest)
                with self.assertRaisesRegex(ValueError, "Voice profile 'narrator'"):
                    self.library.load("narrator")
        self.manifest_path().write_text("{broken JSON", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "JSON manifest"):
            self.library.load("narrator")

    def test_manifest_cannot_load_paths_outside_the_profile(self):
        self.library.save("narrator", [self.reference])
        original = json.loads(self.manifest_path().read_text())
        for filename in ("../source.wav", str(self.reference), "a/ref_01.wav", "a\\ref_01.wav"):
            manifest = copy.deepcopy(original)
            manifest["references"][0]["file"] = filename
            with self.subTest(filename=filename):
                self.write_manifest(manifest)
                with self.assertRaisesRegex(ValueError, "invalid reference entry"):
                    self.library.load("narrator")
        manifest = copy.deepcopy(original)
        manifest["references"].append(manifest["references"][0])
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValueError, "invalid reference entry"):
            self.library.load("narrator")

    def test_missing_and_modified_reference_files_are_rejected(self):
        profile = self.library.save("narrator", [self.reference])
        reference = Path(profile["references"][0])
        reference.write_bytes(reference.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "changed reference"):
            self.library.load("narrator")
        reference.unlink()
        with self.assertRaisesRegex(ValueError, "missing or invalid reference"):
            self.library.load("narrator")

    def test_symlink_profile_manifest_and_reference_are_rejected(self):
        self.library.save("narrator", [self.reference])
        alias = self.library.root / "alias"
        try:
            alias.symlink_to(self.library.root / "narrator", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links are unavailable")
        for operation in (lambda: self.library.load("alias"), lambda: self.library.delete("alias")):
            with self.assertRaisesRegex(ValueError, "real library directory"):
                operation()
        self.assertEqual(self.library.list_names(), ["narrator"])
        manifest = self.manifest_path()
        outside = self.root / "manifest.json"
        manifest.rename(outside)
        manifest.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "invalid manifest"):
            self.library.load("narrator")
        manifest.unlink()
        outside.rename(manifest)
        reference = self.library.root / "narrator" / "ref_01.wav"
        reference.unlink()
        reference.symlink_to(self.reference)
        with self.assertRaisesRegex(ValueError, "invalid reference"):
            self.library.load("narrator")

    def test_delete_only_removes_selected_profile_and_does_not_follow_links(self):
        self.library.save("narrator", [self.reference])
        self.library.save("other", [self.reference])
        self.manifest_path().write_text("broken", encoding="utf-8")
        outside = self.root / "outside"
        outside.mkdir()
        marker = outside / "keep.txt"
        marker.write_text("keep", encoding="utf-8")
        try:
            (self.library.root / "narrator" / "outside").symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            pass
        self.library.delete("narrator")
        self.assertEqual(marker.read_text(), "keep")
        self.assertEqual(self.library.list_names(), ["other"])
        self.library.load("other")

    def test_snapshot_copies_are_stable_after_delete_and_readd(self):
        original = self.reference.read_bytes()
        self.library.save("narrator", [self.reference])
        operation = self.root / "operation"
        snapshot = self.library.snapshot("narrator", operation)
        self.library.delete("narrator")
        write_reference(self.reference, rate=16000)
        self.library.save("narrator", [self.reference])
        copied = Path(snapshot["references"][0])
        self.assertTrue(copied.is_relative_to(operation))
        self.assertEqual(copied.read_bytes(), original)
        self.assertNotEqual(copied.read_bytes(), Path(self.library.load("narrator")["references"][0]).read_bytes())

    def test_snapshot_holds_lock_until_all_references_are_copied(self):
        self.library.save("narrator", [self.reference, self.reference])
        copyfile = shutil.copyfile
        copying = threading.Event()
        resume = threading.Event()

        def slow_copy(source, destination):
            copying.set()
            if not resume.wait(timeout=5):
                raise RuntimeError("Test snapshot copy timed out")
            return copyfile(source, destination)

        with patch("voice_library.shutil.copyfile", side_effect=slow_copy):
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(self.library.snapshot, "narrator", self.root / "operation")
                try:
                    self.assertTrue(copying.wait(timeout=5))
                    with self.assertRaisesRegex(ValueError, "busy"):
                        VoiceLibrary(self.library.root).delete("narrator")
                finally:
                    resume.set()
                snapshot = future.result(timeout=5)
        self.assertEqual(len(snapshot["references"]), 2)
        self.library.delete("narrator")
        self.assertTrue(all(Path(path).exists() for path in snapshot["references"]))

    def test_snapshot_rolls_back_partial_copies_without_touching_other_files(self):
        self.library.save("narrator", [self.reference, self.reference])
        operation = self.root / "operation"
        operation.mkdir()
        marker = operation / "keep.txt"
        marker.write_text("keep", encoding="utf-8")
        copyfile = shutil.copyfile
        count = 0

        def interrupted_copy(source, destination):
            nonlocal count
            count += 1
            copyfile(source, destination)
            if count == 2:
                raise OSError("simulated snapshot failure")

        with patch("voice_library.shutil.copyfile", side_effect=interrupted_copy):
            with self.assertRaisesRegex(OSError, "snapshot failure"):
                self.library.snapshot("narrator", operation)
        self.assertEqual(list(operation.iterdir()), [marker])
        snapshot = self.library.snapshot("narrator", operation)
        self.assertEqual(len(snapshot["references"]), 2)

    def test_snapshot_checks_copied_bytes_against_saved_checksum(self):
        self.library.save("narrator", [self.reference])
        operation = self.root / "operation"
        copyfile = shutil.copyfile

        def altered_copy(source, destination):
            copyfile(source, destination)
            path = Path(destination)
            path.write_bytes(path.read_bytes()[:-2])

        with patch("voice_library.shutil.copyfile", side_effect=altered_copy):
            with self.assertRaisesRegex(ValueError, "changed while copying"):
                self.library.snapshot("narrator", operation)
        self.assertEqual(list(operation.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
