"""Profile CLI and inference integration using real WAVs and a fake model."""

import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import voice
from voice_library import VoiceLibrary


PROJECT = Path(__file__).resolve().parents[1]


def write_reference(path, sample=1):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(sample.to_bytes(2, "little", signed=True) * (24000 * 3))


class ProfileCliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.library_dir = self.root / "voices"
        self.reference = self.root / "recording.wav"
        write_reference(self.reference)

    def command(self, *args):
        return subprocess.run(
            [sys.executable, str(PROJECT / "voice.py"), *map(str, args)],
            cwd=PROJECT, capture_output=True, text=True, check=False,
        )

    def voices(self, *args):
        return self.command("voices", "--voices-dir", self.library_dir, *args)

    def test_cli_profile_lifecycle_survives_original_recording_removal(self):
        added = self.voices("add", "narrator", "--refs", self.reference)
        self.assertEqual(added.returncode, 0, added.stderr)
        saved = json.loads(added.stdout)
        self.assertEqual(saved["name"], "narrator")
        self.assertEqual(saved["schema_version"], 1)
        self.assertEqual(Path(saved["references"][0]).read_bytes(), self.reference.read_bytes())
        self.reference.unlink()

        listing = self.voices("list")
        self.assertEqual(listing.returncode, 0, listing.stderr)
        self.assertEqual(json.loads(listing.stdout), ["narrator"])
        shown = self.voices("show", "narrator")
        self.assertEqual(shown.returncode, 0, shown.stderr)
        self.assertEqual(json.loads(shown.stdout), saved)

        removed = self.voices("remove", "narrator")
        self.assertEqual(removed.returncode, 0, removed.stderr)
        self.assertEqual(json.loads(self.voices("list").stdout), [])
        self.assertFalse(Path(saved["references"][0]).exists())

    def test_duplicate_save_preserves_existing_profile(self):
        first = self.voices("add", "narrator", "--refs", self.reference)
        self.assertEqual(first.returncode, 0, first.stderr)
        saved = json.loads(first.stdout)
        original = Path(saved["references"][0]).read_bytes()

        duplicate = self.voices("add", "narrator", "--refs", self.reference)
        self.assertEqual(duplicate.returncode, 1)
        self.assertNotIn("Traceback", duplicate.stderr)
        self.assertEqual(Path(saved["references"][0]).read_bytes(), original)

    def test_invalid_save_fails_cleanly_without_selectable_profile(self):
        self.reference.write_bytes(b"not a WAV")
        failed = self.voices("add", "narrator", "--refs", self.reference)
        self.assertEqual(failed.returncode, 1)
        self.assertNotIn("Traceback", failed.stderr)
        self.assertEqual(json.loads(self.voices("list").stdout), [])

    def test_parser_dispatches_saved_and_uploaded_reference_sources(self):
        for source, expected_refs, expected_voice in (
            (["--voice", "narrator"], None, "narrator"),
            (["--refs", str(self.reference)], [str(self.reference)], None),
        ):
            with self.subTest(source=source), mock.patch.object(voice, "synthesize") as generate:
                with mock.patch.object(sys, "argv", [
                    "voice.py", "synthesize", *source, "--voices-dir", str(self.library_dir),
                    "--text", "Hello.",
                ]):
                    voice.main()
                generate.assert_called_once()
                args = generate.call_args.args[0]
                self.assertEqual(args.refs, expected_refs)
                self.assertEqual(args.voice, expected_voice)
                self.assertEqual(Path(args.voices_dir), self.library_dir)

    def test_parser_requires_exactly_one_reference_source(self):
        for source in ([], ["--voice", "narrator", "--refs", str(self.reference)]):
            with self.subTest(source=source), mock.patch.object(voice, "synthesize") as generate:
                with mock.patch.object(sys, "argv", [
                    "voice.py", "synthesize", *source, "--text", "Hello.",
                ]), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as failure:
                        voice.main()
                self.assertEqual(failure.exception.code, 2)
                generate.assert_not_called()


class ProfileSynthesisTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reference = self.root / "recording.wav"
        write_reference(self.reference)
        self.library_dir = self.root / "voices"
        self.library = VoiceLibrary(self.library_dir)
        self.profile = self.library.save("narrator", [self.reference])
        self.output = self.root / "result.wav"

        self.model = mock.Mock()
        self.model.to.return_value = self.model
        self.model.languages = ["en"]
        self.constructor = mock.Mock(return_value=self.model)
        numpy = types.ModuleType("numpy")
        numpy.random = types.SimpleNamespace(seed=mock.Mock())
        torch = types.ModuleType("torch")
        torch.manual_seed = mock.Mock()
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch.inference_mode = contextlib.nullcontext
        tts = types.ModuleType("TTS")
        api = types.ModuleType("TTS.api")
        api.TTS = self.constructor
        tts.api = api
        dependencies = mock.patch.dict(sys.modules, {
            "numpy": numpy, "torch": torch, "TTS": tts, "TTS.api": api,
        })
        dependencies.start()
        self.addCleanup(dependencies.stop)
        self.model.tts_to_file.side_effect = lambda **kwargs: write_reference(kwargs["file_path"])

    def args(self, **changes):
        values = dict(text="Hello.", text_file=None, refs=None, voice="narrator",
                      voices_dir=str(self.library_dir), output=str(self.output),
                      language="en", device="cpu", seed=42, chunk_chars=None, pause_ms=None)
        values.update(changes)
        return argparse.Namespace(**values)

    def test_saved_references_reach_model_as_cleaned_job_snapshots(self):
        expected_audio = self.reference.read_bytes()
        self.reference.unlink()
        references_seen = []

        def generate(**kwargs):
            paths = [Path(path) for path in kwargs["speaker_wav"]]
            self.assertEqual([path.read_bytes() for path in paths], [expected_audio])
            self.assertTrue(all(self.library_dir not in path.parents for path in paths))
            references_seen.extend(paths)
            write_reference(kwargs["file_path"])

        self.model.tts_to_file.side_effect = generate
        with contextlib.redirect_stdout(io.StringIO()):
            voice.synthesize(self.args())
        self.constructor.assert_called_once_with(voice.MODEL)
        self.assertTrue(self.output.is_file())
        self.assertTrue(references_seen)
        self.assertTrue(all(not path.exists() for path in references_seen))

    def test_missing_or_corrupted_profile_fails_before_model_loading(self):
        with self.assertRaises((ValueError, OSError)):
            voice.synthesize(self.args(voice="missing"))
        saved_reference = Path(self.profile["references"][0])
        saved_reference.write_bytes(b"corrupted recording")
        with self.assertRaises((ValueError, OSError)):
            voice.synthesize(self.args())
        self.constructor.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_profile_replacement_during_narration_cannot_change_inflight_voice(self):
        expected_audio = self.reference.read_bytes()
        chunks_seen = []

        def generate(**kwargs):
            paths = [Path(path) for path in kwargs["speaker_wav"]]
            chunks_seen.append((paths, [path.read_bytes() for path in paths]))
            if len(chunks_seen) == 1:
                self.library.delete("narrator")
                write_reference(self.reference, sample=2)
                self.library.save("narrator", [self.reference])
                # The first chunk can still read its input after library deletion.
                self.assertEqual([path.read_bytes() for path in paths], [expected_audio])
            write_reference(kwargs["file_path"])

        self.model.tts_to_file.side_effect = generate
        with contextlib.redirect_stdout(io.StringIO()):
            voice.synthesize(self.args(
                text="First paragraph.\n\nSecond paragraph.", chunk_chars=100, pause_ms=0,
            ))

        self.assertEqual(len(chunks_seen), 2)
        self.assertEqual([audio for _, audio in chunks_seen], [[expected_audio], [expected_audio]])
        self.assertEqual(chunks_seen[0][0], chunks_seen[1][0])
        self.assertTrue(all(not path.exists() for paths, _ in chunks_seen for path in paths))
        replacement = Path(self.library.load("narrator")["references"][0]).read_bytes()
        self.assertNotEqual(replacement, expected_audio)
        self.assertTrue(self.output.is_file())


if __name__ == "__main__":
    unittest.main()
