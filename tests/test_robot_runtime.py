"""
Tests für Roboter-Server und Navel-Client ohne Roboter, Mikrofon, Groq und Internet.

Aufruf im Hauptordner:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import asyncio
import base64
import io
import os
import subprocess
import sys
import threading
import time
import types
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Testwerte vor dem Import setzen. Sie haben Vorrang vor einer lokalen .env.
os.environ.update(
    {
        "GROQ_API_KEY": "test-groq-key",
        "GROQ_BASE_URL": "http://groq.invalid/openai/v1",
        "GROQ_CHAT_MODEL": "openai/gpt-oss-120b",
        "ROBOT_API_KEY": "test-robot-key",
        "NAVEL_ACAPELA_LANGS": "de,en",
        "ENABLE_QR_URL": "false",
        "KNOWLEDGE_BUNDLE_PATH": "",
    }
)

try:
    import pyaudio  # noqa: F401
except ImportError:
    # PyAudio wird nur am Roboter und für -Simulate gebraucht.
    sys.modules["pyaudio"] = types.SimpleNamespace(paInt16=8, paALSA=8, PyAudio=object)

from robot_client import homie_navel_app as client_app  # noqa: E402
from server_runtime import app as server_app  # noqa: E402


def chat_response(content: str, status: int = 200) -> httpx.Response:
    if status != 200:
        return httpx.Response(status, text="Fehler")
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def loud_chunk() -> bytes:
    t = np.arange(client_app.CHUNK_FRAMES) / client_app.CAPTURE_RATE
    return (8000 * np.sin(2 * np.pi * 300 * t)).astype(np.int16).tobytes()


def quiet_chunk() -> bytes:
    return np.full(client_app.CHUNK_FRAMES, 20, dtype=np.int16).tobytes()


class FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.closed = False

    def read(self, _frames, exception_on_overflow=False):
        if self._chunks:
            return self._chunks.pop(0)
        time.sleep(0.005)
        return quiet_chunk()

    def stop_stream(self):
        pass

    def close(self):
        self.closed = True


class FakePyAudio:
    def __init__(self, devices=(), chunks=(), alsa_index=None):
        self.devices = [dict(d, index=i) for i, d in enumerate(devices)]
        self.chunks = chunks
        self.alsa_index = alsa_index
        self.streams = []

    def get_device_count(self):
        return len(self.devices)

    def get_device_info_by_index(self, index):
        return self.devices[index]

    def get_host_api_info_by_type(self, _api):
        if self.alsa_index is None:
            raise OSError("kein ALSA")
        return {"index": self.alsa_index}

    def open(self, **_kwargs):
        stream = FakeStream(self.chunks)
        self.streams.append(stream)
        return stream


class FakeRobot:
    def __init__(self, say_error=None):
        self.said = []
        self.expressions = []
        self.say_error = say_error

    async def say(self, text):
        if self.say_error:
            raise self.say_error
        self.said.append(text)

    def head_facial_expression(self, **kwargs):
        self.expressions.append(kwargs)


def device(name, inputs=1, host_api=0):
    return {"name": name, "maxInputChannels": inputs, "hostApi": host_api}


# =====================================================================
# SERVER
# =====================================================================


class ServerConfigTests(unittest.TestCase):
    def test_bundle_is_found_from_another_working_directory(self):
        code = (
            f"import sys; sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
            "from server_runtime.app import store; print('CHUNKS', len(store.chunks))"
        )
        env = dict(os.environ, PYTHONUTF8="1")
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(sys.executable).parent,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        self.assertIn("CHUNKS 262", result.stdout)

    def test_time_budgets_fit_into_client_timeout(self):
        total = (
            server_app.GROQ_STT_BUDGET_S
            + server_app.GROQ_TRANSLATE_BUDGET_S
            + server_app.GROQ_CHAT_BUDGET_S
            + server_app.EDGE_TTS_BUDGET_S
        )
        self.assertLess(total, client_app.REQUEST_TIMEOUT_S)

    def test_gpt_oss_gets_reasoning_reserve_but_other_models_do_not(self):
        oss = server_app._build_chat_payload("openai/gpt-oss-20b", [], 80, 0.0)
        self.assertEqual(oss["max_completion_tokens"], 80 + server_app.REASONING_TOKEN_RESERVE)
        self.assertEqual(oss["reasoning_effort"], "low")
        self.assertFalse(oss["include_reasoning"])

        other = server_app._build_chat_payload("anderes-modell", [], 80, 0.0)
        self.assertEqual(other["max_completion_tokens"], 80)
        self.assertNotIn("reasoning_effort", other)


class ServerApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server_app.app), base_url="http://homie.test"
        )

    async def asyncTearDown(self):
        await self.http.aclose()

    async def _post_text(self, key):
        return await self.http.post(
            "/api/v1/robot/converse-text", headers={"X-API-Key": key}, json={"text": ""}
        )

    async def test_health_reports_ready_and_degraded(self):
        data = (await self.http.get("/health")).json()
        self.assertEqual((data["status"], data["chunks_loaded"]), ("healthy", 262))

        with mock.patch.object(server_app, "GROQ_API_KEY", ""):
            self.assertEqual((await self.http.get("/health")).json()["status"], "degraded")
        with mock.patch.object(server_app.store, "chunks", []):
            self.assertEqual((await self.http.get("/health")).json()["status"], "degraded")

    async def test_api_key_is_required(self):
        self.assertEqual((await self._post_text("test-robot-key")).status_code, 200)
        self.assertEqual((await self._post_text("falsch")).status_code, 401)
        self.assertEqual((await self._post_text("homie-lokal-2026")).status_code, 401)

        with mock.patch.object(server_app, "ROBOT_API_KEY", ""):
            self.assertEqual((await self._post_text("")).status_code, 503)


class GroqFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def _run_chat(self, responses, **kwargs):
        used = []

        async def fake_post(_client, _path, max_attempts=3, **request):
            used.append(request["json"]["model"])
            result = responses[len(used) - 1]
            if isinstance(result, Exception):
                raise result
            return result

        with mock.patch.object(server_app, "_groq_post", fake_post):
            try:
                return await server_app.groq_chat("system", [], **kwargs), used
            except server_app.HTTPException as e:
                return e, used

    async def test_next_model_after_rate_limit_empty_answer_and_network_error(self):
        for first in (chat_response("", 429), chat_response(""), chat_response("", 404), httpx.ConnectError("weg")):
            with self.subTest(first=first):
                answer, used = await self._run_chat([first, chat_response("Antwort")])
                self.assertEqual(answer, "Antwort")
                self.assertEqual(used, ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])

    async def test_invalid_key_stops_immediately(self):
        error, used = await self._run_chat([chat_response("", 401)])
        self.assertEqual(error.status_code, 502)
        self.assertEqual(len(used), 1)

    async def test_rate_limit_on_all_models_is_reported(self):
        error, used = await self._run_chat([chat_response("", 429), chat_response("", 429)])
        self.assertEqual(error.status_code, 429)
        self.assertEqual(len(used), 2)

    async def test_hanging_model_leaves_time_for_fallback(self):
        calls = []

        async def fake_post(_client, _path, max_attempts=3, **request):
            calls.append(request["json"]["model"])
            if len(calls) == 1:
                await asyncio.sleep(30)
            return chat_response("Antwort")

        started = time.monotonic()
        with mock.patch.object(server_app, "_groq_post", fake_post):
            answer = await server_app.groq_chat("system", [], budget_s=2.0)
        self.assertEqual(answer, "Antwort")
        self.assertLess(time.monotonic() - started, 2.0)

    async def test_stt_retries_after_rate_limit(self):
        responses = [httpx.Response(429), httpx.Response(200, json={"text": "Hallo", "language": "German"})]
        with mock.patch.object(httpx.AsyncClient, "post", mock.AsyncMock(side_effect=responses)), mock.patch.object(
            server_app.asyncio, "sleep", mock.AsyncMock()
        ):
            self.assertEqual(await server_app.groq_transcribe(b"x", "a.wav"), ("Hallo", "de"))


# =====================================================================
# CLIENT
# =====================================================================


class MicrophoneTests(unittest.TestCase):
    def test_prefers_default_then_eco_then_odas(self):
        names = ["sysdefault", "odas_1", "eco_1", "default"]
        for expected in ("default", "eco_1", "odas_1"):
            with self.subTest(expected=expected):
                p = FakePyAudio([device(n) for n in names])
                self.assertEqual(client_app.find_input_device_index(p, False), names.index(expected))
                names.remove(expected)

    def test_returns_global_index_and_ignores_outputs_and_other_apis(self):
        p = FakePyAudio(
            [device("default", host_api=0), device("default", inputs=0, host_api=1), device("default", host_api=1)],
            alsa_index=1,
        )
        self.assertEqual(client_app.find_input_device_index(p, False), 2)

    def test_explicit_device_and_clear_errors(self):
        p = FakePyAudio([device("Headset"), device("USB")])
        self.assertEqual(client_app.find_input_device_index(p, False, "USB"), 1)
        self.assertEqual(client_app.find_input_device_index(p, False, "0"), 0)
        self.assertIsNone(client_app.find_input_device_index(p, True))
        with self.assertRaisesRegex(client_app.ConfigError, "Headset"):
            client_app.find_input_device_index(p, False)
        with self.assertRaises(client_app.ConfigError):
            client_app.find_input_device_index(p, False, "fehlt")

    def test_downsampling_keeps_speech_and_removes_aliasing(self):
        t = np.arange(48000) / 48000

        def level(freq):
            out = client_app.downsample_to_16k((10000 * np.sin(2 * np.pi * freq * t)).astype(np.int16))
            self.assertEqual(out.size, 16000)
            return float(np.sqrt(np.mean(out[500:-500].astype(np.float64) ** 2)))

        self.assertAlmostEqual(level(1000), 10000 / np.sqrt(2), delta=150)
        self.assertLess(level(12000), 100)  # Ohne Tiefpass würde daraus ein lauter 4-kHz-Ton.
        self.assertEqual(client_app.downsample_to_16k(np.array([], dtype=np.int16)).size, 0)

    def test_records_valid_16k_wav(self):
        p = FakePyAudio(chunks=[quiet_chunk()] * 3 + [loud_chunk()] * 10)
        with redirect_stdout(io.StringIO()):
            wav_bytes, _ = client_app.record_single_utterance_blocking(p, None, 20.0, threading.Event())
        with wave.open(io.BytesIO(wav_bytes)) as wf:
            self.assertEqual((wf.getframerate(), wf.getnchannels(), wf.getsampwidth()), (16000, 1, 2))
            self.assertGreater(wf.getnframes(), 16000)
        self.assertTrue(p.streams[0].closed)

    def test_gives_up_without_speech(self):
        p = FakePyAudio()
        wav_bytes, _ = client_app.record_single_utterance_blocking(p, None, 20.0, threading.Event(), max_wait_s=0.5)
        self.assertIsNone(wav_bytes)

    def test_connection_settings_are_required(self):
        with mock.patch.dict(os.environ, {"HOMIE_SERVER_URL": "", "ROBOT_API_KEY": ""}):
            for argv in (
                [],
                ["--server", "http://10.0.0.2:8080"],
                ["--server", "http://<LAPTOP-IP>:8080", "--api-key", "x"],
                ["--simulate"],
            ):
                with self.subTest(argv=argv), self.assertRaises(client_app.ConfigError):
                    client_app.validate_connection(client_app.parse_args(argv))

            args = client_app.parse_args(["--simulate", "--api-key", "x"])
            client_app.validate_connection(args)
            self.assertEqual(args.server, "http://127.0.0.1:8080")


class ClientBehaviourTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_stops_waiting_recording_and_closes_stream(self):
        p = FakePyAudio()
        stop_event = threading.Event()
        task = asyncio.create_task(
            client_app.run_blocking(
                stop_event, client_app.record_single_utterance_blocking, p, None, 20.0, stop_event
            )
        )
        await asyncio.sleep(0.1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)
        self.assertTrue(p.streams[0].closed)

    async def test_speech_and_playback_errors_do_not_escape(self):
        stop_event = threading.Event()
        robot = FakeRobot(say_error=TimeoutError("Acapela startet nicht"))
        with redirect_stdout(io.StringIO()):
            ok = await client_app.speak_response(
                robot, {"tts_mode": "acapela", "acapela_text": "Hallo"}, False, stop_event
            )
            self.assertFalse(ok)
            self.assertIn("neutral", robot.expressions[-1])

            audio = {"tts_mode": "audio", "audio_base64": base64.b64encode(b"mp3").decode()}
            with mock.patch.object(client_app, "play_mp3_blocking", side_effect=RuntimeError("kein Player")):
                self.assertFalse(await client_app.speak_response(robot, audio, False, stop_event))
            self.assertFalse(await client_app.speak_response(robot, {"tts_mode": "audio"}, False, stop_event))

    async def test_loop_continues_after_microphone_server_and_speech_errors(self):
        stop_event = threading.Event()
        robot = FakeRobot()
        answer = {"transcript": "Hallo", "tts_mode": "acapela", "acapela_text": "Antwort"}
        server = mock.Mock()
        server.health = mock.AsyncMock(side_effect=httpx.ConnectError("weg"))
        server.converse = mock.AsyncMock(side_effect=[httpx.ConnectError("weg"), answer, answer])
        recordings = [OSError("Mikrofon weg"), (b"a", 20.0), (b"b", 20.0), (b"c", 20.0)]

        def fake_record(*_args):
            if not recordings:
                stop_event.set()
                return None, 20.0
            result = recordings.pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        original_say = robot.say

        async def say_fails_once(text):
            robot.say = original_say
            raise RuntimeError("einmaliger Fehler")

        robot.say = say_fails_once
        with mock.patch.object(client_app, "record_single_utterance_blocking", fake_record), mock.patch.object(
            client_app, "calibrate_room_noise", return_value=20.0
        ), mock.patch.object(client_app, "AUDIO_RETRY_DELAY_S", 0), redirect_stdout(io.StringIO()) as out:
            await asyncio.wait_for(
                client_app.conversation_loop(robot, server, None, 0, False, stop_event), timeout=5.0
            )

        self.assertEqual(server.converse.await_count, 3)
        self.assertEqual(robot.said, ["Antwort"])
        for expected in ("Mikrofon-Fehler", "Server-Fehler", "Sprachausgabe fehlgeschlagen"):
            self.assertIn(expected, out.getvalue())


class EndToEndTests(unittest.IsolatedAsyncioTestCase):
    """Aufnahme -> Client -> echter Servercode (Groq/edge-tts ersetzt) -> simulierter Roboter."""

    async def _dialogue(self, transcript, language, chat_answers):
        answers = list(chat_answers)
        requests = []

        async def fake_groq(_client, path, max_attempts=3, **request):
            if path == "audio/transcriptions":
                self.assertTrue(request["files"]["file"][1].startswith(b"RIFF"))
                return httpx.Response(200, json={"text": transcript, "language": language})
            requests.append(request["json"])
            return chat_response(answers.pop(0))

        p = FakePyAudio(chunks=[loud_chunk()] * 10)
        robot = FakeRobot()
        stop_event = threading.Event()
        played = []
        transport = httpx.ASGITransport(app=server_app.app)

        with mock.patch.object(server_app, "_groq_post", fake_groq), mock.patch.object(
            server_app, "generate_edge_tts_base64", mock.AsyncMock(return_value=base64.b64encode(b"mp3").decode())
        ), mock.patch.object(client_app, "play_mp3_blocking", played.append), redirect_stdout(io.StringIO()):
            async with httpx.AsyncClient(transport=transport) as http:
                server = client_app.HomieServer(http, "http://homie.test/", "test-robot-key", f"e2e-{language}")
                wav_bytes, _ = await client_app.run_blocking(
                    stop_event, client_app.record_single_utterance_blocking, p, None, 20.0, stop_event
                )
                data = await server.converse(wav_bytes)
                await client_app.speak_response(robot, data, False, stop_event)
        return data, robot, played, requests

    async def test_german_uses_acapela(self):
        data, robot, played, _ = await self._dialogue(
            "Wo finde ich Pflegeberatung in Hildesheim?", "german", ["Gerne helfe ich."]
        )
        self.assertEqual((data["language"], data["tts_mode"], data["response_mode"]), ("de", "acapela", "rag_sources"))
        self.assertEqual(robot.said, ["<lang,de1><rspd,85>Gerne helfe ich."])
        self.assertEqual(played, [])

    async def test_turkish_recovers_from_empty_translation_and_plays_mp3(self):
        data, robot, played, requests = await self._dialogue(
            "Bakım danışmanlığını nerede bulabilirim?",
            "turkish",
            ["", "Pflegeberatung Hildesheim", "Size yardımcı olurum."],
        )
        self.assertEqual((data["language"], data["tts_mode"]), ("tr", "audio"))
        self.assertEqual(data["search_query_de"], "Pflegeberatung Hildesheim")
        self.assertEqual(data["response_mode"], "rag_sources")
        self.assertEqual(requests[1]["model"], "openai/gpt-oss-20b")
        self.assertEqual((robot.said, played), ([], [b"mp3"]))


if __name__ == "__main__":
    unittest.main()
