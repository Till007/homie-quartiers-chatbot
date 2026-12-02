#!/usr/bin/env python3
"""
robot_client/homie_navel_app.py
Voice-Client für den Navel-Roboter (und lokalen Windows-Test via --simulate).
Zeigt im Konsolenfenster live an, was verstanden wurde, welcher Modus greift und was HOMIE antwortet.

    --check         Selbsttest: Server, Groq, Mikrofon, Sprechen, Mimik und MP3-Ausgabe
    --list-devices  Verfügbare Mikrofone anzeigen
    --simulate      Laptop-Test ohne Navel-Hardware
"""

import argparse
import asyncio
import base64
import inspect
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pyaudio

# Mikrofone laut Navel-Doku (https://doc.navelrobotics.com/microphones.html):
# "default" führt zu "eco_1" (48 kHz, int16, Mono, mit Echounterdrückung). "odas_1" ist für
# Anwendungen nicht mehr verfügbar und bleibt nur als Rückfall für ältere Firmware erhalten.
NAVEL_DEVICE_NAMES = ("default", "eco_1", "odas_1")
CAPTURE_RATE = 48000
UPLOAD_RATE = 16000  # 48000 / 3 = exakt 16 kHz -> 3x kleinerer & schnellerer Upload
DOWNSAMPLE_FACTOR = CAPTURE_RATE // UPLOAD_RATE
CHUNK_MS = 100
CHUNK_FRAMES = int(CAPTURE_RATE * CHUNK_MS / 1000)

# VAD-Schwellenwerte (Spracherkennung & Stille-Erkennung)
SILENCE_DURATION_S = 1.2
MIN_SPEECH_S = 0.5
MAX_RECORD_S = 14.0
ENERGY_MULTIPLIER = 2.6
MIN_RMS_THRESHOLD = 350.0

# Muss über der Summe der Zeitbudgets in server_runtime/app.py liegen.
REQUEST_TIMEOUT_S = 60.0
AUDIO_RETRY_DELAY_S = 2.0
PLAYBACK_TIMEOUT_S = 120.0


class ConfigError(Exception):
    """Fehlende oder ungültige Einstellung, die vor dem Start behoben werden muss."""


async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


async def run_blocking(stop_event: threading.Event, func: Callable[..., Any], *args: Any) -> Any:
    """
    Führt eine blockierende Audiofunktion im Thread aus. Beim Abbruch (Strg+C) wird sie über
    stop_event beendet und erst danach weitergemacht. Sonst hängt das Programm, oder PyAudio
    wird geschlossen, während der Thread noch liest.
    """
    task = asyncio.ensure_future(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        stop_event.set()
        await asyncio.wait({task})
        if not task.cancelled():
            task.exception()  # Als abgeholt markieren, der Abbruch hat Vorrang.
        raise


# =====================================================================
# MIKROFON & AUFNAHME
# =====================================================================


def list_input_devices(p: Any) -> List[Dict[str, Any]]:
    devices = [p.get_device_info_by_index(i) for i in range(p.get_device_count())]
    return [d for d in devices if int(d.get("maxInputChannels", 0)) > 0]


def format_input_devices(p: Any) -> str:
    lines = [f"  [{d['index']}] {d['name']}" for d in list_input_devices(p)]
    return "\n".join(lines) or "  (keine Mikrofone gefunden)"


def find_input_device_index(p: Any, simulate: bool, requested: Optional[str] = None) -> Optional[int]:
    """Liefert den globalen PyAudio-Index. None bedeutet Standard-Mikrofon (nur mit --simulate)."""
    devices = list_input_devices(p)

    if requested:
        for dev in devices:
            if requested == str(dev["index"]) or requested == str(dev["name"]):
                return int(dev["index"])
        raise ConfigError(f"Mikrofon '{requested}' nicht gefunden. Verfügbar:\n{format_input_devices(p)}")

    if simulate:
        return None

    try:
        alsa_index = p.get_host_api_info_by_type(pyaudio.paALSA)["index"]
        devices = [d for d in devices if d.get("hostApi") == alsa_index]
    except (OSError, KeyError):
        pass  # Kein ALSA gefunden: in allen Geräten suchen.

    for wanted in NAVEL_DEVICE_NAMES:
        for dev in devices:
            if str(dev["name"]) == wanted:
                return int(dev["index"])

    raise ConfigError(
        f"Kein Navel-Mikrofon gefunden (gesucht: {', '.join(NAVEL_DEVICE_NAMES)}). "
        f"Mit --input-device NAME oder INDEX auswählen. Verfügbar:\n{format_input_devices(p)}"
    )


def _open_input_stream(p: Any, device_index: Optional[int]) -> Any:
    return p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=CAPTURE_RATE,
        input=True,
        input_device_index=device_index,
        frames_per_buffer=CHUNK_FRAMES,
    )


def _read_chunk(stream: Any) -> Tuple[bytes, float]:
    raw = stream.read(CHUNK_FRAMES, exception_on_overflow=False)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
    return raw, rms


def _build_lowpass(taps: int = 63, cutoff_hz: float = 7200.0) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    kernel = np.sinc(2 * cutoff_hz / CAPTURE_RATE * n) * np.hamming(taps)
    return kernel / kernel.sum()


_LOWPASS = _build_lowpass()


def downsample_to_16k(pcm_48k: np.ndarray) -> np.ndarray:
    """48 -> 16 kHz mit Tiefpass, damit hohe Frequenzen die Spracherkennung nicht stören."""
    if pcm_48k.size == 0:
        return pcm_48k.astype(np.int16)
    padded = np.pad(pcm_48k.astype(np.float64), len(_LOWPASS) // 2, mode="edge")
    filtered = np.convolve(padded, _LOWPASS, mode="valid")[::DOWNSAMPLE_FACTOR]
    return np.clip(np.round(filtered), -32768, 32767).astype(np.int16)


def encode_wav(frames: List[bytes]) -> bytes:
    pcm_16k = downsample_to_16k(np.frombuffer(b"".join(frames), dtype=np.int16))
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(UPLOAD_RATE)
        wf.writeframes(pcm_16k.tobytes())
    return wav_io.getvalue()


def calibrate_room_noise(p: Any, device_index: Optional[int], stop_event: threading.Event) -> float:
    stream = _open_input_stream(p, device_index)
    rms_values: List[float] = []
    try:
        for _ in range(10):
            if stop_event.is_set():
                break
            rms_values.append(_read_chunk(stream)[1])
    finally:
        stream.stop_stream()
        stream.close()
    return float(np.median(rms_values)) if rms_values else 150.0


def record_single_utterance_blocking(
    p: Any,
    device_index: Optional[int],
    base_noise_rms: float,
    stop_event: threading.Event,
    max_wait_s: Optional[float] = None,
) -> Tuple[Optional[bytes], float]:
    """Nimmt eine Äußerung auf. Liefert None bei Stoppsignal oder ohne Sprache innerhalb von max_wait_s."""
    stream = _open_input_stream(p, device_index)
    threshold = max(MIN_RMS_THRESHOLD, base_noise_rms * ENERGY_MULTIPLIER)
    pre_buffer: List[bytes] = []
    recorded_frames: List[bytes] = []
    speaking = False
    silence_chunks = 0
    speech_chunks = 0
    waited_chunks = 0
    max_chunks = int(MAX_RECORD_S * 1000 / CHUNK_MS)
    silence_limit = int(SILENCE_DURATION_S * 1000 / CHUNK_MS)
    min_speech_chunks = int(MIN_SPEECH_S * 1000 / CHUNK_MS)
    wait_limit = None if max_wait_s is None else int(max_wait_s * 1000 / CHUNK_MS)

    try:
        while True:
            if stop_event.is_set():
                return None, base_noise_rms
            raw, rms = _read_chunk(stream)

            if not speaking:
                waited_chunks += 1
                if wait_limit is not None and waited_chunks > wait_limit:
                    return None, base_noise_rms

                pre_buffer.append(raw)
                if len(pre_buffer) > 3:
                    pre_buffer.pop(0)

                if rms > threshold:
                    speaking = True
                    recorded_frames.extend(pre_buffer)
                    pre_buffer.clear()
                    speech_chunks = 1
                    silence_chunks = 0
                    print(f"\n🎤 Sprache erkannt (RMS={rms:.0f}) – nehme auf...", flush=True)
                else:
                    base_noise_rms = 0.96 * base_noise_rms + 0.04 * rms
                    threshold = max(MIN_RMS_THRESHOLD, base_noise_rms * ENERGY_MULTIPLIER)
            else:
                recorded_frames.append(raw)
                if rms > threshold * 0.75:
                    speech_chunks += 1
                    silence_chunks = 0
                else:
                    silence_chunks += 1

                if silence_chunks >= silence_limit or len(recorded_frames) >= max_chunks:
                    if speech_chunks >= min_speech_chunks:
                        break
                    speaking = False
                    recorded_frames.clear()
                    speech_chunks = 0
                    silence_chunks = 0
    finally:
        stream.stop_stream()
        stream.close()

    return encode_wav(recorded_frames), base_noise_rms


# =====================================================================
# SPRACHAUSGABE & MIMIK
# =====================================================================


def find_mp3_player() -> Optional[List[str]]:
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error"]
    if sys.platform != "win32" and shutil.which("mpg123"):
        return ["mpg123", "-q"]
    return None


def mp3_playback_available() -> bool:
    # Unter Windows gibt es zusätzlich den eingebauten MediaPlayer.
    return sys.platform == "win32" or find_mp3_player() is not None


def play_mp3_blocking(mp3_bytes: bytes) -> None:
    """Spielt MP3-Daten ab und löst bei jedem Fehler eine Exception aus."""
    player = find_mp3_player()
    if player is None and sys.platform != "win32":
        raise RuntimeError("Weder ffplay noch mpg123 gefunden (auf Navel z. B. ffmpeg installieren).")

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        tf.write(mp3_bytes)
        tmp_path = Path(tf.name)

    try:
        if player is not None:
            cmd = player + [str(tmp_path)]
        else:
            safe_path = str(tmp_path.resolve()).replace("'", "''")
            ps_cmd = (
                "Add-Type -AssemblyName presentationCore; "
                "$p = New-Object System.Windows.Media.MediaPlayer; "
                f"$p.Open([Uri]'{safe_path}'); $p.Play(); "
                "Start-Sleep -Milliseconds 600; "
                "while (-not $p.NaturalDuration.HasTimeSpan) { Start-Sleep -Milliseconds 100 }; "
                "$sec = [math]::Ceiling($p.NaturalDuration.TimeSpan.TotalSeconds); "
                "Start-Sleep -Seconds $sec; $p.Close();"
            )
            cmd = ["powershell", "-NoProfile", "-Command", ps_cmd]
        subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, timeout=PLAYBACK_TIMEOUT_S)
    finally:
        tmp_path.unlink(missing_ok=True)


async def set_robot_expression(robot: Any, emotion: str, simulate: bool) -> bool:
    if simulate or robot is None:
        return True
    try:
        if emotion == "happy":
            await _maybe_await(robot.head_facial_expression(smile=0.55, happy=0.3))
        elif emotion == "sad":
            await _maybe_await(robot.head_facial_expression(sad=0.45, neutral=0.2))
        elif emotion == "thinking":
            await _maybe_await(robot.head_facial_expression(neutral=0.6, surprise=0.15))
        else:
            await _maybe_await(robot.head_facial_expression(neutral=0.7, smile=0.15))
        return True
    except Exception as e:
        print(f"[Warnung Mimik]: {type(e).__name__}: {e}", flush=True)
        return False


async def speak_response(
    robot: Any, data: Dict[str, Any], simulate: bool, stop_event: threading.Event
) -> bool:
    """Gibt die Antwort aus. Ein Fehler wird gemeldet, beendet den Client aber nicht."""
    tts_mode = data.get("tts_mode", "acapela")
    emotion = data.get("emotion", "happy")
    answer_text = data.get("answer_text", "")
    qr_url = data.get("short_qr_url")
    spoken = False

    await set_robot_expression(robot, emotion, simulate)

    if qr_url:
        if simulate or robot is None:
            print(f"📱 [Augen-QR-Code]: {qr_url}", flush=True)
        else:
            try:
                await _maybe_await(robot.head_qr_code(qr_url, duration_s=20))
            except Exception as e:
                print(f"[Warnung QR-Code]: {type(e).__name__}: {e}", flush=True)

    try:
        if tts_mode == "acapela" and data.get("acapela_text"):
            if simulate or robot is None:
                print(f"🗣️ [Acapela + Lip-Sync ({data.get('language')}) | Mimik={emotion}]", flush=True)
            else:
                await _maybe_await(robot.say(data["acapela_text"]))
            spoken = True
        elif data.get("audio_base64"):
            print(f"🔊 [Server-Audio ({data.get('language')}) | Mimik={emotion}] Spiele ab...", flush=True)
            mp3_bytes = base64.b64decode(data["audio_base64"])
            await run_blocking(stop_event, play_mp3_blocking, mp3_bytes)
            spoken = True
        else:
            print(f"❌ Kein Audio vom Server erhalten. Antwort nur als Text: {answer_text}", flush=True)
    except Exception as e:
        print(f"❌ Sprachausgabe fehlgeschlagen ({type(e).__name__}: {e}). Text: {answer_text}", flush=True)

    await set_robot_expression(robot, "neutral", simulate)
    return spoken


# =====================================================================
# SERVER-ANBINDUNG
# =====================================================================


def describe_http_error(e: Exception) -> str:
    if isinstance(e, httpx.HTTPStatusError):
        try:
            detail = e.response.json().get("detail", "")
        except Exception:
            detail = e.response.text[:200]
        return f"HTTP {e.response.status_code}: {detail}"
    return f"{type(e).__name__}: {e}"


class HomieServer:
    """Dünne Hülle um die vorhandenen Endpunkte des HOMIE-Servers."""

    def __init__(self, client: httpx.AsyncClient, server_url: str, api_key: str, session_id: str):
        self._client = client
        self._base = server_url.rstrip("/")
        self._headers = {"X-API-Key": api_key}
        self._session_id = session_id

    async def health(self) -> Dict[str, Any]:
        resp = await self._client.get(f"{self._base}/health", timeout=10.0)
        resp.raise_for_status()
        return resp.json()

    async def converse(self, wav_bytes: bytes) -> Dict[str, Any]:
        resp = await self._client.post(
            f"{self._base}/api/v1/robot/converse",
            headers=self._headers,
            files={"audio_file": ("navel.wav", wav_bytes, "audio/wav")},
            data={"session_id": self._session_id},
        )
        resp.raise_for_status()
        return resp.json()

    async def converse_text(self, text: str, language: str) -> Dict[str, Any]:
        resp = await self._client.post(
            f"{self._base}/api/v1/robot/converse-text",
            headers=self._headers,
            json={"text": text, "session_id": self._session_id, "language_override": language},
        )
        resp.raise_for_status()
        return resp.json()


# =====================================================================
# DIALOGSCHLEIFE
# =====================================================================


def print_turn(data: Dict[str, Any], roundtrip_ms: int) -> None:
    transcript = str(data.get("transcript") or "").strip()
    search_de = str(data.get("search_query_de", ""))
    print("=" * 68, flush=True)
    print(f"🗣️ DU HAST GESAGT ({str(data.get('language', '?')).upper()}):  \"{transcript}\"", flush=True)
    if search_de and search_de != transcript:
        print(f"🔍 DEUTSCHE SUCHE:          \"{search_de}\"", flush=True)
    print(
        f"🧠 VERARBEITUNG:            Modus={data.get('response_mode', '?')} | "
        f"Quellen-Score={float(data.get('best_score', 0.0)):.2f} | {roundtrip_ms} ms",
        flush=True,
    )
    print(f"🤖 HOMIE ANTWORTET:         \"{data.get('answer_text', '')}\"", flush=True)
    print("=" * 68, flush=True)


async def conversation_loop(
    robot: Any,
    server: HomieServer,
    p: Any,
    device_index: Optional[int],
    simulate: bool,
    stop_event: threading.Event,
) -> None:
    try:
        health = await server.health()
        print(f"🔗 Server erreichbar: {health.get('status')} ({health.get('chunks_loaded')} Textabschnitte)", flush=True)
    except Exception as e:
        print(f"⚠️ Server noch nicht erreichbar ({describe_http_error(e)}). Ich höre trotzdem zu.", flush=True)

    if not mp3_playback_available():
        print(
            "⚠️ Weder ffplay noch mpg123 gefunden: Antworten als MP3 (z. B. TR/AR/UK/RU) bleiben stumm.",
            flush=True,
        )

    noise_rms: Optional[float] = None
    print("🚀 HOMIE Voice-Loop aktiv. Strg+C zum Beenden.\n", flush=True)
    await set_robot_expression(robot, "neutral", simulate)

    while not stop_event.is_set():
        try:
            if noise_rms is None:
                noise_rms = await run_blocking(stop_event, calibrate_room_noise, p, device_index, stop_event)
                print(f"🔧 Raumgeräusch kalibriert (Basis-RMS={noise_rms:.0f}). Bereit – sprich einfach los!", flush=True)
            wav_bytes, noise_rms = await run_blocking(
                stop_event, record_single_utterance_blocking, p, device_index, noise_rms, stop_event
            )
        except Exception as e:
            print(f"❌ Mikrofon-Fehler ({type(e).__name__}: {e}). Neuer Versuch gleich...", flush=True)
            await asyncio.sleep(AUDIO_RETRY_DELAY_S)
            continue
        if wav_bytes is None:
            continue

        print("⏳ Sende Aufnahme zur Verarbeitung an den Server...", flush=True)
        await set_robot_expression(robot, "thinking", simulate)
        t0 = time.perf_counter()
        try:
            data = await server.converse(wav_bytes)
        except Exception as e:
            print(f"❌ Server-Fehler: {describe_http_error(e)}", flush=True)
            await set_robot_expression(robot, "neutral", simulate)
            continue

        if not str(data.get("transcript") or "").strip():
            print("ℹ️ Keine verständliche Sprache erkannt – lausche weiter.", flush=True)
            await set_robot_expression(robot, "neutral", simulate)
            continue

        print_turn(data, round((time.perf_counter() - t0) * 1000))
        await speak_response(robot, data, simulate, stop_event)
        await asyncio.sleep(0.4)


# =====================================================================
# SELBSTTEST (--check)
# =====================================================================


class CheckReport:
    def __init__(self) -> None:
        self.results: List[Tuple[str, str]] = []

    def add(self, status: str, name: str, detail: str = "") -> None:
        self.results.append((status, name))
        print(f"[{status}] {name}" + (f": {detail}" if detail else ""), flush=True)

    @property
    def failed(self) -> bool:
        return any(status == "FEHLER" for status, _ in self.results)

    def print_summary(self) -> None:
        print("\n" + "=" * 68, flush=True)
        for status, name in self.results:
            print(f"  {status:<12} {name}", flush=True)
        print("=" * 68, flush=True)
        if any(status == "PRÜFEN" for status, _ in self.results):
            print("PRÜFEN = technisch ausgeführt. Ob es zu hören oder zu sehen war, bestätigt ihr.", flush=True)
        print("Ergebnis: " + ("FEHLER gefunden" if self.failed else "keine technischen Fehler"), flush=True)


async def check_server(server: HomieServer, report: CheckReport) -> Dict[str, Any]:
    health: Dict[str, Any] = {}
    try:
        health = await server.health()
        ok = health.get("status") == "healthy" and int(health.get("chunks_loaded", 0)) > 0
        detail = (
            f"{health.get('chunks_loaded')} Textabschnitte, Groq-Key gesetzt: {health.get('groq_key_set')}, "
            f"API-Key gesetzt: {health.get('robot_api_key_set')}"
        )
        report.add("OK" if ok else "FEHLER", "Server und Wissenspaket", detail)
    except Exception as e:
        report.add("FEHLER", "Server und Wissenspaket", describe_http_error(e))

    try:
        data = await server.converse_text("Wo finde ich Pflegeberatung in Hildesheim?", "de")
        answered = bool(str(data.get("answer_text") or "").strip())
        report.add(
            "OK" if answered else "FEHLER",
            "API-Key und Groq-Antwort",
            f"Modus={data.get('response_mode')}, {data.get('latency_ms')} ms",
        )
    except Exception as e:
        report.add("FEHLER", "API-Key und Groq-Antwort", describe_http_error(e))
    return health


async def check_microphone(
    server: HomieServer,
    p: Any,
    device_index: Optional[int],
    report: CheckReport,
    stop_event: threading.Event,
) -> None:
    try:
        noise = await run_blocking(stop_event, calibrate_room_noise, p, device_index, stop_event)
        if noise <= 0:
            report.add("FEHLER", "Mikrofon", "Pegel ist 0, es kommt kein Signal an.")
            return
        report.add("OK", "Mikrofon", f"Grundpegel RMS={noise:.0f}")
        print("🎤 Bitte jetzt innerhalb von 10 Sekunden einen kurzen Satz sprechen...", flush=True)
        wav_bytes, _ = await run_blocking(
            stop_event, record_single_utterance_blocking, p, device_index, noise, stop_event, 10.0
        )
    except Exception as e:
        report.add("FEHLER", "Mikrofon", f"{type(e).__name__}: {e}")
        return

    if wav_bytes is None:
        report.add("FEHLER", "Aufnahme und Spracherkennung", "Keine Sprache erkannt (zu leise oder falsches Mikrofon).")
        return
    try:
        data = await server.converse(wav_bytes)
        transcript = str(data.get("transcript") or "").strip()
        report.add(
            "OK" if transcript else "FEHLER",
            "Aufnahme und Spracherkennung",
            f"verstanden ({data.get('language')}): \"{transcript}\"" if transcript else "leeres Transkript",
        )
    except Exception as e:
        report.add("FEHLER", "Aufnahme und Spracherkennung", describe_http_error(e))


async def check_robot_output(robot: Any, acapela_langs: List[str], report: CheckReport) -> None:
    # Deutsch zuletzt: Laut Doku bleibt die gewählte Sprache bis zum Neustart eingestellt.
    samples = [
        ("en", "Englisch", "<lang,en1><rspd,85>Hello, I am HOMIE. This is a test of my English voice."),
        ("de", "Deutsch", "<lang,de1><rspd,85>Hallo, ich bin HOMIE. Das ist ein Test meiner deutschen Stimme."),
    ]
    for lang, label, text in samples:
        if lang not in acapela_langs:
            report.add("ÜBERSPRUNGEN", f"Sprechen {label}", "läuft laut NAVEL_ACAPELA_LANGS als MP3")
            continue
        t0 = time.perf_counter()
        try:
            await _maybe_await(robot.say(text))
        except Exception as e:
            report.add("FEHLER", f"Sprechen {label}", f"{type(e).__name__}: {e}")
            continue
        duration = time.perf_counter() - t0
        detail = f"say() dauerte {duration:.1f} s. War der Satz vollständig und verständlich?"
        if duration < 1.5:
            detail += " Auffällig kurz: say() wartet vermutlich nicht bis zum Sprechende."
            await asyncio.sleep(5.0)
        report.add("PRÜFEN", f"Sprechen {label}", detail)

    ok = True
    for emotion in ("happy", "sad", "thinking", "neutral"):
        print(f"🙂 Mimik: {emotion}", flush=True)
        ok = await set_robot_expression(robot, emotion, simulate=False) and ok
        await asyncio.sleep(1.5)
    if ok:
        report.add("PRÜFEN", "Mimik", "Waren fröhlich, traurig, nachdenklich und neutral zu sehen?")
    else:
        report.add("FEHLER", "Mimik", "siehe Warnung oben")


async def check_mp3(server: HomieServer, report: CheckReport, stop_event: threading.Event) -> None:
    if not mp3_playback_available():
        report.add("FEHLER", "MP3-Ausgabe (Türkisch)", "Weder ffplay noch mpg123 gefunden.")
        return
    try:
        data = await server.converse_text("Merhaba, nasılsın?", "tr")
        if not data.get("audio_base64"):
            report.add("FEHLER", "MP3-Ausgabe (Türkisch)", "Server lieferte kein Audio (siehe Server-Fenster).")
            return
        await run_blocking(stop_event, play_mp3_blocking, base64.b64decode(data["audio_base64"]))
        report.add("PRÜFEN", "MP3-Ausgabe (Türkisch)", "War die Antwort aus dem Lautsprecher zu hören?")
    except Exception as e:
        report.add("FEHLER", "MP3-Ausgabe (Türkisch)", describe_http_error(e))


async def run_checks(
    server: HomieServer,
    p: Any,
    simulate: bool,
    requested_device: Optional[str],
    stop_event: threading.Event,
) -> int:
    report = CheckReport()
    health = await check_server(server, report)

    try:
        device_index = find_input_device_index(p, simulate, requested_device)
        await check_microphone(server, p, device_index, report, stop_event)
    except ConfigError as e:
        report.add("FEHLER", "Mikrofon", str(e))

    if simulate:
        report.add("ÜBERSPRUNGEN", "Roboter: Sprechen und Mimik", "--simulate")
    else:
        acapela_langs = list(health.get("acapela_langs") or ["de", "en"])
        try:
            import navel  # type: ignore[import-not-found]

            async with navel.Robot() as robot:
                report.add("OK", "Verbindung zum Navel-SDK")
                await check_robot_output(robot, acapela_langs, report)
        except Exception as e:
            report.add("FEHLER", "Verbindung zum Navel-SDK", f"{type(e).__name__}: {e}")

    await check_mp3(server, report, stop_event)
    report.print_summary()
    return 1 if report.failed else 0


# =====================================================================
# START
# =====================================================================


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HOMIE Voice-Client für den Navel-Roboter")
    parser.add_argument("--server", default=os.getenv("HOMIE_SERVER_URL", ""), help="z. B. http://192.168.178.20:8080")
    parser.add_argument(
        "--api-key", default=os.getenv("ROBOT_API_KEY", ""), help="besser über die Umgebungsvariable ROBOT_API_KEY"
    )
    parser.add_argument("--session-id", default="navel-hildesheim-01")
    parser.add_argument("--input-device", default=os.getenv("HOMIE_INPUT_DEVICE", ""), help="Mikrofon: Name oder Index")
    parser.add_argument("--list-devices", action="store_true", help="Mikrofone anzeigen und beenden")
    parser.add_argument("--check", action="store_true", help="Selbsttest ausführen und beenden")
    parser.add_argument("--simulate", action="store_true", help="Testmodus auf Windows-Laptop ohne Navel-Hardware")
    return parser.parse_args(argv)


def validate_connection(args: argparse.Namespace) -> None:
    args.server = args.server.strip()
    args.api_key = args.api_key.strip()
    if not args.server and args.simulate:
        args.server = "http://127.0.0.1:8080"
    if not args.server.startswith(("http://", "https://")) or "<" in args.server:
        raise ConfigError("HOMIE_SERVER_URL fehlt oder ist ungültig, z. B. http://192.168.178.20:8080")
    if not args.api_key or "<" in args.api_key:
        raise ConfigError("ROBOT_API_KEY fehlt. Der Wert muss mit der .env auf dem Laptop übereinstimmen.")


async def run(args: argparse.Namespace, p: Any, stop_event: threading.Event) -> int:
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S) as client:
        if args.check:
            server = HomieServer(client, args.server, args.api_key, f"{args.session_id}-check")
            return await run_checks(server, p, args.simulate, args.input_device or None, stop_event)

        server = HomieServer(client, args.server, args.api_key, args.session_id)
        device_index = find_input_device_index(p, args.simulate, args.input_device or None)
        if args.simulate:
            await conversation_loop(None, server, p, device_index, True, stop_event)
        else:
            import navel  # type: ignore[import-not-found]

            async with navel.Robot() as robot:
                await conversation_loop(robot, server, p, device_index, False, stop_event)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)
    stop_event = threading.Event()
    p = None
    try:
        if not args.list_devices:
            validate_connection(args)
        p = pyaudio.PyAudio()
        if args.list_devices:
            print("Verfügbare Mikrofone:\n" + format_input_devices(p), flush=True)
            return 0
        return asyncio.run(run(args, p, stop_event))
    except ConfigError as e:
        print(f"[FEHLER] {e}", flush=True)
        return 2
    except KeyboardInterrupt:
        print("\nBeendet.", flush=True)
        return 0
    finally:
        stop_event.set()
        if p is not None:
            p.terminate()


if __name__ == "__main__":
    sys.exit(main())
