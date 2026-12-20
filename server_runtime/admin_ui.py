"""
server_runtime/admin_ui.py
Passwortgeschützte Gradio-Steuerzentrale für den IONOS vServer (Port 7860).
Kommuniziert direkt mit server_runtime/app.py (Port 8080).
"""

import base64
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import httpx
from dotenv import load_dotenv

load_dotenv()

SERVER_URL = os.getenv("HOMIE_INTERNAL_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
ROBOT_API_KEY = os.getenv("ROBOT_API_KEY", "homie-vserver-secret").strip()
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", ROBOT_API_KEY).strip()
GRADIO_ADMIN_USER = os.getenv("GRADIO_ADMIN_USER", "homie-admin").strip()
GRADIO_ADMIN_PASS = os.getenv("GRADIO_ADMIN_PASS", "Bitte-Sofort-Aendern-2026!").strip()
GRADIO_PORT = int(os.getenv("GRADIO_PORT", "7860"))

AUDIO_TMP = Path("data/audio_temp")
AUDIO_TMP.mkdir(parents=True, exist_ok=True)


def _headers_admin() -> Dict[str, str]:
    return {"X-Admin-Key": ADMIN_API_KEY}


def _headers_robot() -> Dict[str, str]:
    return {"X-API-Key": ROBOT_API_KEY}


def _load_inventory_rows() -> List[List[Any]]:
    try:
        with httpx.Client(timeout=15.0) as c:
            r = c.get(f"{SERVER_URL}/api/v1/admin/inventory", headers=_headers_admin())
            r.raise_for_status()
            docs = r.json().get("documents", [])
        return [
            [
                d.get("doc_id"), d.get("title"), d.get("publisher"),
                d.get("category"), d.get("district"), d.get("chunks"),
                d.get("valid_until"), d.get("status"),
            ]
            for d in docs
        ]
    except Exception:
        return []


def _load_logs_rows() -> List[List[Any]]:
    try:
        with httpx.Client(timeout=10.0) as c:
            r = c.get(f"{SERVER_URL}/api/v1/admin/logs?limit=50", headers=_headers_admin())
            r.raise_for_status()
            logs = r.json().get("logs", [])
        return [
            [
                l.get("timestamp"), l.get("lang"), l.get("mode"),
                "🌐 Internet" if l.get("used_internet") else "📚 Eigene DB",
                l.get("best_score"), f"{l.get('emotion')}/{l.get('gesture')}",
                l.get("latency_ms"), l.get("transcript"), l.get("answer"),
            ]
            for l in logs
        ]
    except Exception:
        return []


def _fetch_config() -> Tuple[str, float, str, int, int, bool, int, str, str]:
    try:
        with httpx.Client(timeout=10.0) as c:
            r = c.get(f"{SERVER_URL}/api/v1/admin/config", headers=_headers_admin())
            r.raise_for_status()
            cfg = r.json()
        return (
            cfg.get("mistral_chat_model", "mistral-small-latest"),
            float(cfg.get("score_threshold", 0.35)),
            cfg.get("language_level", "simple"),
            int(cfg.get("tts_speed_acapela", 85)),
            int(cfg.get("tts_speed_edge_pct", -12)),
            bool(cfg.get("enable_web_fallback", True)),
            int(cfg.get("max_sentences", 4)),
            cfg.get("custom_system_hint", ""),
            "✅ Aktuelle Live-Konfiguration geladen.",
        )
    except Exception as e:
        return "mistral-small-latest", 0.35, "simple", 85, -12, True, 4, "", f"❌ Fehler: {e}"


def _save_config(
    model: str, threshold: float, lang_lvl: str, spd_aca: int,
    spd_edge: int, web_fb: bool, max_sent: int, custom_hint: str
) -> str:
    payload = {
        "mistral_chat_model": model,
        "score_threshold": float(threshold),
        "language_level": lang_lvl,
        "tts_speed_acapela": int(spd_aca),
        "tts_speed_edge_pct": int(spd_edge),
        "enable_web_fallback": bool(web_fb),
        "max_sentences": int(max_sent),
        "custom_system_hint": custom_hint or "",
    }
    try:
        with httpx.Client(timeout=10.0) as c:
            r = c.post(f"{SERVER_URL}/api/v1/admin/config", headers=_headers_admin(), json=payload)
            r.raise_for_status()
        return "✅ Live-Parameter gespeichert! Gilt sofort für das nächste Gespräch des Roboters."
    except Exception as e:
        return f"❌ Fehler beim Speichern: {e}"


def _send_test_turn(
    user_text: str, mic_path: Optional[str], chat_hist: List[Dict[str, str]], lang_override: str
) -> Tuple[List[Dict[str, str]], str, None, str, Optional[str]]:
    chat_hist = list(chat_hist or [])
    override = None if lang_override == "auto" else lang_override

    try:
        with httpx.Client(timeout=60.0) as c:
            if mic_path:
                with open(mic_path, "rb") as f:
                    r = c.post(
                        f"{SERVER_URL}/api/v1/robot/converse",
                        headers=_headers_robot(),
                        files={"audio_file": (Path(mic_path).name, f, "audio/wav")},
                        data={"session_id": "admin-ui-test", **({"language_override": override} if override else {})},
                    )
            else:
                if not user_text.strip():
                    return chat_hist, "", None, "Bitte Text eingeben oder einsprechen.", None
                r = c.post(
                    f"{SERVER_URL}/api/v1/robot/converse-text",
                    headers=_headers_robot(),
                    json={"text": user_text.strip(), "session_id": "admin-ui-test", "language_override": override},
                )
            r.raise_for_status()
            data = r.json()
    except Exception as e:
        return chat_hist, "", None, f"❌ Server-Fehler: {e}", None

    transcript = data.get("transcript", user_text)
    answer = data.get("answer_text", "")
    chat_hist.append({"role": "user", "content": transcript})
    chat_hist.append({"role": "assistant", "content": answer})

    trace = (
        f"Modus: {data.get('response_mode')} | Internet genutzt: {data.get('used_internet')} | "
        f"Score: {data.get('best_score')} | Latenz: {data.get('latency_ms')} ms\n"
        f"Roboter-Ausdruck: Mimik={data.get('emotion')} | Gestik={data.get('gesture')} | TTS={data.get('tts_mode')}\n"
        f"Aufgerufene Tools: {', '.join(data.get('tools_called') or ['Keine (Smalltalk)'])}\n"
        f"Quellen: {json.dumps(data.get('sources_used') or [], ensure_ascii=False, indent=2)}"
    )

    audio_out = None
    if data.get("audio_base64"):
        p = AUDIO_TMP / f"ui_{int(time.time()*1000)}.mp3"
        p.write_bytes(base64.b64decode(data["audio_base64"]))
        audio_out = str(p.resolve())

    return chat_hist, "", None, trace, audio_out


def _upload_files_to_server(
    files: Any, publisher: str, valid_until: str, use_mistral_etl: bool
) -> Tuple[str, List[List[Any]], List[List[Any]]]:
    if not files:
        return "Bitte mindestens eine Datei wählen.", [], _load_inventory_rows()
    file_list = files if isinstance(files, list) else [files]
    summaries: List[str] = []
    all_rules: List[List[Any]] = []

    with httpx.Client(timeout=180.0) as c:
        for fobj in file_list:
            fpath = Path(fobj.name)
            form_data: Dict[str, Any] = {"use_llm_enrichment": str(use_mistral_etl).lower()}
            if publisher.strip():
                form_data["publisher"] = publisher.strip()
            if valid_until.strip():
                form_data["valid_until"] = valid_until.strip()
            try:
                with open(fpath, "rb") as fh:
                    r = c.post(
                        f"{SERVER_URL}/api/v1/admin/ingest-file",
                        headers=_headers_admin(),
                        data=form_data,
                        files={"file": (fpath.name, fh)},
                    )
                    r.raise_for_status()
                    res = r.json()
                ico = "✅" if res.get("success") else "🚫"
                summaries.append(f"{ico} {fpath.name}: {res.get('status_message')}")
                for rule in res.get("audit_report", {}).get("rule_results", []):
                    all_rules.append([
                        rule.get("rule_id"), rule.get("rule_name"), rule.get("status"),
                        rule.get("score_or_metric"), rule.get("auto_fixed"), rule.get("details"),
                    ])
            except Exception as e:
                summaries.append(f"❌ {fpath.name}: {e}")

    return "\n".join(summaries), all_rules, _load_inventory_rows()


def _scrape_url_to_server(
    url: str, publisher: str, valid_until: str, depth1: bool, use_mistral_etl: bool
) -> Tuple[str, List[List[Any]], List[List[Any]]]:
    if not url.strip():
        return "Bitte eine URL eingeben.", [], _load_inventory_rows()
    payload = {
        "url": url.strip(),
        "publisher": publisher.strip() or None,
        "valid_until": valid_until.strip() or None,
        "follow_links_depth_1": depth1,
        "use_llm_enrichment": use_mistral_etl,
    }
    try:
        with httpx.Client(timeout=180.0) as c:
            r = c.post(f"{SERVER_URL}/api/v1/admin/ingest-url", headers=_headers_admin(), json=payload)
            if r.status_code != 200:
                return f"❌ Ablehnung ({r.status_code}): {r.text}", [], _load_inventory_rows()
            res = r.json()
        rules = [
            [ru.get("rule_id"), ru.get("rule_name"), ru.get("status"), ru.get("score_or_metric"), ru.get("auto_fixed"), ru.get("details")]
            for ru in res.get("audit_report", {}).get("rule_results", [])
        ]
        ico = "✅" if res.get("success") else "🚫"
        return f"{ico} {res.get('status_message')}", rules, _load_inventory_rows()
    except Exception as e:
        return f"❌ Fehler: {e}", [], _load_inventory_rows()


def _check_health() -> str:
    try:
        with httpx.Client(timeout=5.0) as c:
            r = c.get(f"{SERVER_URL}/health")
            return json.dumps(r.json(), indent=2, ensure_ascii=False)
    except Exception as e:
        return f"🔴 Server auf {SERVER_URL} nicht erreichbar: {e}"


with gr.Blocks(title="HOMIE Cloud Admin & Live-Steuerung") as demo:
    gr.Markdown("# 🤖 HOMIE – Cloud-Steuerzentrale (Mistral Tool-Calling + Live-Quality-Gate)")

    with gr.Tabs():
        with gr.TabItem("💬 1. Live-Roboter-Tester"):
            with gr.Row():
                with gr.Column(scale=6):
                    chatbot = gr.Chatbot(label="Live-Dialog (identisch zum Navel-Roboter)", height=380)
                    with gr.Row():
                        txt_in = gr.Textbox(placeholder="Frage eingeben (DE, TR, AR, UK, RU, EN)...", show_label=False, scale=4)
                        lang_dd = gr.Dropdown(["auto", "de", "en", "tr", "ar", "uk", "ru"], value="auto", label="Sprache", scale=1)
                        send_btn = gr.Button("Senden 🚀", variant="primary", scale=1)
                    mic_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Optional: Sprach-Eingabe testen (Mistral Voxtral)")
                with gr.Column(scale=5):
                    trace_out = gr.Textbox(label="Tool-Calling Trace, Quellen & Gestik/Mimik", lines=14, interactive=False)
                    audio_play = gr.Audio(label="Server-Audio (bei TR/AR/UK/RU)", type="filepath", autoplay=True)

        with gr.TabItem("🛡️ 2. Quality-Gate, Wissen & Live-Inventar"):
            inv_df = gr.Dataframe(
                headers=["Dokument-ID", "Titel", "Herausgeber", "Kategorie", "Stadtteil", "Chunks", "Gültig bis", "Status"],
                value=_load_inventory_rows(),
                label="📊 Live-Wissensbasis des Roboters",
                interactive=False,
            )
            inv_refresh_btn = gr.Button("🔄 Inventar aktualisieren")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 📄 Dateien hochladen (Massen-Upload -> sofort live)")
                    up_files = gr.File(file_types=[".pdf", ".txt", ".md"], file_count="multiple", label="PDF / TXT Dateien")
                    up_pub = gr.Textbox(placeholder="Herausgeber (Optional)", show_label=False)
                    up_ttl = gr.Textbox(placeholder="Ablaufdatum YYYY-MM-DD (Optional)", show_label=False)
                    up_llm = gr.Checkbox(value=True, label="Mistral für Metadaten-Anreicherung nutzen")
                    up_btn = gr.Button("Prüfen (Quality-Gate) & sofort live schalten", variant="primary")
                with gr.Column():
                    gr.Markdown("### 🌐 Webseite dauerhaft in die Datenbank aufnehmen")
                    url_in = gr.Textbox(placeholder="https://...", show_label=False)
                    url_pub = gr.Textbox(placeholder="Herausgeber (Optional)", show_label=False)
                    url_ttl = gr.Textbox(placeholder="Ablaufdatum YYYY-MM-DD (Optional)", show_label=False)
                    url_d1 = gr.Checkbox(value=False, label="Link-Tiefe 1 mitladen")
                    url_btn = gr.Button("Scrapen, prüfen & sofort live schalten", variant="secondary")

            etl_msg = gr.Textbox(label="Quality-Gate Ergebnis", lines=3, interactive=False)
            rules_out = gr.Dataframe(
                headers=["Paragraph", "Regel", "Status", "Messwert", "Auto-Fix", "Details"],
                label="📋 Quality-Gate Prüfprotokoll",
                interactive=False,
            )

        with gr.TabItem("⚙️ 3. Live-Parameter & Gesprächs-Logs"):
            gr.Markdown("### 🎛️ Roboter-Parameter live steuern (ohne Server-Neustart)")
            with gr.Row():
                cfg_model = gr.Dropdown(["mistral-small-latest", "mistral-medium-latest", "mistral-large-latest"], value="mistral-small-latest", label="Mistral Modell")
                cfg_thresh = gr.Slider(0.10, 0.85, value=0.35, step=0.05, label="Quellen-Schwellenwert (darunter startet Web-Fallback)")
                cfg_lvl = gr.Radio(["simple", "easy", "standard"], value="simple", label="Sprachniveau")
            with gr.Row():
                cfg_aca = gr.Slider(65, 115, value=85, step=5, label="Acapela Sprechtempo (%)")
                cfg_edge = gr.Slider(-30, 15, value=-12, step=2, label="Edge-TTS Tempo-Abweichung (%)")
                cfg_sent = gr.Slider(2, 7, value=4, step=1, label="Max. Sätze pro Antwort")
            cfg_web = gr.Checkbox(value=True, label="Offenen Internet-Fallback (mit Blacklist & Transparenz-Hinweis) erlauben")
            cfg_hint = gr.Textbox(label="Zusätzlicher Systemprompt-Hinweis (Optional)", lines=2)
            with gr.Row():
                cfg_load_btn = gr.Button("🔄 Aktuelle Werte laden")
                cfg_save_btn = gr.Button("💾 Live speichern", variant="primary")
            cfg_status = gr.Textbox(label="Status", interactive=False)

            gr.Markdown("---")
            gr.Markdown("### 📜 Live-Gesprächslogs des Roboters")
            logs_refresh_btn = gr.Button("🔄 Logs aktualisieren")
            logs_df = gr.Dataframe(
                headers=["Zeit", "Sprache", "Modus", "Quelle", "Score", "Mimik/Gestik", "Latenz (ms)", "Gesagt", "Antwort"],
                value=_load_logs_rows(),
                interactive=False,
            )

        with gr.TabItem("🩺 4. Server-Health"):
            health_btn = gr.Button("🔄 Status prüfen", variant="primary")
            health_out = gr.Code(language="json", label="Backend Health (/health)")

    send_btn.click(_send_test_turn, [txt_in, mic_in, chatbot, lang_dd], [chatbot, txt_in, mic_in, trace_out, audio_play])
    txt_in.submit(_send_test_turn, [txt_in, mic_in, chatbot, lang_dd], [chatbot, txt_in, mic_in, trace_out, audio_play])
    up_btn.click(_upload_files_to_server, [up_files, up_pub, up_ttl, up_llm], [etl_msg, rules_out, inv_df])
    url_btn.click(_scrape_url_to_server, [url_in, url_pub, url_ttl, url_d1, up_llm], [etl_msg, rules_out, inv_df])
    inv_refresh_btn.click(_load_inventory_rows, [], [inv_df])
    cfg_load_btn.click(_fetch_config, [], [cfg_model, cfg_thresh, cfg_lvl, cfg_aca, cfg_edge, cfg_web, cfg_sent, cfg_hint, cfg_status])
    cfg_save_btn.click(_save_config, [cfg_model, cfg_thresh, cfg_lvl, cfg_aca, cfg_edge, cfg_web, cfg_sent, cfg_hint], [cfg_status])
    logs_refresh_btn.click(_load_logs_rows, [], [logs_df])
    health_btn.click(_check_health, [], [health_out])


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=GRADIO_PORT,
        auth=(GRADIO_ADMIN_USER, GRADIO_ADMIN_PASS),
        auth_message="HOMIE Admin-Steuerzentrale – Bitte anmelden:",
    )