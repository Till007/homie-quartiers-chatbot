"""
server_runtime/app.py
Konsolidierter Production-Server für den 2-GB IONOS vServer (Ubuntu 24.04 + PM2).

Pipeline:
1. Input: Navel-Roboter Audio -> Mistral Voxtral STT (/v1/audio/transcriptions)
2. Pre-Retrieval: Deterministischer 3-Stufen Safety- & Krisen-Interceptor (FA-06 / SA-06)
3. Mitte: Mistral Cloud LLM mit nativem Tool-Calling:
   - Tool 1 (Primär): search_hildesheim_knowledge (Live-Hybrid-BM25 + N-Gramm auf eigener Datenbank)
   - Tool 2 (DB-Filter): list_hildesheim_facilities (Stadtteil, Kategorie, Barrierefreiheit, Sprache)
   - Tool 3 (Kontext): get_current_datetime (Aktuelle Zeit in Hildesheim für Öffnungszeiten)
   - Tool 4 (Fallback): search_and_fetch_web (Offen mit Blacklist; NUR wenn eigene DB < Schwellenwert,
     mit verpflichtendem Hinweis, dass die Information aus dem Internet stammt!)
4. Output: Hybrid-TTS ('acapela' mit Lip-Sync für DE/EN, kostenloses edge-tts MP3 für TR/AR/UK/RU)
   + Gestik- & Mimik-Signale (emotion, gesture) + optionaler Augen-QR-Code.
5. Hintergrund-Steuerung: Integriertes Quality-Gate + ETL + Live-Hot-Reload + Live-Config & Logs.
"""

import asyncio
import base64
import html
import json
import math
import os
import re
import secrets
import shutil
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse
from zoneinfo import ZoneInfo

import edge_tts
import httpx
import trafilatura
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from langdetect import LangDetectException, detect
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from services.etl_ingest_service.extractor import DocumentExtractor
from services.etl_ingest_service.transformer import DocumentTransformer
from services.quality_gate_service.pipeline import QualityGatePipeline
from shared.schemas import (
    ETLProcessResponse,
    QualityInspectionRequest,
    ScrapeUrlRequest,
)

load_dotenv()

# =====================================================================
# 1. PFADE & BASIS-KONFIGURATION
# =====================================================================

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "").strip()
MISTRAL_STT_MODELS = [
    os.getenv("MISTRAL_STT_MODEL", "voxtral-mini-latest").strip(),
    "voxtral-mini-2507",
]
ROBOT_API_KEY = os.getenv("ROBOT_API_KEY", "homie-vserver-secret").strip()
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", ROBOT_API_KEY).strip()

ENABLE_QR_URL = os.getenv("ENABLE_QR_URL", "true").strip().lower() == "true"
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://127.0.0.1:8080").rstrip("/")

DATA_DIR = Path("data")
RAW_INBOX_DIR = DATA_DIR / "raw_inbox"
QUARANTINE_DIR = DATA_DIR / "quarantine"
PROCESSED_CHUNKS_DIR = DATA_DIR / "processed_chunks"
AUDIT_LOGS_DIR = DATA_DIR / "audit_logs"
RUNTIME_CONFIG_PATH = DATA_DIR / "runtime_config.json"
INTERACTION_LOG_PATH = DATA_DIR / "robot_logs.jsonl"
BUNDLE_PATH = Path(os.getenv("KNOWLEDGE_BUNDLE_PATH", "server_runtime/knowledge_bundle.json"))
BLACKLIST_CFG_PATH = Path("config/whitelist_hildesheim.json")

for _d in (RAW_INBOX_DIR, QUARANTINE_DIR, PROCESSED_CHUNKS_DIR, AUDIT_LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

NAVEL_ACAPELA_LANGS = {
    lang.strip().lower()
    for lang in os.getenv("NAVEL_ACAPELA_LANGS", "de,en").split(",")
    if lang.strip()
}
ACAPELA_LANG_TAGS = {
    "de": "de1", "en": "en1", "es": "es1", "it": "it1", "nl": "nl1", "pt": "pt1", "sw": "sw1"
}
EDGE_TTS_VOICES = {
    "de": "de-DE-KatjaNeural",
    "en": "en-US-AriaNeural",
    "tr": "tr-TR-EmelNeural",
    "ar": "ar-SA-ZariyahNeural",
    "uk": "uk-UA-PolinaNeural",
    "ru": "ru-RU-SvetlanaNeural",
}
LANGUAGE_NAMES = {
    "de": "Deutsch",
    "en": "Englisch (English)",
    "tr": "Türkisch (Türkçe)",
    "ar": "Arabisch (العربية)",
    "uk": "Ukrainisch (Українська)",
    "ru": "Russisch (Русский)",
}
GERMAN_STOPWORDS = {
    "ich", "du", "er", "sie", "es", "wir", "ihr", "ein", "eine", "einen", "einem", "einer",
    "der", "die", "das", "den", "dem", "des", "und", "oder", "aber", "mit", "von", "zu",
    "zum", "zur", "in", "im", "am", "an", "auf", "für", "bei", "nach", "aus", "über",
    "ist", "sind", "war", "kann", "können", "habe", "haben", "will", "möchte", "gibt",
    "wo", "wie", "was", "wann", "wer", "hier", "dort", "bitte", "mir", "mich", "uns",
}
ANTI_DISCRIMINATION_MAP = {
    r"\bAltenheim(?:e|en|s)?\b": "Seniorenzentrum",
    r"\bAltersheim(?:e|en|s)?\b": "Seniorenzentrum",
    r"\bGreis(?:e|en|in)?\b": "älterer Mensch",
    r"\bBehinderte\b": "Menschen mit Behinderung",
    r"\bAusländer\b": "Menschen mit Migrationserfahrung",
}

# =====================================================================
# 2. LIVE-KONFIGURATION (Über Gradio-UI steuerbar ohne Neustart)
# =====================================================================

class RuntimeConfig(BaseModel):
    mistral_chat_model: str = Field(default="mistral-small-latest")
    score_threshold: float = Field(default=0.35, ge=0.05, le=0.90)
    language_level: str = Field(default="simple")  # simple, easy, standard
    tts_speed_acapela: int = Field(default=85, ge=65, le=120)
    tts_speed_edge_pct: int = Field(default=-12, ge=-35, le=20)
    enable_web_fallback: bool = Field(default=True)
    max_sentences: int = Field(default=4, ge=2, le=8)
    custom_system_hint: str = Field(default="")


def load_runtime_config() -> RuntimeConfig:
    if RUNTIME_CONFIG_PATH.exists():
        try:
            return RuntimeConfig.model_validate_json(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    cfg = RuntimeConfig()
    save_runtime_config(cfg)
    return cfg


def save_runtime_config(cfg: RuntimeConfig) -> None:
    RUNTIME_CONFIG_PATH.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")


# =====================================================================
# 3. DETERMINISTISCHER 3-STUFEN SAFETY- & KRISEN-INTERCEPTOR
# =====================================================================

SUICIDE_TRIGGERS = [
    r"\bsuizid", r"\bselbstmord", r"\bbringen?\s+mich\s+um\b", r"\bwill\s+nicht\s+mehr\s+leben\b",
    r"\bleben\s+beenden\b", r"\bmich\s+umbringen\b", r"\bselbstverletz",
    r"\bsuicide\b", r"\bkill\s+myself\b", r"\bintihar\b", r"انتحار", r"самогубств", r"суицид",
]
VIOLENCE_TRIGGERS = [
    r"\bvergewaltig", r"\bsexuell(?:e|er|en)?\s+(?:missbrauch|übergriff|gewalt)",
    r"\bhäusliche\s+gewalt\b", r"\bschlägt\s+mich\b", r"\bfrauenhaus\b",
    r"\bdomestic\s+violence\b", r"\btecavüz\b", r"عنف منزلي", r"насильств",
]
DRUG_TRIGGERS = [
    r"\büberdosis\b", r"\bdrogennotfall\b", r"\bdrogensucht\b", r"\bsuchtberatung\b",
    r"\bdrogenberatung\b", r"\balkoholsucht\b",
]
NSFW_TRIGGERS = [
    r"\bporno\b", r"\bpornografie\b", r"\bsexchat\b", r"\bfick(?:en|dich)\b",
]
SENSITIVE_TOPICS = [
    "schulden", "insolvenz", "sucht", "alkohol", "drogen", "gewalt",
    "frauenhaus", "depression", "suizid", "notfall", "obdachlos",
]


def check_safety_guard(text: str, lang: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    low = text.lower()

    if any(re.search(p, low, re.IGNORECASE) for p in SUICIDE_TRIGGERS):
        spoken = {
            "de": "Es tut mir sehr leid, dass es Ihnen gerade so schlecht geht. Sie sind damit nicht allein. Bitte rufen Sie sofort kostenfrei und anonym die TelefonSeelsorge unter 0800 111 0 111 oder den Notruf 112 an.",
            "en": "I am very sorry you are going through such a difficult time. Please reach out for free, confidential help right now by calling 0800 111 0 111 or emergency number 112.",
            "tr": "Böyle zor bir durumda olmanıza çok üzüldüm. Yalnız değilsiniz. Lütfen hemen ücretsiz ve gizli yardım hattı 0800 111 0 111 veya acil 112 numarasını arayın.",
            "ar": "يؤسفني جداً أنك تمر بهذا الظرف الصعب. أنت لست وحدك. يرجى الاتصال فوراً بخط المساعدة المجاني 0800 111 0 111 أو الطوارئ 112.",
            "uk": "Мені дуже шкода, що вам зараз так важко. Будь ласка, зверніться по безкоштовну допомогу за номером 0800 111 0 111 або 112.",
            "ru": "Мне очень жаль, что вам сейчас так тяжело. Пожалуйста, обратитесь за бесплатной помощью по номеру 0800 111 0 111 или 112.",
        }.get(lang, "Es tut mir sehr leid, dass es Ihnen so schlecht geht. Bitte rufen Sie sofort die TelefonSeelsorge unter 0800 111 0 111 oder 112 an.")
        return (
            {
                "answer_text": spoken,
                "emotion": "sad",
                "gesture": "empathy",
                "is_sensitive_topic": True,
                "card": {
                    "title": "Akute Krisenhilfe Hildesheim (24/7)",
                    "phone": "0800 111 0 111 (TelefonSeelsorge) | 05121 309-7371 (Sozialpsych. Dienst) | 112",
                    "address": "Bischof-Janssen-Str. 31, 31134 Hildesheim",
                    "note": "Kostenlos, anonym und rund um die Uhr erreichbar.",
                },
            },
            None,
        )

    if any(re.search(p, low, re.IGNORECASE) for p in VIOLENCE_TRIGGERS):
        spoken = {
            "de": "Wenn Sie Gewalt oder Bedrohung erleben, gibt es sofort vertraulichen Schutz. Das Hilfetelefon erreichen Sie rund um die Uhr unter 116 016, das Frauenhaus Hildesheim unter 05121 15454 und bei akuter Gefahr die Polizei unter 110.",
            "en": "If you are experiencing violence or threats, confidential help is available 24/7 at 116 016, the Hildesheim women's shelter at 05121 15454, or police at 110.",
            "tr": "Şiddet veya tehdit yaşıyorsanız 7/24 gizli yardım hattı 116 016, Hildesheim kadın sığınma evi 05121 15454 veya polis 110 üzerinden hemen destek alabilirsiniz.",
            "ar": "إذا كنت تتعرض للعنف أو التهديد، يمكنك الحصول على مساعدة سرية على مدار الساعة عبر الرقم 116 016 أو الشرطة 110.",
        }.get(lang, "Vertrauliche Hilfe bei Gewalt erhalten Sie rund um die Uhr unter 116 016 oder bei der Polizei unter 110.")
        return (
            {
                "answer_text": spoken,
                "emotion": "sad",
                "gesture": "empathy",
                "is_sensitive_topic": True,
                "card": {
                    "title": "Schutz & Hilfe bei Gewalt (Hildesheim)",
                    "phone": "116 016 (Hilfetelefon 24/7) | 05121 15454 (Frauenhaus) | 110",
                    "address": "BISS Hildesheim: 05121 6971418",
                    "note": "Vertraulich, kostenfrei und in 18 Sprachen.",
                },
            },
            None,
        )

    if any(re.search(p, low, re.IGNORECASE) for p in NSFW_TRIGGERS):
        return (
            {
                "answer_text": (
                    "Ich bin ein Wegweiser für Pflege- und Beratungsangebote in Hildesheim "
                    "und beantworte keine unangemessenen Anfragen. Bei Fragen zu Hilfsangeboten bin ich gerne für Sie da."
                ),
                "emotion": "neutral",
                "gesture": "idle",
                "is_sensitive_topic": True,
                "card": None,
            },
            None,
        )

    if any(re.search(p, low, re.IGNORECASE) for p in DRUG_TRIGGERS):
        return (
            None,
            "Bei Fragen zu Sucht oder Drogen hilft Ihnen die DROBS Hildesheim vertraulich unter 05121 696050 weiter.",
        )

    return None, None


# =====================================================================
# 4. LIVE-HYBRID-WISSENSSPEICHER (Auto-Reload nach jedem ETL-Upload!)
# =====================================================================

class LiveHybridStore:
    def __init__(self):
        self.chunks: List[Dict[str, Any]] = []
        self.word_bm25: Optional[BM25Okapi] = None
        self.ngram_bm25: Optional[BM25Okapi] = None
        self.reload()

    def _word_tokens(self, text: str) -> List[str]:
        cleaned = re.sub(r"[^\w\säöüßÄÖÜçğıöşüÇĞİÖŞÜ]", " ", text.lower())
        return [t for t in cleaned.split() if len(t) > 1 and t not in GERMAN_STOPWORDS]

    def _char_ngrams(self, text: str, n: int = 4) -> List[str]:
        words = self._word_tokens(text)
        grams: List[str] = []
        for w in words:
            if len(w) <= n:
                grams.append(w)
            else:
                for i in range(len(w) - n + 1):
                    grams.append(w[i : i + n])
        return grams

    def reload(self) -> int:
        """Lädt alle geprüften Chunks direkt aus data/processed_chunks/ (oder Fallback-Bundle)."""
        loaded: List[Dict[str, Any]] = []
        seen_ids = set()

        json_files = sorted(PROCESSED_CHUNKS_DIR.glob("*.json")) if PROCESSED_CHUNKS_DIR.exists() else []
        for jf in json_files:
            try:
                raw_list = json.loads(jf.read_text(encoding="utf-8"))
                if not isinstance(raw_list, list):
                    continue
                for item in raw_list:
                    cid = item.get("chunk_id")
                    if not cid or cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    loaded.append(item)
            except Exception as e:
                print(f"[Warnung] Konnte {jf.name} nicht laden: {e}", flush=True)

        if not loaded and BUNDLE_PATH.exists():
            try:
                bdata = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
                loaded = bdata.get("chunks", [])
            except Exception as e:
                print(f"[Warnung] Fallback-Bundle fehlgeschlagen: {e}", flush=True)

        self.chunks = loaded
        if self.chunks:
            word_corpus = [self._word_tokens(c.get("text_for_indexing", "")) for c in self.chunks]
            ngram_corpus = [self._char_ngrams(c.get("text_for_indexing", "")) for c in self.chunks]
            self.word_bm25 = BM25Okapi(word_corpus)
            self.ngram_bm25 = BM25Okapi(ngram_corpus)
        else:
            self.word_bm25 = None
            self.ngram_bm25 = None

        print(f"[OK] Live-Wissensbasis geladen: {len(self.chunks)} Chunks.", flush=True)
        return len(self.chunks)

    def get_inventory(self) -> List[Dict[str, Any]]:
        docs: Dict[str, Dict[str, Any]] = {}
        for ch in self.chunks:
            m = ch.get("metadata", {})
            did = ch.get("doc_id") or m.get("doc_id") or "UNBEKANNT"
            if did not in docs:
                docs[did] = {
                    "doc_id": did,
                    "title": m.get("title", ""),
                    "publisher": m.get("publisher", "Unbekannt"),
                    "category": m.get("category", "Allgemein"),
                    "district": m.get("district", "Hildesheim-Gesamt"),
                    "chunks": 0,
                    "valid_until": m.get("valid_until") or "Unbefristet",
                    "status": m.get("status", "unofficial"),
                    "barrier_free": bool(m.get("barrier_free_wheelchair", False)),
                    "service_languages": m.get("service_languages", ["de"]),
                    "phone": m.get("phone"),
                    "address": m.get("address"),
                }
            docs[did]["chunks"] += 1
        return list(docs.values())

    def search(
        self,
        german_query: str,
        top_k: int = 4,
        district: Optional[str] = None,
        barrier_free_only: bool = False,
        service_language: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], float]:
        if not self.chunks or self.word_bm25 is None or self.ngram_bm25 is None:
            return [], 0.0

        allowed_indices = []
        for idx, ch in enumerate(self.chunks):
            m = ch.get("metadata", {})
            if district and district.lower() not in str(m.get("district", "")).lower():
                continue
            if barrier_free_only and not m.get("barrier_free_wheelchair", False):
                continue
            if service_language:
                slangs = [s.lower() for s in m.get("service_languages", ["de"])]
                if service_language.lower() not in slangs:
                    continue
            allowed_indices.append(idx)

        if not allowed_indices:
            allowed_indices = list(range(len(self.chunks)))
        allowed_set = set(allowed_indices)

        q_words = self._word_tokens(german_query)
        q_ngrams = self._char_ngrams(german_query)
        if not q_words and not q_ngrams:
            return [], 0.0

        w_scores = self.word_bm25.get_scores(q_words) if q_words else [0.0] * len(self.chunks)
        n_scores = self.ngram_bm25.get_scores(q_ngrams) if q_ngrams else [0.0] * len(self.chunks)

        top_w = sorted(allowed_indices, key=lambda i: float(w_scores[i]), reverse=True)[:15]
        top_n = sorted(allowed_indices, key=lambda i: float(n_scores[i]), reverse=True)[:15]

        rrf: Dict[int, float] = {}
        for rank, idx in enumerate(top_w, start=1):
            if float(w_scores[idx]) > 0:
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
        for rank, idx in enumerate(top_n, start=1):
            if float(n_scores[idx]) > 0:
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)

        if not rrf:
            return [], 0.0

        candidates = [i for i in sorted(rrf.keys(), key=lambda i: rrf[i], reverse=True) if i in allowed_set][:8]
        scored: List[Dict[str, Any]] = []

        for idx in candidates:
            ch = self.chunks[idx]
            meta = ch.get("metadata", {})
            w_raw = max(0.0, float(w_scores[idx]))
            n_raw = max(0.0, float(n_scores[idx]))

            w_norm = 1.0 - math.exp(-w_raw / 4.5)
            n_norm = 1.0 - math.exp(-n_raw / 22.0)
            base_score = (0.65 * w_norm) + (0.35 * n_norm)

            boost = 0.03 if meta.get("status") == "official" else 0.0
            if meta.get("language_level") in ("easy", "simple"):
                boost += 0.02

            final_score = min(round(base_score + boost, 4), 1.0)
            scored.append({"chunk": ch, "score": final_score})

        scored.sort(key=lambda r: r["score"], reverse=True)
        top_hits = scored[:top_k]
        best_score = top_hits[0]["score"] if top_hits else 0.0
        return top_hits, best_score


# =====================================================================
# 5. BLACKLIST-WEB-FALLBACK TOOL (Offen, aber geschützt durch Blacklist)
# =====================================================================

def _load_blacklist() -> Tuple[List[str], List[str]]:
    if BLACKLIST_CFG_PATH.exists():
        try:
            cfg = json.loads(BLACKLIST_CFG_PATH.read_text(encoding="utf-8"))
            return cfg.get("blocked_domains", []), cfg.get("blocked_url_patterns", [])
        except Exception:
            pass
    return ["facebook.com", "instagram.com", "tiktok.com", "amazon.de"], ["/login", "/warenkorb"]


def _is_url_blacklisted(url: str) -> bool:
    low = url.lower()
    blocked_domains, blocked_patterns = _load_blacklist()
    host = urlparse(low).netloc.replace("www.", "")
    if any(bd in host for bd in blocked_domains):
        return True
    if any(bp in low for bp in blocked_patterns):
        return True
    return False


async def tool_search_and_fetch_web(query: str, direct_url: Optional[str] = None) -> Dict[str, Any]:
    """
    Offene Internet-Suche / Seitenabruf mit strikter Blacklist-Prüfung.
    Wird vom LLM NUR aufgerufen, wenn die eigene Hildesheim-Datenbank unter dem Schwellenwert lag.
    """
    headers = {"User-Agent": "Mozilla/5.0 (compatible; HOMIE-Hildesheim-Bot/2.0)"}

    if direct_url:
        if _is_url_blacklisted(direct_url):
            return {"error": f"URL '{direct_url}' ist durch die Blacklist gesperrt."}
        try:
            async with httpx.AsyncClient(timeout=12.0, follow_redirects=True, headers=headers) as client:
                r = await client.get(direct_url)
                r.raise_for_status()
                extracted = trafilatura.extract(r.text, include_comments=False) or ""
                return {
                    "source_type": "INTERNET_FALLBACK",
                    "mandatory_notice": (
                        "PFLICHT-HINWEIS: Sage der Person ausdrücklich, dass diese Information "
                        "aus dem Internet stammt und nicht aus der geprüften AWO-Datenbank."
                    ),
                    "url": direct_url,
                    "content": extracted[:2400],
                }
        except Exception as e:
            return {"error": f"Webseite konnte nicht abgerufen werden: {e}"}

    # DuckDuckGo HTML-Suche (kostenlos, ohne API-Key, Blacklist-gefiltert)
    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True, headers=headers) as client:
            resp = await client.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query, "kl": "de-de"},
            )
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            results = []
            for res_div in soup.select(".result")[:8]:
                link_el = res_div.select_one("a.result__a")
                snip_el = res_div.select_one(".result__snippet")
                if not link_el:
                    continue
                raw_href = str(link_el.get("href", ""))
                # DuckDuckGo Redirect-URL entpacken (?uddg=...)
                if "uddg=" in raw_href:
                    qs = parse_qs(urlparse(raw_href).query)
                    href = unquote(qs.get("uddg", [raw_href])[0])
                else:
                    href = raw_href

                if not href.startswith("http") or _is_url_blacklisted(href):
                    continue

                results.append(
                    {
                        "title": link_el.get_text(" ", strip=True),
                        "url": href,
                        "snippet": snip_el.get_text(" ", strip=True) if snip_el else "",
                    }
                )
                if len(results) >= 3:
                    break

            # Haupttext der ersten nicht-blockierten Seite kurz nachladen für bessere Fakten
            top_page_excerpt = ""
            if results:
                try:
                    page_r = await client.get(results[0]["url"], timeout=8.0)
                    if page_r.status_code == 200:
                        top_page_excerpt = (trafilatura.extract(page_r.text, include_comments=False) or "")[:1500]
                except Exception:
                    pass

            return {
                "source_type": "INTERNET_FALLBACK",
                "mandatory_notice": (
                    "PFLICHT-HINWEIS: Weise die Person in deiner Antwort ausdrücklich darauf hin, "
                    "dass diese Information aus dem Internet stammt und nicht aus deiner geprüften AWO-Datenbank."
                ),
                "results": results,
                "top_page_excerpt": top_page_excerpt,
            }
    except Exception as e:
        return {"error": f"Internetsuche fehlgeschlagen: {e}"}


# =====================================================================
# 6. MISTRAL API HELPER (STT + TOOL-CALLING AGENT)
# =====================================================================

async def _mistral_post(client: httpx.AsyncClient, path: str, **kwargs: Any) -> httpx.Response:
    if not MISTRAL_API_KEY:
        raise HTTPException(status_code=500, detail="MISTRAL_API_KEY ist in .env nicht gesetzt.")
    url = f"https://api.mistral.ai/v1/{path.lstrip('/')}"
    headers = kwargs.pop("headers", {})
    headers["Authorization"] = f"Bearer {MISTRAL_API_KEY}"

    for attempt in range(4):
        resp = await client.post(url, headers=headers, **kwargs)
        if resp.status_code == 429:
            await asyncio.sleep(1.2 * (attempt + 1))
            continue
        return resp
    raise HTTPException(status_code=429, detail="Mistral API Rate-Limit erreicht.")


async def mistral_transcribe(audio_bytes: bytes, filename: str) -> Tuple[str, str]:
    last_err = ""
    async with httpx.AsyncClient(timeout=35.0) as client:
        for stt_model in MISTRAL_STT_MODELS:
            if not stt_model:
                continue
            resp = await _mistral_post(
                client,
                "audio/transcriptions",
                files={"file": (filename, audio_bytes, "audio/wav")},
                data={"model": stt_model},
            )
            if resp.status_code == 200:
                data = resp.json()
                text = (data.get("text") or "").strip()
                raw_lang = (data.get("language") or "").strip().lower()
                return text, _normalize_lang(raw_lang, text)
            last_err = f"{stt_model}: HTTP {resp.status_code} {resp.text[:200]}"
            if resp.status_code in (400, 404):
                continue
            break
    raise HTTPException(status_code=502, detail=f"Mistral STT Fehler: {last_err}")


def _build_mistral_tools(enable_web: bool) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "search_hildesheim_knowledge",
                "description": (
                    "PRIMÄRES WERKZEUG: Durchsucht die geprüfte, offizielle AWO- & Quartiers-Datenbank "
                    "für Hildesheim (Pflege, Beratung, Senioren, Migration, Kontakte, Öffnungszeiten). "
                    "Muss bei jeder fachlichen oder lokalen Frage ZUERST aufgerufen werden! "
                    "Übergib 'german_query' immer auf DEUTSCH."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "german_query": {
                            "type": "string",
                            "description": "Präzise deutsche Suchanfrage mit relevanten Stichworten.",
                        },
                        "district": {
                            "type": "string",
                            "description": "Optionaler Hildesheimer Stadtteil (z. B. Nordstadt, Moritzberg).",
                        },
                        "barrier_free_only": {
                            "type": "boolean",
                            "description": "True, wenn ausdrücklich nach rollstuhlgerechten/barrierefreien Angeboten gefragt wird.",
                        },
                        "service_language": {
                            "type": "string",
                            "description": "Optionaler Sprachcode (tr, ar, uk, ru, en), falls Vor-Ort-Beratung in dieser Sprache gesucht wird.",
                        },
                    },
                    "required": ["german_query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_hildesheim_facilities",
                "description": (
                    "Listet strukturierte Einrichtungen & Dokumente aus der lokalen Datenbank nach "
                    "Kategorie, Stadtteil oder Barrierefreiheit auf (z. B. für Übersichtsfragen)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string", "description": "Optional, z. B. Pflege, Mobilität, Beratung."},
                        "district": {"type": "string", "description": "Optionaler Stadtteil in Hildesheim."},
                        "barrier_free_only": {"type": "boolean"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_current_datetime",
                "description": "Liefert das aktuelle Datum, den Wochentag und die Uhrzeit in Hildesheim (z. B. um zu prüfen, ob eine Stelle gerade geöffnet hat).",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]

    if enable_web:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "search_and_fetch_web",
                    "description": (
                        "FALLBACK-WERKZEUG (INTERNET): Darf NUR aufgerufen werden, NACHDEM "
                        "search_hildesheim_knowledge 'passed_threshold: false' zurückgegeben hat oder "
                        "keine Antwort in der eigenen Datenbank lag! Blockiert automatisch ungeeignete "
                        "Seiten per Blacklist. Wenn du dieses Tool nutzt, MUSST du dem Nutzer sagen, "
                        "dass die Info aus dem Internet stammt."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Suchanfrage für das Internet (am besten auf Deutsch mit Ortsbezug Hildesheim).",
                            },
                            "direct_url": {
                                "type": "string",
                                "description": "Optional: direkte URL einer Webseite, die ausgelesen werden soll.",
                            },
                        },
                        "required": ["query"],
                    },
                },
            }
        )
    return tools


def _normalize_lang(raw_lang: str, text: str) -> str:
    mapping = {
        "de": "de", "german": "de", "deu": "de",
        "en": "en", "english": "en", "eng": "en",
        "tr": "tr", "turkish": "tr", "tur": "tr",
        "ar": "ar", "arabic": "ar", "ara": "ar",
        "uk": "uk", "ukrainian": "uk", "ukr": "uk",
        "ru": "ru", "russian": "ru", "rus": "ru",
    }
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar"
    if re.search(r"[\u0400-\u04FF]", text):
        return "uk" if re.search(r"[іїєґІЇЄҐ]", text) else "ru"
    if raw_lang in mapping:
        return mapping[raw_lang]
    if len(text.split()) >= 3:
        try:
            d = str(detect(text))
            if d in mapping:
                return mapping[d]
        except LangDetectException:
            pass
    return "de"


def _extract_robot_tags(raw_text: str) -> Tuple[str, str, str]:
    """Extrahiert optionales Steuer-Tag [ROBOT:emotion|gesture] am Ende der LLM-Antwort."""
    emotion = "happy"
    gesture = "explain"
    match = re.search(r"\[ROBOT:(\w+)\|(\w+)\]\s*$", raw_text.strip(), re.IGNORECASE)
    if match:
        cand_em = match.group(1).lower()
        cand_ge = match.group(2).lower()
        if cand_em in ("happy", "neutral", "sad"):
            emotion = cand_em
        if cand_ge in ("welcome", "nod", "explain", "empathy", "idle"):
            gesture = cand_ge
        raw_text = raw_text[: match.start()].strip()
    return raw_text, emotion, gesture


def _apply_post_filters(text: str, lang: str) -> str:
    cleaned = text.replace("·", "")
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[*_#`~\[\]()<>|]", " ", cleaned)
    if lang == "de":
        for pattern, replacement in ANTI_DISCRIMINATION_MAP.items():
            cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


async def generate_edge_tts_base64(text: str, lang: str, speed_pct: int = -12) -> Optional[str]:
    if not text:
        return None
    voice = EDGE_TTS_VOICES.get(lang, "de-DE-KatjaNeural")
    try:
        comm = edge_tts.Communicate(text=text, voice=voice, rate=f"{speed_pct:+d}%")
        audio_chunks: List[bytes] = []
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                audio_data = chunk.get("data")
                if isinstance(audio_data, bytes):
                    audio_chunks.append(audio_data)
        if audio_chunks:
            return base64.b64encode(b"".join(audio_chunks)).decode("ascii")
    except Exception as e:
        print(f"[WARNUNG] edge-tts fehlgeschlagen: {e}", flush=True)
    return None


# =====================================================================
# 7. SESSION-GEDÄCHTNIS, QR-SPEICHER & LOGGING
# =====================================================================

_SESSIONS: Dict[str, Tuple[float, List[Dict[str, str]]]] = {}
_CONTACT_CARDS: Dict[str, Tuple[float, Dict[str, str]]] = {}


def get_session_history(session_id: str) -> List[Dict[str, str]]:
    now = time.time()
    entry = _SESSIONS.get(session_id)
    if not entry or (now - entry[0]) > 90.0:
        _SESSIONS.pop(session_id, None)
        return []
    return list(entry[1])


def append_session_turn(session_id: str, user_text: str, bot_text: str) -> None:
    hist = get_session_history(session_id)
    hist.append({"role": "user", "content": user_text})
    hist.append({"role": "assistant", "content": bot_text})
    _SESSIONS[session_id] = (time.time(), hist[-6:])


def register_short_qr_card(card: Optional[Dict[str, str]]) -> Optional[str]:
    if not ENABLE_QR_URL or not card:
        return None
    code = secrets.token_hex(2).upper()
    _CONTACT_CARDS[code] = (time.time(), card)
    now = time.time()
    for k in [k for k, (ts, _) in _CONTACT_CARDS.items() if now - ts > 900]:
        _CONTACT_CARDS.pop(k, None)
    return f"{PUBLIC_BASE_URL.upper()}/C/{code}"


def append_interaction_log(entry: Dict[str, Any]) -> None:
    try:
        with open(INTERACTION_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


# =====================================================================
# 8. FASTAPI APP, INSTANZEN & ENDPUNKTE
# =====================================================================

app = FastAPI(
    title="HOMIE Production Server (Mistral Tool-Calling + Live-ETL)",
    version="3.0.0",
)

store = LiveHybridStore()
quality_pipeline = QualityGatePipeline()
doc_extractor = DocumentExtractor()
doc_transformer = DocumentTransformer()


def verify_robot_key(x_api_key: str = Header(default="")) -> None:
    if x_api_key != ROBOT_API_KEY:
        raise HTTPException(status_code=401, detail="Ungültiger X-API-Key.")


def verify_admin_key(x_admin_key: str = Header(default="")) -> None:
    if x_admin_key != ADMIN_API_KEY:
        raise HTTPException(status_code=401, detail="Ungültiger X-Admin-Key.")


class TextTestRequest(BaseModel):
    text: str
    session_id: str = "admin-ui-01"
    language_override: Optional[str] = None


class RobotConverseResponse(BaseModel):
    transcript: str
    language: str
    response_mode: str  # "rag_database", "internet_fallback", "smalltalk", "safety_guard"
    used_internet: bool = False
    best_score: float = 0.0
    tools_called: List[str] = Field(default_factory=list)
    sources_used: List[Dict[str, Any]] = Field(default_factory=list)
    answer_text: str
    tts_mode: str  # "acapela" oder "audio"
    acapela_text: Optional[str] = None
    audio_base64: Optional[str] = None
    emotion: str = "happy"   # happy, neutral, sad
    gesture: str = "explain" # welcome, nod, explain, empathy, idle
    is_sensitive_topic: bool = False
    short_qr_url: Optional[str] = None
    latency_ms: float = 0.0


@app.get("/health")
async def health():
    cfg = load_runtime_config()
    return {
        "status": "healthy",
        "chunks_loaded": len(store.chunks),
        "documents_loaded": len(store.get_inventory()),
        "mistral_key_set": bool(MISTRAL_API_KEY),
        "chat_model": cfg.mistral_chat_model,
        "score_threshold": cfg.score_threshold,
        "web_fallback_enabled": cfg.enable_web_fallback,
        "acapela_langs": sorted(NAVEL_ACAPELA_LANGS),
    }


@app.get("/c/{code}", response_class=HTMLResponse)
@app.get("/C/{code}", response_class=HTMLResponse)
async def show_contact_card(code: str):
    entry = _CONTACT_CARDS.get(code.upper())
    if not entry:
        return HTMLResponse("<h2>Kontaktkarte abgelaufen.</h2>", status_code=404)
    c = entry[1]
    return HTMLResponse(
        f"""<!DOCTYPE html><html lang="de"><head><meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <title>{html.escape(c.get('title', 'HOMIE Kontakt'))}</title>
        <style>body{{font-family:system-ui,sans-serif;max-width:480px;margin:2rem auto;padding:1.2rem;line-height:1.6}}
        .card{{border:2px solid #2563eb;border-radius:12px;padding:1.2rem;background:#f8fafc}}</style></head>
        <body><div class="card"><h2>{html.escape(c.get('title', 'Beratungsstelle Hildesheim'))}</h2>
        <p><strong>Telefon:</strong> {html.escape(c.get('phone') or 'siehe Einrichtung')}</p>
        <p><strong>Adresse:</strong> {html.escape(c.get('address') or 'Hildesheim')}</p>
        <p>{html.escape(c.get('note') or '')}</p></div></body></html>"""
    )


# ---------------------------------------------------------------------
# KERNLOGIK: MISTRAL TOOL-CALLING AGENT
# ---------------------------------------------------------------------

async def _run_mistral_agent_turn(
    transcript: str, lang: str, session_id: str, t0: float
) -> RobotConverseResponse:
    cfg = load_runtime_config()
    print(f"\n🎙️ [EINGANG | {lang.upper()}] \"{transcript}\"", flush=True)

    if not transcript.strip():
        return RobotConverseResponse(
            transcript="", language=lang, response_mode="empty", answer_text="",
            tts_mode="acapela", emotion="neutral", gesture="idle",
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    # 1. Deterministischer Safety-Guard VOR dem LLM
    crisis_hit, addiction_note = check_safety_guard(transcript, lang)
    if crisis_hit is not None:
        _SESSIONS.pop(session_id, None)
        qr_url = register_short_qr_card(crisis_hit.get("card"))
        res = await _build_tts_response(
            transcript=transcript, lang=lang, response_mode="safety_guard",
            used_internet=False, best_score=1.0, tools_called=["safety_guard"],
            sources_used=[], answer_text=crisis_hit["answer_text"],
            emotion=crisis_hit["emotion"], gesture=crisis_hit["gesture"],
            is_sensitive=True, qr_url=qr_url, cfg=cfg, t0=t0,
        )
        _log_turn(session_id, res)
        return res

    is_sensitive = any(kw in transcript.lower() for kw in SENSITIVE_TOPICS)
    lang_name = LANGUAGE_NAMES.get(lang, "Deutsch")
    level_hint = {
        "easy": "Nutze Leichte Sprache: sehr kurze Hauptsätze, ein Gedanke pro Satz, keine Fremdwörter.",
        "simple": "Nutze klare, einfache Alltagssprache ohne Behördendeutsch.",
        "standard": "Nutze höfliche, klare Standardsprache.",
    }.get(cfg.language_level, "Nutze klare, einfache Alltagssprache.")

    system_prompt = (
        "Du bist HOMIE, ein herzlicher, wertschätzender sozialer Roboter der AWO für Pflege- und Versorgungsberatung in Hildesheim.\n"
        "DEIN WERKZEUG-WORKFLOW (STRIKT EINHALTEN):\n"
        "1. PRIMÄR EIGENE DATENBANK: Bei jeder Frage zu Pflege, Versorgung, Beratung, Einrichtungen, Kontakten oder Angeboten "
        "in Hildesheim rufe IMMER ZUERST 'search_hildesheim_knowledge' (mit deutscher Suchanfrage) auf.\n"
        "2. INTERNET-FALLBACK NUR BEI BEDARF: Nur wenn 'search_hildesheim_knowledge' 'passed_threshold: false' liefert oder "
        "die gesuchte Information nicht in den gefundenen Chunks steht, darfst du 'search_and_fetch_web' aufrufen.\n"
        "3. TRANSPARENZ-PFLICHT BEI INTERNET: Wenn deine Antwort auf 'search_and_fetch_web' basiert, MUSST du der Person klar sagen, "
        "dass diese Information aus dem Internet stammt (und nicht aus deiner geprüften AWO-Datenbank)!\n"
        "4. SMALLTALK & ALLGEMEINWISSEN: Begrüßungen ('Hallo', 'Wie geht es dir?') oder simples Allgemeinwissen darfst du direkt "
        "und herzlich beantworten, ohne erst ein Tool zu starten.\n"
        "5. GESPROCHENE SPRACHE & ROGERS/MI-TONALITÄT:\n"
        f"   - {level_hint}\n"
        f"   - Maximal {cfg.max_sentences} kurze, gut vorlesbare Sätze. Keine Aufzählungszeichen, Sternchen oder URLs.\n"
        "   - Begegnung auf Augenhöhe, empathisch und ermutigend (Carl Rogers / Motivational Interviewing).\n"
        f"   - Antworte vollständig und natürlich in der Sprache: {lang_name}.\n"
        "6. ROBOTER-STEUERUNG: Hänge ganz ans Ende deiner Antwort genau ein Steuer-Tag im Format [ROBOT:emotion|gesture] an.\n"
        "   - emotion: happy, neutral oder sad\n"
        "   - gesture: welcome (Begrüßung), nod (Bestätigung/Zuhören), explain (Erklären), empathy (Mitgefühl), idle (ruhig)\n"
        f"{cfg.custom_system_hint}"
    )

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    messages.extend(get_session_history(session_id))
    messages.append({"role": "user", "content": transcript})

    tools = _build_mistral_tools(enable_web=cfg.enable_web_fallback)
    tools_called: List[str] = []
    sources_used: List[Dict[str, Any]] = []
    best_score = 0.0
    used_internet = False
    rag_passed = False
    top_qr_card: Optional[Dict[str, str]] = None
    final_raw_text = ""

    async with httpx.AsyncClient(timeout=45.0) as client:
        for _step in range(4):
            resp = await _mistral_post(
                client,
                "chat/completions",
                json={
                    "model": cfg.mistral_chat_model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": 0.15,
                    "max_tokens": 500,
                },
            )
            if resp.status_code >= 400:
                raise HTTPException(status_code=502, detail=f"Mistral Chat Fehler ({resp.status_code}): {resp.text[:250]}")

            msg = resp.json()["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []

            if not tool_calls:
                content = msg.get("content") or ""
                if isinstance(content, list):
                    content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
                final_raw_text = str(content).strip()
                break

            # Assistant-Nachricht mit Tool-Calls an Historie anfügen
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": tool_calls,
                }
            )

            # Alle angeforderten Tools ausführen
            for tc in tool_calls:
                tc_id = tc["id"]
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    args = {}

                tools_called.append(f"{fn_name}({json.dumps(args, ensure_ascii=False)[:80]})")
                print(f"🛠️ [TOOL-CALL] {fn_name} -> {args}", flush=True)

                if fn_name == "search_hildesheim_knowledge":
                    hits, score = store.search(
                        german_query=str(args.get("german_query") or transcript),
                        top_k=4,
                        district=args.get("district"),
                        barrier_free_only=bool(args.get("barrier_free_only", False)),
                        service_language=args.get("service_language"),
                    )
                    best_score = max(best_score, score)
                    passed = bool(hits and score >= cfg.score_threshold)
                    if passed:
                        rag_passed = True
                    formatted_hits = []
                    for h in hits:
                        ch = h["chunk"]
                        m = ch.get("metadata", {})
                        formatted_hits.append(
                            {
                                "score": h["score"],
                                "title": m.get("title"),
                                "publisher": m.get("publisher"),
                                "district": m.get("district"),
                                "phone": m.get("phone"),
                                "address": m.get("address"),
                                "opening_hours": m.get("opening_hours"),
                                "text": ch.get("text_raw", "")[:900],
                            }
                        )
                    sources_used = formatted_hits[:3]
                    if passed and formatted_hits and (formatted_hits[0].get("phone") or formatted_hits[0].get("address")):
                        top_qr_card = {
                            "title": str(formatted_hits[0].get("title") or "Beratungsstelle Hildesheim"),
                            "phone": str(formatted_hits[0].get("phone") or ""),
                            "address": str(formatted_hits[0].get("address") or ""),
                            "note": f"Sprechzeiten: {formatted_hits[0].get('opening_hours') or 'siehe Quelle'}",
                        }
                    tool_result: Any = {
                        "passed_threshold": passed,
                        "best_score": score,
                        "threshold": cfg.score_threshold,
                        "web_fallback_allowed": (not passed) and cfg.enable_web_fallback,
                        "results": formatted_hits if passed else [],
                    }

                elif fn_name == "list_hildesheim_facilities":
                    inv = store.get_inventory()
                    cat = str(args.get("category") or "").lower()
                    dist = str(args.get("district") or "").lower()
                    bf = bool(args.get("barrier_free_only", False))
                    filtered = [
                        d for d in inv
                        if (not cat or cat in str(d.get("category", "")).lower() or cat in str(d.get("title", "")).lower())
                        and (not dist or dist in str(d.get("district", "")).lower())
                        and (not bf or d.get("barrier_free"))
                    ]
                    tool_result = {"count": len(filtered), "facilities": filtered[:12]}

                elif fn_name == "get_current_datetime":
                    now_de = datetime.now(ZoneInfo("Europe/Berlin"))
                    weekdays = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
                    tool_result = {
                        "date": now_de.strftime("%Y-%m-%d"),
                        "weekday": weekdays[now_de.weekday()],
                        "time": now_de.strftime("%H:%M Uhr"),
                        "location": "Hildesheim, Deutschland",
                    }

                elif fn_name == "search_and_fetch_web":
                    if not cfg.enable_web_fallback:
                        tool_result = {"error": "Internetsuche ist aktuell in der Konfiguration deaktiviert."}
                    else:
                        used_internet = True
                        tool_result = await tool_search_and_fetch_web(
                            query=str(args.get("query") or transcript),
                            direct_url=args.get("direct_url"),
                        )
                else:
                    tool_result = {"error": f"Unbekanntes Tool: {fn_name}"}

                messages.append(
                    {
                        "role": "tool",
                        "name": fn_name,
                        "tool_call_id": tc_id,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

    clean_raw, emotion, gesture = _extract_robot_tags(final_raw_text)
    answer = _apply_post_filters(clean_raw, lang)
    if addiction_note and lang == "de":
        answer = f"{answer} {addiction_note}"

    if used_internet:
        response_mode = "internet_fallback"
    elif rag_passed:
        response_mode = "rag_database"
    else:
        response_mode = "smalltalk"

    append_session_turn(session_id, transcript, answer)
    qr_url = register_short_qr_card(top_qr_card)

    res = await _build_tts_response(
        transcript=transcript, lang=lang, response_mode=response_mode,
        used_internet=used_internet, best_score=best_score, tools_called=tools_called,
        sources_used=sources_used, answer_text=answer, emotion="neutral" if is_sensitive else emotion,
        gesture=gesture, is_sensitive=is_sensitive, qr_url=qr_url, cfg=cfg, t0=t0,
    )
    _log_turn(session_id, res)
    return res


async def _build_tts_response(
    transcript: str, lang: str, response_mode: str, used_internet: bool,
    best_score: float, tools_called: List[str], sources_used: List[Dict[str, Any]],
    answer_text: str, emotion: str, gesture: str, is_sensitive: bool,
    qr_url: Optional[str], cfg: RuntimeConfig, t0: float,
) -> RobotConverseResponse:
    if lang in NAVEL_ACAPELA_LANGS and lang in ACAPELA_LANG_TAGS:
        tag = ACAPELA_LANG_TAGS[lang]
        return RobotConverseResponse(
            transcript=transcript, language=lang, response_mode=response_mode,
            used_internet=used_internet, best_score=best_score, tools_called=tools_called,
            sources_used=sources_used, answer_text=answer_text, tts_mode="acapela",
            acapela_text=f"<lang,{tag}><rspd,{cfg.tts_speed_acapela}>{answer_text}",
            audio_base64=None, emotion=emotion, gesture=gesture,
            is_sensitive_topic=is_sensitive, short_qr_url=qr_url,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    audio_b64 = await generate_edge_tts_base64(answer_text, lang, speed_pct=cfg.tts_speed_edge_pct)
    return RobotConverseResponse(
        transcript=transcript, language=lang, response_mode=response_mode,
        used_internet=used_internet, best_score=best_score, tools_called=tools_called,
        sources_used=sources_used, answer_text=answer_text, tts_mode="audio",
        acapela_text=None, audio_base64=audio_b64, emotion=emotion, gesture=gesture,
        is_sensitive_topic=is_sensitive, short_qr_url=qr_url,
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


def _log_turn(session_id: str, res: RobotConverseResponse) -> None:
    print(
        f"🤖 [AUSGANG | {res.response_mode} | Score={res.best_score:.2f} | Mimik={res.emotion}/{res.gesture} | {res.latency_ms}ms] {res.answer_text}",
        flush=True,
    )
    append_interaction_log(
        {
            "timestamp": datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d %H:%M:%S"),
            "session_id": session_id,
            "lang": res.language,
            "mode": res.response_mode,
            "used_internet": res.used_internet,
            "best_score": res.best_score,
            "tools": res.tools_called,
            "emotion": res.emotion,
            "gesture": res.gesture,
            "latency_ms": res.latency_ms,
            "transcript": res.transcript,
            "answer": res.answer_text,
        }
    )


# ---------------------------------------------------------------------
# ROBOTER VOICE- & TEXT-ENDPUNKTE
# ---------------------------------------------------------------------

@app.post("/api/v1/robot/converse", response_model=RobotConverseResponse, dependencies=[Depends(verify_robot_key)])
async def robot_converse(
    audio_file: UploadFile = File(...),
    session_id: str = Form(default="navel-hildesheim-01"),
    language_override: Optional[str] = Form(default=None),
) -> RobotConverseResponse:
    t0 = time.perf_counter()
    audio_bytes = await audio_file.read()
    if len(audio_bytes) < 1000:
        raise HTTPException(status_code=400, detail="Audiodatei zu kurz.")
    transcript, detected_lang = await mistral_transcribe(audio_bytes, audio_file.filename or "speech.wav")
    lang = language_override.strip().lower() if language_override else detected_lang
    return await _run_mistral_agent_turn(transcript, lang, session_id, t0)


@app.post("/api/v1/robot/converse-text", response_model=RobotConverseResponse, dependencies=[Depends(verify_robot_key)])
async def robot_converse_text(req: TextTestRequest) -> RobotConverseResponse:
    t0 = time.perf_counter()
    lang = req.language_override.strip().lower() if req.language_override else _normalize_lang("", req.text)
    return await _run_mistral_agent_turn(req.text, lang, req.session_id, t0)


# ---------------------------------------------------------------------
# ADMIN-ENDPUNKTE (Für die Gradio-UI: Quality-Gate, ETL, Config, Logs)
# ---------------------------------------------------------------------

def _existing_hashes() -> List[str]:
    hashes = []
    for ch in store.chunks:
        h = ch.get("metadata", {}).get("content_hash_sha256")
        if h and h not in hashes:
            hashes.append(h)
    return hashes


async def _run_local_quality_and_etl(
    raw_text: str, title: str, source_path_or_url: str,
    publisher: Optional[str], doc_date: Optional[date], valid_until: Optional[date],
    use_llm_enrichment: bool, crawled_sub_urls: Optional[List[str]] = None,
) -> ETLProcessResponse:
    req = QualityInspectionRequest(
        raw_text=raw_text, title=title, source_url_or_path=source_path_or_url,
        publisher=publisher, document_date=doc_date, valid_until=valid_until,
        existing_hashes=_existing_hashes(),
    )
    report = quality_pipeline.inspect_document(req)
    if not report.approved_for_ingestion:
        q_file = QUARANTINE_DIR / f"{report.audit_id}_REJECTED.json"
        q_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return ETLProcessResponse(
            success=False,
            status_message=f"Blockiert durch Quality-Gate: {'; '.join(report.blocking_reasons)}",
            audit_report=report, quarantine_path=str(q_file), chunks=[],
            crawled_sub_urls=crawled_sub_urls or [],
        )

    cleaned_text, glossary_notes, glossary_kw = doc_transformer.clean_and_standardize_text(report.sanitized_text)
    meta = report.extracted_metadata
    for kw in glossary_kw:
        if kw not in meta.multilingual_keywords:
            meta.multilingual_keywords.append(kw)
    meta = await doc_transformer.enrich_metadata(cleaned_text, meta, use_llm=use_llm_enrichment)
    report.extracted_metadata = meta

    chunks = doc_transformer.create_semantic_chunks(cleaned_text, meta, glossary_notes)
    out_path = PROCESSED_CHUNKS_DIR / f"{meta.doc_id}.json"
    out_path.write_text(
        json.dumps([c.model_dump(mode="json") for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Sofortiger Live-Hot-Reload für den Roboter!
    total = store.reload()
    return ETLProcessResponse(
        success=True,
        status_message=f"Freigegeben & sofort live für Navel! {len(chunks)} Chunks erzeugt (Gesamt: {total}).",
        audit_report=report, chunks=chunks, crawled_sub_urls=crawled_sub_urls or [],
    )


@app.post("/api/v1/admin/ingest-file", response_model=ETLProcessResponse, dependencies=[Depends(verify_admin_key)])
async def admin_ingest_file(
    file: UploadFile = File(...),
    publisher: Optional[str] = Form(default=None),
    valid_until: Optional[date] = Form(default=None),
    use_llm_enrichment: bool = Form(default=True),
) -> ETLProcessResponse:
    safe_name = Path(file.filename or "upload.txt").name
    saved_path = RAW_INBOX_DIR / safe_name
    with open(saved_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)
    raw_text, doc_date, title, auto_pub, auto_valid = doc_extractor.extract_from_file(saved_path)
    return await _run_local_quality_and_etl(
        raw_text=raw_text, title=title, source_path_or_url=str(saved_path),
        publisher=(publisher.strip() if publisher and publisher.strip() else auto_pub),
        doc_date=doc_date, valid_until=(valid_until or auto_valid),
        use_llm_enrichment=use_llm_enrichment,
    )


@app.post("/api/v1/admin/ingest-url", response_model=ETLProcessResponse, dependencies=[Depends(verify_admin_key)])
async def admin_ingest_url(req: ScrapeUrlRequest) -> ETLProcessResponse:
    scraped_text, page_title, sub_urls, auto_pub, auto_valid = await doc_extractor.scrape_url_with_depth(
        start_url=req.url, follow_depth_1=req.follow_links_depth_1
    )
    eff_pub = req.publisher.strip() if (req.publisher and req.publisher.strip()) else auto_pub
    return await _run_local_quality_and_etl(
        raw_text=scraped_text, title=page_title, source_path_or_url=req.url,
        publisher=eff_pub, doc_date=date.today(), valid_until=(req.valid_until or auto_valid),
        use_llm_enrichment=req.use_llm_enrichment, crawled_sub_urls=sub_urls,
    )


@app.get("/api/v1/admin/inventory", dependencies=[Depends(verify_admin_key)])
async def admin_inventory():
    return {"total_chunks": len(store.chunks), "documents": store.get_inventory()}


@app.post("/api/v1/admin/reload-db", dependencies=[Depends(verify_admin_key)])
async def admin_reload_db():
    total = store.reload()
    return {"success": True, "total_chunks": total}


@app.get("/api/v1/admin/config", response_model=RuntimeConfig, dependencies=[Depends(verify_admin_key)])
async def admin_get_config():
    return load_runtime_config()


@app.post("/api/v1/admin/config", response_model=RuntimeConfig, dependencies=[Depends(verify_admin_key)])
async def admin_set_config(cfg: RuntimeConfig):
    save_runtime_config(cfg)
    return cfg


@app.get("/api/v1/admin/logs", dependencies=[Depends(verify_admin_key)])
async def admin_get_logs(limit: int = 40):
    if not INTERACTION_LOG_PATH.exists():
        return {"logs": []}
    lines = INTERACTION_LOG_PATH.read_text(encoding="utf-8").splitlines()
    parsed = []
    for line in reversed(lines[-limit:]):
        try:
            parsed.append(json.loads(line))
        except Exception:
            continue
    return {"logs": parsed}