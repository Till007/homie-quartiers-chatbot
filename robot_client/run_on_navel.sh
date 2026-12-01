#!/usr/bin/env bash
# Startet den HOMIE-Client auf dem Navel-Roboter. Beim ersten Start wird alles eingerichtet.
#
#   bash run_on_navel.sh                 Client starten
#   bash run_on_navel.sh --check         Selbsttest ausführen
#   bash run_on_navel.sh --list-devices  Mikrofone anzeigen
#
# Es wird nichts mit sudo installiert. Optional: HOMIE_PYTHON=/pfad/zu/python

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

fail() {
    echo "[FEHLER] $*" >&2
    exit 2
}

# 1. Konfiguration. robot.env wird nur gelesen und nicht als Skript ausgeführt.
if [ ! -f robot.env ]; then
    cp robot.env.example robot.env
    chmod 600 robot.env
    fail "robot.env wurde angelegt. Bitte ausfüllen (nano robot.env) und das Skript erneut starten."
fi
chmod 600 robot.env

read_setting() {
    local value
    value="$(sed -n "s/^[[:space:]]*$1[[:space:]]*=//p" robot.env | tail -n 1 | tr -d '\r')"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    value="${value#[\"\']}"
    value="${value%[\"\']}"
    printf '%s' "$value"
}

for name in HOMIE_SERVER_URL ROBOT_API_KEY HOMIE_INPUT_DEVICE; do
    value="$(read_setting "$name")"
    if [ -n "$value" ]; then
        export "$name=$value"
    fi
done

# 2. Python-Umgebung suchen, in der das Navel-SDK verfügbar ist.
has_navel() {
    "$1" -c 'import navel' >/dev/null 2>&1
}

PYTHON=""
for candidate in "${HOMIE_PYTHON:-}" "$PWD/.venv/bin/python" "$HOME/venv/bin/python"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ] && has_navel "$candidate"; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    command -v python3 >/dev/null || fail "python3 wurde nicht gefunden."
    has_navel python3 || fail "Das Navel-SDK wurde nicht gefunden. Läuft das Skript auf dem Roboter? Sonst HOMIE_PYTHON auf das passende Python setzen."
    echo "Lege Python-Umgebung mit Zugriff auf das Navel-SDK an..."
    python3 -m venv --system-site-packages .venv || fail "Die Python-Umgebung konnte nicht angelegt werden."
    PYTHON="$PWD/.venv/bin/python"
    has_navel "$PYTHON" || fail "Das Navel-SDK ist in der neuen Umgebung nicht verfügbar. Bitte HOMIE_PYTHON setzen."
fi

"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 9))' \
    || fail "Python 3.9 oder neuer wird benötigt, gefunden: $("$PYTHON" --version 2>&1)"
echo "Python: $PYTHON ($("$PYTHON" --version 2>&1))"

# 3. Nur fehlende Pakete installieren.
if ! "$PYTHON" -c 'import httpx, numpy, pyaudio' >/dev/null 2>&1; then
    echo "Installiere fehlende Pakete..."
    "$PYTHON" -m pip install -r requirements-navel.txt \
        || fail "Installation fehlgeschlagen. Der Roboter braucht dafür Internet. Scheitert nur PyAudio, fehlen meist die PortAudio-Entwicklerdateien (Debian/Ubuntu: portaudio19-dev)."
    "$PYTHON" -c 'import httpx, numpy, pyaudio' || fail "Die Pakete lassen sich nicht laden (siehe oben)."
fi

# 4. Starten. exec gibt Strg+C direkt an den Client weiter.
export PYTHONUTF8=1
exec "$PYTHON" homie_navel_app.py "$@"
