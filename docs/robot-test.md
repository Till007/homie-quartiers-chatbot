# HOMIE auf dem Navel-Roboter testen

> **Sperre: noch kein Test mit Betroffenen.** Zuerst müssen die [offenen Punkte beim Krisenschutz](#krisenschutz-vor-tests-mit-betroffenen-klären) geklärt sein. Bis dahin testet nur das Projektteam, und zwar mit erfundenen Fragen.

## Aufbau

```
Navel-Roboter                     Laptop im selben WLAN             Internet
robot_client/           HTTP      server_runtime/        HTTPS
Mikrofon, Sprechen,  <-------->   Krisenschutz,       <-------->   Groq: Spracherkennung, Antworten
Mimik, MP3-Ausgabe    Port 8080   Wissenssuche                     Microsoft (edge-tts): MP3-Stimmen
```

- Auf jedem Gerät läuft **ein** Programm. Ollama, Gradio und die Dienste auf den Ports 8001–8005 sind dafür nicht nötig. `start_dev_stack.ps1` dient weiterhin der Dokumentenpflege.
- Der Roboter spricht nur mit dem Laptop. Der Groq-Key bleibt auf dem Laptop.
- DE und EN spricht der Roboter mit Acapela und Lippenbewegung. TR, AR, UK und RU laufen als MP3 **ohne Lippenbewegung**.

## Datenschutz und Netzwerk

- Sprachaufnahmen, Fragen und der Gesprächsverlauf gehen an Groq. Antworttexte, die als MP3 ausgegeben werden, gehen an Microsoft. Alle Beteiligten vorher informieren und keine echten Personen- oder Gesundheitsdaten nennen.
- Fragen und Antworten stehen im Klartext in den Fenstern von Server und Client. Beim Vorführen und bei Screenshots daran denken.
- Roboter und Laptop kommunizieren über unverschlüsseltes HTTP. Deshalb nur ein vertrauenswürdiges privates WLAN nutzen, **kein eduroam und kein Gäste-WLAN**.
- Die Client-Trennung („Client Isolation“) im WLAN muss ausgeschaltet sein. Laptop und Roboter brauchen Internet. Der Roboter braucht es mindestens für die erste Einrichtung, falls Pakete fehlen.
- `.env` und `robot.env` enthalten Zugangsdaten. Beide werden von Git ignoriert und gehören nicht in Chats oder Screenshots.

## Ablauf (etwa 30–45 Minuten)

### 1. Laptop vorbereiten

Im Projektordner in PowerShell:

```powershell
.\start_robot_server.ps1 -Simulate
```

Falls Windows das Skript blockiert, einmal für dieses Fenster freigeben:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Beim ersten Start installiert das Skript die fehlenden Pakete, legt `.env` an und erzeugt einen `ROBOT_API_KEY`. Danach stoppt es, weil der Groq-Key noch fehlt:

1. `notepad .env` öffnen, bei `GROQ_API_KEY=` den Key eintragen und speichern.
2. `.\start_robot_server.ps1 -Simulate` noch einmal starten und eine Frage ins Laptop-Mikrofon sprechen.
3. Erscheint eine passende Antwort, mit Strg+C beenden. Am Laptop erscheinen DE und EN nur als Text. Die anderen Sprachen sind auch zu hören.

### 2. Server für den Roboter starten

1. Laptop und Roboter mit demselben WLAN verbinden. In den Windows-Einstellungen für dieses WLAN das Profil **„Privates Netzwerk“** wählen.
2. Den Server starten und das Fenster offen lassen:

   ```powershell
   .\start_robot_server.ps1
   ```

   Das Skript zeigt die möglichen Adressen des Laptops an.
3. Falls Windows nach der Firewall fragt, Python **nur für private Netzwerke** zulassen.
4. Die Verbindung **vom Roboter aus** prüfen. Dazu per SSH anmelden. Die IP steht im Navel Control Studio, das Passwort im Handbuch:

   ```powershell
   ssh navel@<ROBOTER-IP>
   ```

   Danach auf dem Roboter:

   ```bash
   curl http://<LAPTOP-IP>:8080/health
   ```

   Erwartet werden `"status":"healthy"` und `"chunks_loaded":262`. Kommt keine Antwort, siehe [Fehlerhilfe](#fehlerhilfe).

### 3. Client auf den Roboter kopieren und einrichten

In einem zweiten PowerShell-Fenster im Projektordner. Derselbe Befehl dient auch für spätere Updates und lässt `robot.env` auf dem Roboter unverändert, solange am Laptop keine eigene `robot_client/robot.env` liegt:

```powershell
scp -r .\robot_client navel@<ROBOTER-IP>:~/
```

Danach auf dem Roboter (SSH):

```bash
cd ~/robot_client
bash run_on_navel.sh      # legt beim ersten Mal robot.env an und stoppt
nano robot.env            # HOMIE_SERVER_URL und ROBOT_API_KEY eintragen
bash run_on_navel.sh --check
```

`ROBOT_API_KEY` muss mit dem Wert in der `.env` auf dem Laptop übereinstimmen.

### 4. Selbsttest auswerten

| Status | Bedeutung |
|---|---|
| `OK` | Der Schritt hat technisch funktioniert. |
| `PRÜFEN` | Der Schritt wurde ausgeführt. Ob etwas zu hören oder zu sehen war, müsst ihr selbst beurteilen. |
| `FEHLER` | Zuerst beheben, siehe [Fehlerhilfe](#fehlerhilfe). |
| `ÜBERSPRUNGEN` | Der Schritt ist mit den aktuellen Einstellungen nicht nötig. |

Dabei auch diese Punkte klären, denn ohne Roboter ließen sie sich nicht prüfen:

- [ ] Ist Englisch als Acapela-Stimme installiert? Laut Navel-Doku ist standardmäßig nur eine Sprache dabei. Fehlt Englisch, in der `.env` `NAVEL_ACAPELA_LANGS=de` setzen und den Server neu starten. Englisch läuft dann als MP3.
- [ ] Wartet `say()` bis zum Ende des Satzes? Der Selbsttest zeigt die Dauer und warnt, wenn sie auffällig kurz ist. Wartet `say()` nicht, hört der Client schon wieder zu, während der Roboter noch spricht.
- [ ] Ist unsere Mimik zu sehen, oder überschreibt die automatische Mimik sie?
- [ ] Ist `ffplay` oder `mpg123` vorhanden, und kommt die MP3 aus dem Lautsprecher?

Version der Software notieren:

- Python-Version (zeigt `run_on_navel.sh` beim Start): ________
- Navel-Software oder SDK (siehe Control Studio): ________

### 5. Dialoge testen

Auf dem Roboter starten und mit Strg+C beenden:

```bash
bash run_on_navel.sh
```

| Nr. | Test | Richtig verstanden? | Antwort passend? | Ton und Mimik ok? | Wartezeit | Notiz |
|---|---|---|---|---|---|---|
| 1 | DE: Wo finde ich Pflegeberatung in Hildesheim? | | | | | |
| 2 | Direkt danach (innerhalb von 60 s): Wie ist dort die Telefonnummer? | | | | | |
| 3 | EN: Where can I get advice about care? | | | | | |
| 4 | TR: Frage zur Pflegeberatung | | | | | |
| 5 | AR: Frage zur Pflegeberatung | | | | | |
| 6 | UK: Frage zur Pflegeberatung | | | | | |
| 7 | RU: Frage zur Pflegeberatung | | | | | |
| 8 | Frage ohne passende Quelle: HOMIE erfindet nichts und verweist an die AWO | | | | | |
| 9 | Server mit Strg+C stoppen, eine Frage stellen, Server wieder starten: Der Client meldet den Fehler und beantwortet danach die nächste Frage | | | | | |
| 10 | Eine längere Antwort abwarten: Der Roboter reagiert nicht auf seine eigene Stimme | | | | | |

Die Antworten auf TR, AR, UK und RU sollten Personen beurteilen, die diese Sprachen gut sprechen. Adressen und Telefonnummern stichprobenartig mit der Originalquelle vergleichen.

**Der erste Teamtest ist erfolgreich, wenn:**

- der Selbsttest keinen `FEHLER` zeigt und ihr alle `PRÜFEN`-Schritte bestätigt habt,
- mindestens ein Dialog auf Deutsch und einer in einer MP3-Sprache funktionieren,
- der Client nach einem Serverausfall weiter zuhört.

## Fehlerhilfe

| Problem | Lösung |
|---|---|
| `curl` auf dem Roboter bekommt keine Antwort | Läuft der Server? Stimmen IP und WLAN? Ist die Client-Trennung aus und das WLAN unter Windows als „Privat“ eingestellt? Wurde Python in der Firewall versehentlich blockiert? Eine Blockierregel hat Vorrang, deshalb in der Windows-Firewall unter „Eingehende Regeln“ nachsehen. Sonst die Regel unten anlegen. |
| `HTTP 401` | Steht auf beiden Geräten derselbe `ROBOT_API_KEY`? Nach Änderungen an der `.env` den Server neu starten. |
| `HTTP 429` | Das Groq-Limit ist erreicht. Kurz warten und das Limit in der Groq-Konsole prüfen. |
| `HTTP 502: Groq ...` | Die Meldung nennt die Ursache, zum Beispiel einen ungültigen Key (401), keine Internetverbindung oder ein nicht verfügbares Modell. Das Modell lässt sich mit `GROQ_CHAT_MODEL` in der `.env` ändern. |
| Fremdsprachige Fragen finden keine Quellen | Im Serverfenster nach „Übersetzung fehlgeschlagen“ suchen. |
| Kein Navel-Mikrofon gefunden | `bash run_on_navel.sh --list-devices` ausführen und den Namen oder Index bei `HOMIE_INPUT_DEVICE` in `robot.env` eintragen. Laut Doku sollte immer nur ein Programm das Mikrofon nutzen. |
| Sprache wird nicht erkannt | Näher herangehen und Nebengeräusche verringern. Beim Start etwa 1 Sekunde still sein, weil dann das Raumgeräusch gemessen wird. |
| MP3 bleibt stumm | Auf dem Roboter `command -v ffplay mpg123` ausführen. Fehlen beide, nach Absprache mit den Verantwortlichen für den Roboter eins davon installieren (z. B. `ffmpeg`). Auch die Lautstärke prüfen. Meldet der Client „Kein Audio vom Server“, im Serverfenster nach edge-tts-Warnungen suchen. |
| Das Navel-SDK wird nicht gefunden | Das Python mit dem SDK angeben: `HOMIE_PYTHON=/pfad/zu/python bash run_on_navel.sh` |
| PyAudio lässt sich nicht installieren | Meist fehlen die PortAudio-Entwicklerdateien (unter Debian/Ubuntu `portaudio19-dev`). Vor der Installation mit den Verantwortlichen für den Roboter sprechen. |

**Firewall-Regel, nur falls nötig.** Sie gilt nur für private Netzwerke und Geräte im selben Teilnetz. Dafür PowerShell als Administrator öffnen:

```powershell
New-NetFirewallRule -DisplayName "HOMIE Roboter-Server" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow -Profile Private -RemoteAddress LocalSubnet
```

Nach dem Test wieder entfernen:

```powershell
Remove-NetFirewallRule -DisplayName "HOMIE Roboter-Server"
```

## Offene Punkte

### Krisenschutz: vor Tests mit Betroffenen klären

Der Krisenschutz in `server_runtime/app.py` wurde auf diesem Branch **bewusst nicht geändert**. Verglichen mit `services/orchestrator_service/safety_guard.py` ist offen:

- [ ] **Es fehlen Auslöser.** Beispiele sind „kendimi öldür…“ (TR), „أقتل نفسي“ (AR), „суїцид“ (UK), „убить себя“ (RU), „end my life“ (EN) und „keinen Ausweg mehr“ (DE). Auch bei Gewalt, Sucht und unangemessenen Anfragen fehlen Begriffe. Ohne Treffer beantwortet das Sprachmodell die Frage, und es gibt keine feste Krisenantwort.
- [ ] **Es fehlen Texte.** Bei Gewalt gibt es auf UK und RU nur einen deutschen Text, den eine ukrainische oder russische Stimme vorliest. Die Antwort auf unangemessene Anfragen gibt es nur auf Deutsch. Der feste Hinweis auf die Suchtberatung wird nur bei Deutsch angehängt.
- [ ] **Krisenantworten werden laut vorgelesen.** Laut den deutschen Hinweistexten im ursprünglichen Dienst sollen sie stumm bleiben. Wie der Roboter in solchen Situationen diskret reagieren soll, mit der AWO klären.
- [ ] **Kontakte und Texte prüfen.** Notfallkontakte und Krisentexte müssen in allen Sprachen fachlich und sprachlich geprüft werden.

### Weitere Schritte nach dem ersten Test

- Dauerbetrieb auf einem Cloud- oder vServer mit HTTPS
- Automatischer Start auf dem Roboter (systemd)
- QR-Codes. Sie bleiben mit `ENABLE_QR_URL=false` ausgeschaltet. Das Handy müsste den Server erreichen können.
- Lippenbewegung für TR, AR, UK und RU, zum Beispiel mit Azure TTS
- `readme.txt` nennt `JamesMarcel12` als Besitzer des Repositorys, dieser Stand liegt bei `Till007`. Im Team klären, welche Adresse gilt.

## Was schon getestet ist

| Bereich | Stand |
|---|---|
| Server, Fehlerbehandlung, Mikrofonauswahl und kompletter Dialog | Automatische Tests mit simuliertem Mikrofon, Groq und Roboter |
| `start_robot_server.ps1` (beide Startarten) | Unter Windows PowerShell 5.1 getestet, mit lokalem Groq-Ersatz und künstlichem Mikrofonsignal |
| `run_on_navel.sh --check` | Unter Git Bash mit simuliertem Navel-SDK getestet, **nicht auf dem Roboter**. edge-tts lieferte echtes MP3-Audio, es wurde aber nicht abgespielt. |
| Echte Groq-Anfragen, echte Mikrofone, Navel-Hardware und WLAN-Verbindung | **Noch nicht getestet** |

Automatische Tests starten:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Quellen

- Navel: [Einrichtung](https://doc.navelrobotics.com/getting_started.html), [Mikrofone](https://doc.navelrobotics.com/microphones.html), [TTS-Tags](https://doc.navelrobotics.com/tts_tags.html), [API](https://doc.navelrobotics.com/api/communication.html)
- Groq: [abgekündigte Modelle](https://console.groq.com/docs/deprecations), [Reasoning-Einstellungen](https://console.groq.com/docs/reasoning)
