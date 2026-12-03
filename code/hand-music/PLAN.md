# Hand Music – Projektplan

Endprojekt für *The New Frontiers of AI* (MMI5194, Unit 2: MediaPipe).

**Idee:** Mit den Händen vor der Webcam Musik spielen. Man wählt ein Instrument,
die **rechte Hand** zeigt mit einem Fingerzeichen die Note an, die **linke Hand**
bestimmt, wann der Ton erklingt. Später kommt ein **Übungsmodus** dazu, in dem
die Handzeichen eines Liedes auf einer Timeline durchlaufen.

---

## Technik

| Bereich | Wahl | Warum |
|---|---|---|
| Sprache / Start | Python 3.12, Start per `run_gesture.bat` bzw. `run_music.bat` | Baut auf Aufgabe 2.4 auf, gleicher Ablauf wie im Kurs |
| Tracking | MediaPipe Tasks (Gesture Recognizer / Hand Landmarker), 2 Hände | Läuft bereits |
| Fingerzeichen | Eigene Regel-Logik auf den 21 Landmarks (welcher Finger ist gestreckt?) | Kein Training nötig, robust, nachvollziehbar |
| Sound | SoundFonts *MuseScore General* + *GeneralUser GS* über `tinysoundfont`, eigener Audio-Ausgang mit Hall (`pedalboard`), Lautstärke pro Instrument angeglichen (Rückfall: Windows-MIDI-Synth) | Deutlich besserer Klang, ~12 ms Audio-Puffer |
| Anzeige | OpenCV-Fenster mit Overlay (Note, Klaviatur, Instrument, später Timeline) | Gleiches Fenster wie jetzt |
| MIDI-Zugriff | `pygame.midi` (pygame ist ohnehin für den Sound-Test da) | Funktioniert direkt mit dem Windows-Synth |

## Steuerung

### Rechte Hand → Note (C-Dur, eine Oktave)

| Fingerzeichen | Note |
|---|---|
| ☝️ Zeigefinger | C |
| ✌️ Zeige + Mittel | D |
| 3 Finger (Zeige, Mittel, Ring) | E |
| 4 Finger (ohne Daumen) | F |
| 🖐️ alle 5 | G |
| 👍 nur Daumen | A |
| 🤟-artig: Daumen + Zeige („L“) | H |
| 🤙 Daumen + kleiner Finger | C' (hohes C) |
| ✊ Faust / keine Hand | keine Note |

### Linke Hand → Auslöser

| Linke Hand | Wirkung |
|---|---|
| Faust schließen | Note der rechten Hand **anschlagen** |
| Faust halten | Ton wird **gehalten** |
| Hand öffnen | Ton **stoppt** |
| Rechte Hand wechselt, während die Faust gehalten wird | Direkt zur neuen Note wechseln (Legato) |

Gegen Flackern: Ein Zeichen zählt erst, wenn es ca. 3–5 Frames stabil erkannt wurde.

### Tastatur

- `1`–`9`: Instrument der aktuellen Kategorie wählen
- `TAB` / `E` oder Zahnrad: Einstellungen (Maus)
- `H`: Anleitung
- `ESC`: Fenster schließen bzw. zurück zum Startbildschirm
- `Enter` / `Leertaste` (Startbildschirm): Spielen
- `M`: Instrument-Menü öffnen/schließen
- `G`: Begleitung an/aus
- `F`: Vollbild an/aus
- `B`: Hintergrund wechseln (Nur Linien / Bühne = Hände im Spotlight / Gedimmt / Kamera)
- `S`: SoundFont wechseln (MuseScore / GeneralUser)
- `R`: Hall an/aus
- `D`: Debug-Werte der Finger
- `Q` / `ESC`: Beenden

### Instrument-Menü per Hand

| Aktion | Geste |
|---|---|
| Menü öffnen / schließen | Linke Hand: Zeige- + kleiner Finger (🤘) ca. 1 s halten – ein Ring zeigt den Fortschritt |
| Instrument ansteuern | Mit dem rechten Zeigefinger auf eine Kachel zeigen |
| Auswählen | Linke Faust schließen (danach erst Hand öffnen, bevor wieder ein Ton gespielt wird) |

## Meilensteine

1. ✅ **Handtracking und Gestenerkennung** (Aufgabe 2.4)
2. ✅ **Sound-Prototyp:** Töne über die Tastatur spielen, Instrument wechseln, Latenz geprüft (passt)
   – `sound_engine.py` + `sound_test.py` (Start: `run_sound_test.bat`)
3. ✅ **Fingerzeichen-Erkennung:** gestreckte Finger der rechten Hand → Note, mit Overlay zur Kontrolle
   – `hand_tracking.py`, `finger_signs.py`, `ui.py`, `finger_test.py` (Start: `run_finger_test.bat`);
   mit Webcam getestet; Links/Rechts von MediaPipe war vertauscht → `SWAP_HANDEDNESS` in `hand_tracking.py`
4. ✅ **Spielbare Version 1:** rechts Note, links Faust zum Spielen und Halten, Entprellung
   – `trigger.py`, `hand_music.py` (Start: `run_music.bat`); funktioniert mit Webcam
   – **Klang verbessert:** SoundFont *GeneralUser GS* (`soundfonts/`) über TinySoundFont statt Windows-MIDI
   – **Tempo verbessert:** Kamera in eigenem Thread (640×480, MJPG), HandLandmarker statt Gesture Recognizer,
     schnellere Reaktion (Note nach 2 Bildern, Faust nach 1 Bild). Grenze ist der Prozessor
     (Pentium Silver N5000): die Handerkennung braucht ~90–100 ms pro Bild → ca. 10 FPS
5. ✅ **Oberfläche:** Klaviatur mit aktiver Note, Anzeige von Instrument, Note und Zustand der linken Hand, Instrumentmenü
   – Zeichen-Leiste als Klaviatur (`ui.py`), Handmenü (`instrument_menu.py`); funktioniert mit Webcam
5b. ✅ **Neon-Bühne** (erste Version) – abgelöst durch 5c
5c. 🔄 **Modernes Design „Neon-Konturen auf Nachtblau“** (nach Vorlagebild): nachtblauer Hintergrund,
   weiches Leuchten (Glow-Ebene in 1/4-Auflösung), Hand als leuchtende Kontur mit getönter Handfläche,
   Handzeichen als Kontur-Icons auf abgerundeten Karten, schwebende Statusanzeige mit Zahnrad.
   – `theme.py` (Farben, Formen, Glow), `effects.py`, `ui.py`; ~15 ms Zeichnen pro Bild
5d. 🔄 **Instrumente & Einstellungen:** 70 Instrumente in 8 Kategorien (Synth Lead, Synth Pad, Synth FX,
   Bass, Tasten, Mallets, Saiten, Orchester) – `instruments.py`; Einstellungs-Fenster mit Maus
   (Kategorie, Instrument, SoundFont, Hall, Oktave, Hintergrund) – `settings.py`; Handmenü zeigt die
   Instrumente der aktuellen Kategorie. Mit simulierter Kamera getestet, Test mit Webcam steht aus.
5e. 🔄 **Responsive + Startbildschirm:** Arbeitsfläche passt sich der Fenstergröße an (gleiches
   Seitenverhältnis, max. ~1280x800 Pixel gerechnet), Bedienelemente behalten ihre Größe und werden
   zentriert, Hände werden unverzerrt im 4:3-Bereich dargestellt; beide Hände in der Farbe der Note;
   Startbildschirm (Spielen, Anleitung, Einstellungen, Beenden; Start auch per linker Faust 1 s) und
   Anleitung (Taste H) – `start.py`. Mit simulierten Händen in 960x720, Vollbild und Breitformat getestet.
5f. 🔄 **Layout nach Vorlage (Lovable-Entwurf) + schärfere Grafik:**
   – Übungsmodus: Kopfzeile („Jetzt spielt“, Titel, Chips, Fortschritt mit Zeiten/Takt, Combo- und
     Punkte-Karte), perspektivischer Noten-Highway mit 8 Spuren über den Tasten, Ziellinie, Hand-Vorschau
     im Kreis links, „Jetzt zeigen“ + „Danach“ rechts, Link „← Startseite“
   – Freies Spiel ohne Highway: Kopfzeile mit Instrument, Chips (Kategorie, Tonleiter, Auslöser),
     Begleit-Karte, Zahnrad; Hände groß im Bild
   – Neue Tasten-Karten (Akzent oben, Kontur-Icon, Serifen-Buchstabe, Silbe DO RE MI …)
   – Schärfer: echte TrueType-Schriften (Georgia, Segoe UI, Consolas) statt Vektor-Schrift; Bild wird
     in exakter Fenstergröße ausgegeben (weich skaliert statt pixelig), Arbeitsfläche 1280x720 bis 1440x810
   – Zeichenzeit: ~16–20 ms freies Spiel, ~25–30 ms Übungsmodus (läuft parallel zur Handerkennung)
   – Übungsmodus überarbeitet: linke Hand groß links, rechte Hand groß rechts (je im Kreis, mit Status
     und „nächste Note“); Highway-Karten zeigen nur noch die Note
   – Neue Handzeichen-Icons: zusammenhängende Hand-Silhouette, in 3-facher Auflösung gezeichnet und glatt
     verkleinert, zwischengespeichert; beim Laden vorab gerendert (ca. 2 s), damit nichts ruckelt
   – Treffen leichter: Verzögerung (Kamera + Erkennung, ~0,22 s) wird korrekt herausgerechnet (vorher
     doppelt falsch), Zeitfenster PERFEKT ±0,20 s / GUT ±0,45 s, früh anschlagen und halten erlaubt (0,6 s);
     Noten ohne Haltestrich, größere Karten, goldene Trefferzone vor der Ziellinie
   – Noten enger: 10 Schläge Vorschau auf dem Highway, flachere Perspektive; Tempi gedrosselt:
     Langsam 55 %, Mittel 75 % (Standard), Schnell 100 % des Lied-Tempos
   – Combo prominent: eigene Karte mit großer Zahl, Multiplikator als Plakette, Aufleuchten bei jedem
     Treffer, große Einblendung bei 5er/10er/20er-Combo
   – 12 gemeinfreie Lieder aus Kinderlied, Klassik (Beethoven, Brahms, Dvořák), Jazz, Gospel, Folk,
     Country, Weihnachten + Tonleiter-Übung; Liedauswahl zweispaltig mit Genre-Farben
   – Jedes Lied hat ein passendes Instrument (z. B. Banjo, Englischhorn, Harfe, Trompete), das beim Üben
     automatisch gewählt und danach wieder zurückgestellt wird; beide Hände in derselben Notenfarbe
   – Startinstrument überall „Sweep“ (Synth Pad); im Übungsmodus wählbar: eigenes Instrument (Standard)
     oder passend zum Lied, „Ändern …“ öffnet die Einstellungen
   – 25 Lieder in 6 Kategorien (Kinderlieder, Klassik, Folk & Country, Jazz & Gospel, Weihnachten,
     Übungen & Riffs); neuer Kategorie-Bildschirm vor der Liedauswahl (mit Sternen pro Kategorie)
   – Neuer Hintergrund nach Vorlage: blauer Lichtkegel von oben, Cyan links, Violett unten rechts;
     Highway-Spuren mit Farbverlauf (unten leuchtend, oben ausblendend) und leuchtenden Trennlinien,
     als Ebene vorberechnet
   – Schärfer im Vollbild: Taste F = echter Vollbildmodus; gerechnet bis 1600x900, bikubisch auf
     Bildschirmgröße skaliert (vorher 1440x810 linear)
   – Oberfläche komplett auf Englisch (Texte, Kategorien, Lieder, Instrumente, Konsole); englische
     Notennamen (B statt H, F# statt Fis, Silbe TI statt SI); alte deutsche Rekorde werden übernommen
6. 🔄 **Übungsmodus:** Liedauswahl (5 Lieder, 3 Tempi), Einzählen, Noten-Karten laufen auf die Ziellinie zu,
   Bewertung Perfekt/Gut/Verpasst/Falsch, Combo, Punkte, Sterne, gespeicherte Highscores (`highscores.json`)
   – `practice.py`, `songs.py`; mit simuliertem Spieler getestet (16/16 Perfekt), Test mit Webcam steht aus
6b. 🔄 **Begleitung + Tonleitern:** Dur, Moll, Pentatonik, Moll-Pentatonik, Blues; Grundton frei wählbar;
   Begleitung (Schlagzeug, Bass, Akkorde) in den Stilen Pop / Chill / Synthwave, Tempo + Lautstärke,
   taktgenau im Audio-Ausgang – `music.py`, `sound_engine.py`; Taste `G`
6c. 🔄 **Lichtspuren + Musik-Visuals:** Schweife hinter den Fingerspitzen, Hintergrund pulsiert mit der Musik,
   Schallwelle als Ring um die Hand (Lichtwellen-Streifen pro Schlag wieder entfernt) – `effects.py`; Reiter „Ansicht“

7. **Extras (optional):** Oktave über die Höhe der linken Hand, Lautstärke, Halbtöne, Aufnehmen und Abspielen, später eigene Handzeichen (Kodály) mit trainiertem Klassifikator

## Geplante Dateistruktur

```
hand_tracking.py   – Kamera + MediaPipe, liefert Landmarks pro Hand
finger_signs.py    – Landmarks → gestreckte Finger → Note
trigger.py         – Zustand der linken Hand (anschlagen / halten / stoppen)
sound_engine.py    – MIDI-Ausgabe, Instrumentwahl
ui.py              – Overlay, Klaviatur
theme.py           – Farben, abgerundete Formen, Glow
effects.py         – Bühne, Hand-Kontur, Partikel, Lauf-Band
instruments.py     – Instrument-Kategorien
settings.py        – Einstellungs-Fenster (Maus)
start.py           – Startbildschirm und Anleitung
music.py           – Tonleitern, Begleit-Stile, Akkordfolgen
practice.py        – Übungsmodus
songs.py           – Lieder für den Übungsmodus
instrument_menu.py – Instrument-Menü per Hand
practice.py        – Übungsmodus mit Timeline
songs/*.json       – Lieder als Notenfolge mit Dauer
hand_music.py      – Hauptprogramm
run_music.bat      – Start per Doppelklick
```
