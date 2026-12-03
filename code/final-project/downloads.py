"""
Downloads beim ersten Start (Handmodell, SoundFonts).

Große Dateien liegen nicht im Git-Repository (GitHub erlaubt max. 100 MB pro Datei),
sondern werden bei Bedarf aus ihren offiziellen Quellen geladen.
"""

import os
import threading
import time
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# (Anzeigename, Datei relativ zum Projekt, URL, Pflicht?)
SOUNDFONT_DOWNLOADS = [
    ("GeneralUser GS (32 MB)", "soundfonts/GeneralUser-GS.sf2",
     "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2", True),
    ("MuseScore General (216 MB)", "soundfonts/MuseScore_General.sf2",
     "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2", False),
]


def download_file(url, path, progress_cb=None):
    """Lädt url nach path (falls noch nicht vorhanden).

    progress_cb(progress 0..1) wird regelmäßig aufgerufen; gibt sie False zurück,
    wird abgebrochen. Rückgabe: True, wenn die Datei bereitliegt.
    """
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {"progress": 0.0, "done": False, "error": None, "cancel": False}

    def hook(blocks, block_size, total):
        if state["cancel"]:
            raise RuntimeError("cancelled")
        if total > 0:
            state["progress"] = blocks * block_size / total

    def worker():
        tmp = path + ".part"
        try:
            urllib.request.urlretrieve(url, tmp, hook)
            os.replace(tmp, path)
        except Exception as e:  # noqa: BLE001
            state["error"] = e
            try:
                os.remove(tmp)
            except OSError:
                pass
        state["done"] = True

    threading.Thread(target=worker, daemon=True).start()
    while not state["done"]:
        if progress_cb is not None:
            if progress_cb(state["progress"]) is False:
                state["cancel"] = True
                return False
        else:
            time.sleep(0.05)
    if state["error"]:
        print("Download failed:", url, state["error"])
        return False
    return True


def missing_soundfonts():
    """Liste der SoundFonts, die noch heruntergeladen werden müssen."""
    return [d for d in SOUNDFONT_DOWNLOADS if not os.path.exists(os.path.join(BASE_DIR, d[1]))]


def download_soundfonts(progress_cb_factory):
    """Fehlende SoundFonts laden. progress_cb_factory(name, optional) liefert die Fortschritts-Funktion.
    Optionale SoundFonts können übersprungen werden (Fortschritts-Funktion gibt False zurück)."""
    for name, rel, url, required in missing_soundfonts():
        download_file(url, os.path.join(BASE_DIR, rel), progress_cb_factory(name, not required))
