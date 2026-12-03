"""
Musik-Grundlagen für Hand Music: Tonleitern, Grundton, Begleit-Stile und Akkordfolgen.

Die 8 Handzeichen sind "Stufen" (0-7). Welche Töne sie spielen, hängt von
Tonleiter und Grundton ab – so passt die Melodie immer zur Begleitung.
"""

# Notennamen (deutsch) für die Anzeige
PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]   # englische Notennamen
KEY_NAMES = PITCH_NAMES

# Tonleitern: Halbtonschritte vom Grundton für die 8 Handzeichen + Akkord-Typ der Begleitung
SCALES = {
    "Dur":        {"steps": [0, 2, 4, 5, 7, 9, 11, 12], "mode": "major"},
    "Moll":       {"steps": [0, 2, 3, 5, 7, 8, 10, 12], "mode": "minor"},
    "Pentatonik": {"steps": [0, 2, 4, 7, 9, 12, 14, 16], "mode": "major"},
    "Moll-Penta": {"steps": [0, 3, 5, 7, 10, 12, 15, 17], "mode": "minor"},
    "Blues":      {"steps": [0, 3, 5, 6, 7, 10, 12, 15], "mode": "minor"},
}
SCALE_ORDER = list(SCALES.keys())
# Anzeigenamen (englisch) – die Schlüssel oben bleiben intern gleich
SCALE_LABELS = {"Dur": "Major", "Moll": "Minor", "Pentatonik": "Pentatonic",
                "Moll-Penta": "Minor Penta", "Blues": "Blues"}
STYLE_LABELS = {"Pop": "Pop", "Chill": "Chill", "Synthwave": "Synthwave", "Metronom": "Metronome"}

# Akkordfolgen (Grundton des Akkords in Halbtönen, Intervalle)
MAJ, MIN = (0, 4, 7), (0, 3, 7)
PROGRESSIONS = {
    "major": [(0, MAJ), (7, MAJ), (9, MIN), (5, MAJ)],     # I - V - vi - IV
    "minor": [(0, MIN), (8, MAJ), (3, MAJ), (10, MAJ)],    # i - VI - III - VII
}

# General-MIDI-Schlagzeug
KICK, SNARE, CLAP, HAT, OPEN_HAT, RIM, WOOD = 36, 38, 39, 42, 46, 37, 76

# Begleit-Stile: 16 Schritte pro Takt (Sechzehntel)
STYLES = {
    "Pop": {
        "drums": {KICK: [0, 8, 10], SNARE: [4, 12], HAT: [0, 2, 4, 6, 8, 10, 12, 14]},
        "bass": [(0, 0), (6, 0), (8, 0), (14, 12)],   # (Schritt, Oktav-Versatz)
        "bass_prog": 33, "pad_prog": 89, "pad_steps": [0],
    },
    "Chill": {
        "drums": {KICK: [0, 7, 10], RIM: [4, 12], HAT: [0, 3, 6, 8, 11, 14]},
        "bass": [(0, 0), (10, 0)],
        "bass_prog": 33, "pad_prog": 4, "pad_steps": [0, 6],
    },
    "Synthwave": {
        "drums": {KICK: [0, 4, 8, 12], CLAP: [4, 12], OPEN_HAT: [2, 6, 10, 14], HAT: [1, 3, 5, 7, 9, 11, 13, 15]},
        "bass": [(s, 12 if s % 4 == 2 else 0) for s in range(0, 16, 2)],
        "bass_prog": 38, "pad_prog": 90, "pad_steps": [0],
    },
    "Metronom": {   # nur Klicks – für den Übungsmodus ohne Begleitung
        "drums": {WOOD: [0, 4, 8, 12]},
        "bass": [], "bass_prog": 33, "pad_prog": 89, "pad_steps": [], "vel": (100, 70),
    },
}
STYLE_ORDER = ["Pop", "Chill", "Synthwave"]


def degree_semitones(scale, degree):
    return SCALES[scale]["steps"][degree]


def pitch_name(midi):
    return PITCH_NAMES[midi % 12]
