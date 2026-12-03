"""
Instrument-Kategorien für Hand Music.

Jede Kategorie hat höchstens 9 Instrumente (passt in das Handmenü und auf die
Tasten 1-9). Die Zahlen sind General-MIDI-Programmnummern, die beide SoundFonts
(MuseScore General, GeneralUser GS) enthalten.
"""

# Farben (BGR) passend zum Neon-Design
CATEGORIES = [
    {
        "name": "Synth Lead", "color": (255, 200, 30), "octave": 0,
        "items": [("Square", 80), ("Sawtooth", 81), ("Calliope", 82), ("Chiff", 83),
                  ("Charang", 84), ("Voice Lead", 85), ("Fifths", 86), ("Bass + Lead", 87),
                  ("Synth Brass", 62)],
    },
    {
        "name": "Synth Pad", "color": (230, 70, 220), "octave": 0,
        "items": [("New Age", 88), ("Warm Pad", 89), ("Polysynth", 90), ("Choir Pad", 91),
                  ("Bowed Pad", 92), ("Metallic", 93), ("Halo", 94), ("Sweep", 95),
                  ("Synth Strings", 50)],
    },
    {
        "name": "Synth FX", "color": (110, 235, 90), "octave": 0,
        "items": [("Rain", 96), ("Soundtrack", 97), ("Crystal", 98), ("Atmosphere", 99),
                  ("Brightness", 100), ("Goblins", 101), ("Echoes", 102), ("Sci-Fi", 103),
                  ("Synth Voice", 54)],
    },
    {
        "name": "Bass", "color": (255, 130, 30), "octave": -1,
        "items": [("Synth Bass 1", 38), ("Synth Bass 2", 39), ("Electric Bass", 33), ("Pick Bass", 34),
                  ("Fretless", 35), ("Slap Bass", 36), ("Double Bass", 32)],
    },
    {
        "name": "Keys", "color": (130, 150, 255), "octave": 0,
        "items": [("Piano", 0), ("Bright Piano", 1), ("Electric Piano", 4), ("Electric Piano 2", 5),
                  ("Harpsichord", 6), ("Clavinet", 7), ("Organ", 16), ("Rock Organ", 18),
                  ("Church Organ", 19)],
    },
    {
        "name": "Mallets", "color": (240, 160, 240), "octave": 0,
        "items": [("Celesta", 8), ("Glockenspiel", 9), ("Music Box", 10), ("Vibraphone", 11),
                  ("Marimba", 12), ("Xylophone", 13), ("Tubular Bells", 14), ("Kalimba", 108),
                  ("Steel Drums", 114)],
    },
    {
        "name": "Plucked", "color": (60, 70, 255), "octave": 0,
        "items": [("Nylon Guitar", 24), ("Steel Guitar", 25), ("Jazz Guitar", 26),
                  ("Electric Guitar", 27), ("Distortion", 30), ("Harp", 46), ("Sitar", 104),
                  ("Banjo", 105), ("Koto", 107)],
    },
    {
        "name": "Orchestra", "color": (80, 210, 255), "octave": 0,
        "items": [("Violin", 40), ("Viola", 41), ("Cello", 42), ("Pizzicato", 45),
                  ("Strings", 48), ("Trumpet", 56), ("Horn", 60), ("Saxophone", 65),
                  ("Flute", 73)],
    },
]

DEFAULT = (1, 7)   # Synth Pad / Sweep – Startinstrument überall

ALL_PROGRAMS = sorted({prog for c in CATEGORIES for _, prog in c["items"]})
