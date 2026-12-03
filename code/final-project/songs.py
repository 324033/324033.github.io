"""
Lieder für den Übungsmodus – alle gemeinfrei (traditionell oder Komponist vor über 70 Jahren
gestorben) bzw. eigene Übungen.

Jedes Lied gehört zu einer Kategorie und hat ein passendes Instrument (Name, General-MIDI-Programm),
das man beim Üben wählen kann.  Jede Note: (Handzeichen, Dauer in Schlägen).

Die Handzeichen sind die Stufen C D E F G A H C' der Dur-Tonleiter – Lieder werden in C-Dur
gespielt. Deshalb sind nur Melodien dabei, die ohne Halbtöne (Fis, B, …) und im Umfang C bis C'
auskommen; einzelne Stellen sind dafür vereinfacht (z. B. eine Oktave versetzt).
"""


def _n(text):
    """Kurzschreibweise: "E1 E1 G2 C'0.5" -> [("E", 1), ("E", 1), ("G", 2), ("C'", 0.5)]."""
    out = []
    for tok in text.split():
        i = 2 if tok.startswith("C'") else 1
        out.append((tok[:i], float(tok[i:])))
    return out


# Kategorien: (Name, Farbschlüssel aus theme.NOTE_COLORS, Kurzbeschreibung)
SONG_CATEGORIES = [
    ("Kids' Songs", "C", "Well-known songs to get started"),
    ("Classical", "A", "Beethoven, Brahms, Dvořák, Grieg, Pachelbel"),
    ("Folk & Country", "F", "Campfire songs, spirituals, country"),
    ("Jazz & Gospel", "E", "New Orleans and gospel"),
    ("Christmas", "G", "Songs for the winter season"),
    ("Exercises & Riffs", "C'", "Scales, triads, original riffs"),
]

SONGS = [
    # ---------------------------------------------------------------- Kinderlieder
    {"title": "Alle meine Entchen", "cat": "Kids' Songs", "instrument": ("Glockenspiel", 9),
     "level": "easy", "bpm": 84,
     "notes": _n("C1 D1 E1 F1 G2 G2 A1 A1 A1 A1 G4 A1 A1 A1 A1 G4 F1 F1 F1 F1 E2 E2 D1 D1 D1 D1 C4")},
    {"title": "Mary Had a Little Lamb", "cat": "Kids' Songs", "instrument": ("Marimba", 12),
     "level": "easy", "bpm": 88,
     "notes": _n("E1 D1 C1 D1 E1 E1 E2 D1 D1 D2 E1 G1 G2 E1 D1 C1 D1 E1 E1 E1 E1 D1 D1 E1 D1 C4")},
    {"title": "Twinkle Twinkle Little Star", "cat": "Kids' Songs", "instrument": ("Music Box", 10),
     "level": "easy", "bpm": 84,
     "notes": _n("C1 C1 G1 G1 A1 A1 G2 F1 F1 E1 E1 D1 D1 C2 G1 G1 F1 F1 E1 E1 D2 "
                 "G1 G1 F1 F1 E1 E1 D2 C1 C1 G1 G1 A1 A1 G2 F1 F1 E1 E1 D1 D1 C2")},
    {"title": "Old MacDonald Had a Farm", "cat": "Kids' Songs", "instrument": ("Accordion", 21),
     "level": "easy", "bpm": 96,
     "notes": _n("C1 C1 C1 G1 A1 A1 G2 E1 E1 D1 D1 C3 G1 C1 C1 C1 G1 A1 A1 G2 E1 E1 D1 D1 C4")},
    {"title": "Hänschen klein", "cat": "Kids' Songs", "instrument": ("Xylophone", 13),
     "level": "medium", "bpm": 92,
     "notes": _n("G1 E1 E2 F1 D1 D2 C1 D1 E1 F1 G1 G1 G2 G1 E1 E2 F1 D1 D2 C1 E1 G1 G1 C4")},
    {"title": "Frère Jacques", "cat": "Kids' Songs", "instrument": ("Flute", 73),
     "level": "medium", "bpm": 88,
     "notes": _n("C1 D1 E1 C1 C1 D1 E1 C1 E1 F1 G2 E1 F1 G2 "
                 "G0.5 A0.5 G0.5 F0.5 E1 C1 G0.5 A0.5 G0.5 F0.5 E1 C1 C1 G1 C2 C1 G1 C2")},
    {"title": "Fox, You Stole the Goose", "cat": "Kids' Songs", "instrument": ("Clarinet", 71),
     "level": "medium", "bpm": 96,
     "notes": _n("C1 D1 E1 F1 G1 G1 G1 G1 A1 F1 C'1 A1 G4 A1 F1 C'1 A1 G4 "
                 "G1 F1 F1 F1 F1 E1 E1 E1 E1 D1 E1 D1 C4")},
    # ---------------------------------------------------------------- Klassik
    {"title": "Largo (New World Symphony)", "cat": "Classical", "instrument": ("English Horn", 69),
     "level": "easy", "bpm": 66, "composer": "A. Dvořák",
     "notes": _n("E1.5 G0.5 G2 E1.5 D0.5 C2 D1 E1 G1 E1 D4 E1.5 G0.5 G2 E1.5 D0.5 C2 D1 E1 D1 C1 C4")},
    {"title": "Ode to Joy", "cat": "Classical", "instrument": ("Strings", 48),
     "level": "medium", "bpm": 96, "composer": "L. v. Beethoven",
     "notes": _n("E1 E1 F1 G1 G1 F1 E1 D1 C1 C1 D1 E1 E1.5 D0.5 D2 "
                 "E1 E1 F1 G1 G1 F1 E1 D1 C1 C1 D1 E1 D1.5 C0.5 C2")},
    {"title": "Morning Mood", "cat": "Classical", "instrument": ("Flute", 73),
     "level": "medium", "bpm": 84, "composer": "E. Grieg",
     "notes": _n("G1 E1 D1 C1 D1 E1 G1 E1 D1 C1 D1 E1 D1 E1 G1 E1 G1 A1 E1 A1 G1 E1 D1 C3")},
    {"title": "Canon (Theme)", "cat": "Classical", "instrument": ("Harpsichord", 6),
     "level": "medium", "bpm": 72, "composer": "J. Pachelbel",
     "notes": _n("C'2 H2 A2 G2 F2 E2 F2 G2 C'1 H1 A1 G1 F1 E1 F1 G1 C'1 H1 A1 G1 F1 E1 F1 G1 C'4")},
    {"title": "Brahms' Lullaby", "cat": "Classical", "instrument": ("Harp", 46),
     "level": "hard", "bpm": 80, "composer": "J. Brahms",
     "notes": _n("E0.5 E0.5 G2 E0.5 E0.5 G2 E0.5 G0.5 C'1 H1.5 A0.5 A1 G1 "
                 "D0.5 E0.5 F1 D1 D0.5 E0.5 F2 D0.5 F0.5 H0.5 A0.5 G1 H1 C'2")},
    # ---------------------------------------------------------------- Folk & Country
    {"title": "Kumbaya", "cat": "Folk & Country", "instrument": ("Steel Guitar", 25),
     "level": "easy", "bpm": 88,
     "notes": _n("C1 E1 G2 G1 G1 A2 G2 C1 E1 G2 G1 G1 F2 E2 C1 E1 G2 G1 G1 A2 G2 F2 E2 D2 C4")},
    {"title": "Michael, Row the Boat Ashore", "cat": "Folk & Country", "instrument": ("Choir", 52),
     "level": "medium", "bpm": 92,
     "notes": _n("C1 E1 G2 E1 G1 A2 G4 E1 G1 A4 G4 E1 G1 G2 E1 F1 E2 D4 C1 D1 E2 D1 C1 D2 C4")},
    {"title": "Oh! Susanna", "cat": "Folk & Country", "instrument": ("Banjo", 105),
     "level": "hard", "bpm": 100,
     "notes": _n("C0.5 D0.5 E1 G1 G1.5 A0.5 G1 E1 C1.5 D0.5 E1 E1 D1 C1 D3 "
                 "C0.5 D0.5 E1 G1 G1.5 A0.5 G1 E1 C1.5 D0.5 E1 E1 D1 D1 C3")},
    # ---------------------------------------------------------------- Jazz & Gospel
    {"title": "When the Saints Go Marching In", "cat": "Jazz & Gospel", "instrument": ("Trumpet", 56),
     "level": "medium", "bpm": 104,
     "notes": _n("C1 E1 F1 G4 C1 E1 F1 G4 C1 E1 F1 G2 E2 C2 E2 D4 "
                 "E1 E1 D1 C3 C1 E2 G2 G1 F3 E1 F1 G2 E2 C2 D2 C4")},
    {"title": "Amazing Grace", "cat": "Jazz & Gospel", "instrument": ("Organ", 16),
     "level": "medium", "bpm": 80,
     "notes": _n("C1 F2 A0.5 F0.5 A2 G1 F2 D1 C2 C1 F2 A0.5 F0.5 A2 G1 C'3 "
                 "A1 C'1.5 A0.5 C'0.5 A0.5 F2 C1 D1.5 F0.5 F0.5 D0.5 C2 C1 F2 A0.5 F0.5 A2 G1 F3")},
    # ---------------------------------------------------------------- Weihnachten
    {"title": "Morgen kommt der Weihnachtsmann", "cat": "Christmas", "instrument": ("Tubular Bells", 14),
     "level": "easy", "bpm": 84,
     "notes": _n("C1 C1 G1 G1 A1 A1 G2 F1 F1 E1 E1 D1 D1 C2 G1 G1 F1 F1 E1 E1 D2 "
                 "G1 G1 F1 F1 E1 E1 D2 C1 C1 G1 G1 A1 A1 G2 F1 F1 E1 E1 D1 D1 C2")},
    {"title": "Jingle Bells", "cat": "Christmas", "instrument": ("Celesta", 8),
     "level": "hard", "bpm": 104,
     "notes": _n("E1 E1 E2 E1 E1 E2 E1 G1 C1.5 D0.5 E4 "
                 "F1 F1 F1.5 F0.5 F1 E1 E1 E0.5 E0.5 E1 D1 D1 E1 D2 G2 "
                 "E1 E1 E2 E1 E1 E2 E1 G1 C1.5 D0.5 E4 "
                 "F1 F1 F1.5 F0.5 F1 E1 E1 E0.5 E0.5 G1 G1 F1 D1 C4")},
    # ---------------------------------------------------------------- Übungen & Riffs (eigene)
    {"title": "Scale Training", "cat": "Exercises & Riffs", "instrument": ("Piano", 0),
     "level": "easy", "bpm": 80,
     "notes": _n("C1 D1 E1 F1 G1 A1 H1 C'1 C'1 H1 A1 G1 F1 E1 D1 C1")},
    {"title": "Jumping Thirds", "cat": "Exercises & Riffs", "instrument": ("Piano", 0),
     "level": "medium", "bpm": 80,
     "notes": _n("C1 E1 D1 F1 E1 G1 F1 A1 G1 H1 A1 C'1 C'1 A1 H1 G1 A1 F1 G1 E1 F1 D1 E1 C1")},
    {"title": "Triads", "cat": "Exercises & Riffs", "instrument": ("Electric Piano", 4),
     "level": "medium", "bpm": 84,
     "notes": _n("C1 E1 G2 D1 F1 A2 E1 G1 H2 F1 A1 C'2 C'1 A1 F2 H1 G1 E2 A1 F1 D2 G1 E1 C2")},
    {"title": "Pentatonic Wave", "cat": "Exercises & Riffs", "instrument": ("Vibraphone", 11),
     "level": "easy", "bpm": 88,
     "notes": _n("C1 D1 E1 G1 A1 C'2 A1 G1 E1 D1 C2 E1 G1 A1 C'1 A1 G1 E1 D1 C4")},
    {"title": "Rock-Riff", "cat": "Exercises & Riffs", "instrument": ("Distortion Guitar", 30),
     "level": "medium", "bpm": 96,
     "notes": _n("C1 C0.5 C0.5 E1 G1 A1 G1 E2 C1 C0.5 C0.5 E1 G1 A1 C'1 A2 G1 G1 E1 C1 D1 E1 C2")},
    {"title": "Funk-Riff", "cat": "Exercises & Riffs", "instrument": ("Clavinet", 7),
     "level": "hard", "bpm": 92,
     "notes": _n("C0.5 C0.5 E1 F0.5 G1.5 F1 E0.5 C1.5 G0.5 G0.5 A1 C'0.5 A1.5 G1 E0.5 C1.5 "
                 "C0.5 C0.5 E1 F0.5 G1.5 F1 E0.5 C1.5 E0.5 D0.5 C3")},
]

CATEGORY_COLORS = {name: key for name, key, _ in SONG_CATEGORIES}
GENRE_COLORS = CATEGORY_COLORS   # alter Name (Rückwärtskompatibilität)
for _s in SONGS:
    _s.setdefault("genre", _s["cat"])

SONG_PROGRAMS = sorted({s["instrument"][1] for s in SONGS if "instrument" in s})

SPEEDS = [("Slow", 0.55), ("Medium", 0.75), ("Fast", 1.0)]   # Faktor auf das Tempo des Liedes


def songs_in(category):
    """Indizes (in SONGS) aller Lieder einer Kategorie."""
    return [i for i, s in enumerate(SONGS) if s["cat"] == category]


# Alte (deutsche) Namen -> neue Namen, damit gespeicherte Rekorde erhalten bleiben
OLD_TITLES = {'Bruder Jakob': 'Frère Jacques', 'Fuchs, du hast die Gans gestohlen': 'Fox, You Stole the Goose', 'Largo aus der Neuen Welt': 'Largo (New World Symphony)', 'Ode an die Freude': 'Ode to Joy', 'Morgenstimmung': 'Morning Mood', 'Kanon (Thema)': 'Canon (Theme)', 'Wiegenlied': "Brahms' Lullaby", 'Tonleiter-Training': 'Scale Training', 'Terzen-Sprünge': 'Jumping Thirds', 'Dreiklänge': 'Triads', 'Pentatonik-Welle': 'Pentatonic Wave'}
OLD_SPEEDS = {"Langsam": "Slow", "Mittel": "Medium", "Schnell": "Fast"}
