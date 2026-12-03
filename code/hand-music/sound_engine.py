"""
Sound-Engine für Hand Music.

Klangquellen:
  1. SoundFont (bevorzugt): echte Instrumenten-Samples (soundfonts/*.sf2),
     abgespielt mit TinySoundFont, plus Hall-Effekt (pedalboard).
     Mehrere SoundFonts lassen sich zur Laufzeit umschalten.
  2. MIDI (Rückfall): der in Windows eingebaute "Microsoft GS Wavetable Synth".

Zusätzlich (nur SoundFont):
  * Tonleiter + Grundton: die 8 Handzeichen spielen die Stufen der Tonleiter
  * Begleitung: Schlagzeug, Bass und Akkorde laufen taktgenau im Audio-Ausgang
  * Audiodaten (Pegel, Wellenform, Schläge) für Musik-Visuals

Kanäle:  0 = Melodie (Hände)   1 = Bass   2 = Akkorde   9 = Schlagzeug

Benutzung:
    engine = SoundEngine()
    engine.set_program(81, "Sägezahn")
    engine.play("C")              # Handzeichen C = 1. Stufe der Tonleiter
    engine.stop()
    engine.set_scale("Moll-Penta"); engine.set_key(9)    # A-Moll-Pentatonik
    engine.start_groove("Synthwave", 110)
    engine.close()
"""

import os
import threading
import time

from music import PITCH_NAMES, PROGRESSIONS, SCALES, STYLES

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOUNDFONT_DIR = os.path.join(BASE_DIR, "soundfonts")
# (Anzeigename, Datei) – die erste vorhandene wird beim Start benutzt
SOUNDFONTS = [
    ("MuseScore", "MuseScore_General.sf2"),
    ("GeneralUser", "GeneralUser-GS.sf2"),
]
SAMPLE_RATE = 44100

# Handzeichen (Stufen der Tonleiter); bei C-Dur entsprechen sie genau diesen Tönen
NOTES = {"C": 60, "D": 62, "E": 64, "F": 65, "G": 67, "A": 69, "H": 71, "C'": 72}
NOTE_ORDER = list(NOTES.keys())

# (Anzeigename, General-MIDI-Programmnummer) – kurze Liste für den Sound-Test
INSTRUMENTS = [
    ("Piano", 0), ("Electric Piano", 4), ("Vibraphone", 11), ("Organ", 19), ("Guitar", 24),
    ("Violin", 40), ("Trumpet", 56), ("Flute", 73), ("Synth", 80),
]

from instruments import ALL_PROGRAMS  # noqa: E402

GROOVE_PROGRAMS = {s["bass_prog"] for s in STYLES.values()} | {s["pad_prog"] for s in STYLES.values()}
from songs import SONG_PROGRAMS  # noqa: E402

MEASURE_PROGRAMS = sorted(set(ALL_PROGRAMS) | {p for _, p in INSTRUMENTS} | GROOVE_PROGRAMS | set(SONG_PROGRAMS))

MEL, BASS, PAD, DRUMS = 0, 1, 2, 9
# Ziel-Spitzenpegel der Kanäle
TARGET = {MEL: 0.45, BASS: 0.2, PAD: 0.09, DRUMS: 0.22}


# ------------------------------------------------------------------ Klangquellen
class SoundFontBackend:
    """TinySoundFont + eigener Audio-Ausgang mit Hall und Begleit-Sequenzer (~12 ms Puffer)."""

    GAIN = 1.6               # Gesamtverstärkung nach dem Synth
    supports_groove = True

    def __init__(self, fonts, buffer_size=512, gain_db=8.0):
        import numpy as np
        import pedalboard
        import pyaudio
        import tinysoundfont

        self._np, self._tsf, self._gain = np, tinysoundfont, gain_db
        self.fonts = fonts                       # [(name, pfad)]
        self._synths = {}                        # index -> dict(synth, sfid, peaks, curve)
        self._lock = threading.Lock()
        self.font_index = 0
        self._program = 0

        # Begleitung
        self._sample = 0
        self.seq_on = False
        self.style = "Pop"
        self.bpm = 100
        self.groove_volume = 0.7
        self.scale_mode = "major"
        self.key = 0
        self._step = 0
        self._next_step = 0.0
        self._seq_start = 0
        self._drum_offs, self._bass_note, self._pad_notes = [], None, []
        self.last_beat_time = 0.0
        self.beat_index = -1

        # Analyse für Visuals
        self.level = 0.0
        self.wave = np.zeros(64, np.float32)
        self._cb_time = time.monotonic()

        self._load(0)
        self.reverb_on = True
        self._reverb = pedalboard.Reverb(room_size=0.55, damping=0.45, wet_level=0.22,
                                         dry_level=0.85, width=1.0)
        # weitere SoundFonts im Hintergrund laden (große Dateien brauchen ein paar Sekunden)
        for i in range(1, len(fonts)):
            threading.Thread(target=self._load, args=(i,), daemon=True).start()

        self._apply_melody(self._synths[0])
        self._pa = pyaudio.PyAudio()
        self._stream = self._pa.open(format=pyaudio.paFloat32, channels=2, rate=SAMPLE_RATE,
                                     output=True, frames_per_buffer=buffer_size,
                                     stream_callback=self._callback)
        self._stream.start_stream()

    # ------------------------------------------------------------ Laden + Messen
    def _load(self, i):
        np = self._np
        synth = self._tsf.Synth(gain=self._gain, samplerate=SAMPLE_RATE)
        sfid = synth.sfload(self.fonts[i][1])

        def peak(ch, note, vel=110):
            synth.noteon(ch, note, vel)
            p = float(np.abs(np.frombuffer(synth.generate(11025), dtype=np.float32)).max())
            synth.notes_off()
            synth.sounds_off()
            synth.generate(2048)
            return p

        # Spitzenpegel jedes Instruments (für gleiche Lautstärke)
        peaks = {}
        synth.control_change(0, 7, 127)
        for prog in MEASURE_PROGRAMS:
            synth.program_select(0, sfid, 0, prog)
            peaks[prog] = max(peak(0, 67), 1e-3)
        synth.program_select(DRUMS, sfid, 128, 0, True)
        drum_peak = max(peak(DRUMS, 36), peak(DRUMS, 38), 1e-3)

        # Kennlinie der Kanal-Lautstärke (MIDI CC 7) – sie ist stark nichtlinear
        synth.program_select(0, sfid, 0, 0)
        ccs = [127, 112, 100, 90, 80, 72, 64, 56, 48, 40, 32, 24, 16]
        ref = None
        ratios = []
        for cc in ccs:
            synth.control_change(0, 7, cc)
            p = peak(0, 67)
            ref = ref or p
            ratios.append(p / ref)
        synth.control_change(0, 7, 127)
        order = np.argsort(ratios)
        curve = (np.array(ratios)[order], np.array(ccs, float)[order])

        self._synths[i] = {"synth": synth, "sfid": sfid, "peaks": peaks, "drum_peak": drum_peak, "curve": curve}

    def _cc_for(self, s, raw_peak, target):
        ratios, ccs = s["curve"]
        r = target / (raw_peak * self.GAIN)
        return int(self._np.interp(min(r, 1.0), ratios, ccs))

    @property
    def _s(self):
        return self._synths[self.font_index]

    @property
    def name(self):
        return f"SoundFont: {self.fonts[self.font_index][0]}"

    # ------------------------------------------------------------ Kanäle einstellen
    def _apply_melody(self, s):
        s["synth"].program_select(MEL, s["sfid"], 0, self._program)
        s["synth"].control_change(MEL, 7, self._cc_for(s, s["peaks"].get(self._program, 0.3), TARGET[MEL]))

    def _apply_groove(self, s):
        st = STYLES[self.style]
        syn, sfid, v = s["synth"], s["sfid"], max(self.groove_volume, 0.01)
        syn.program_select(BASS, sfid, 0, st["bass_prog"])
        syn.control_change(BASS, 7, self._cc_for(s, s["peaks"][st["bass_prog"]], TARGET[BASS] * v))
        syn.program_select(PAD, sfid, 0, st["pad_prog"])
        syn.control_change(PAD, 7, self._cc_for(s, s["peaks"][st["pad_prog"]], TARGET[PAD] * v))
        syn.program_select(DRUMS, sfid, 128, 0, True)
        syn.control_change(DRUMS, 7, self._cc_for(s, s["drum_peak"], TARGET[DRUMS] * v))

    # ------------------------------------------------------------ Audio-Ausgang
    def _step_events(self, syn):
        """Ein Sechzehntel der Begleitung abspielen (läuft im Audio-Thread)."""
        st = STYLES[self.style]
        s, bar = self._step % 16, self._step // 16
        root, chord = PROGRESSIONS[self.scale_mode][bar % 4]
        for n in self._drum_offs:
            syn.noteoff(DRUMS, n)
        self._drum_offs = []
        for n, steps in st["drums"].items():
            if s in steps:
                acc, norm = st.get("vel", (112, 80))
                syn.noteon(DRUMS, n, acc if s % 4 == 0 else norm)
                self._drum_offs.append(n)
        for bs, octave in st["bass"]:
            if bs == s:
                if self._bass_note is not None:
                    syn.noteoff(BASS, self._bass_note)
                self._bass_note = 36 + self.key + root + octave
                syn.noteon(BASS, self._bass_note, 100)
        if s in st["pad_steps"]:
            for n in self._pad_notes:
                syn.noteoff(PAD, n)
            self._pad_notes = [50 + (self.key + root + i - 2) % 12 for i in chord]   # Lage D3..Cis4
            for n in self._pad_notes:
                syn.noteon(PAD, n, 84)
        if s % 4 == 0:
            self.last_beat_time = time.monotonic()
            self.beat_index = self._step // 4
        self._step += 1
        self._next_step += SAMPLE_RATE * 60.0 / self.bpm / 4.0

    def _callback(self, _in, frame_count, _info, _status):
        import pyaudio
        np = self._np
        chunks = []
        remaining = frame_count
        with self._lock:
            syn = self._s["synth"]
            while remaining > 0:
                k = remaining
                if self.seq_on:
                    until = int(self._next_step) - self._sample
                    if until <= 0:
                        self._step_events(syn)
                        continue
                    k = min(k, until)
                chunks.append(np.frombuffer(syn.generate(k), dtype=np.float32).copy())
                remaining -= k
                self._sample += k
        x = np.concatenate(chunks).reshape(-1, 2).T * self.GAIN
        if self.reverb_on:
            x = self._reverb(x, SAMPLE_RATE, reset=False)
        x = np.tanh(x)                                      # sanfte Begrenzung statt Übersteuern
        # Analyse für die Visuals
        mono = x[0]
        self.level = 0.7 * self.level + 0.3 * float(np.sqrt(np.mean(mono * mono)))
        self.wave = mono[:: max(len(mono) // 64, 1)][:64].copy()
        self._cb_time = time.monotonic()
        return x.T.astype(np.float32).tobytes(), pyaudio.paContinue

    # ------------------------------------------------------------ Melodie
    def program(self, prog):
        self._program = prog
        with self._lock:
            self._apply_melody(self._s)

    def on(self, key, vel):
        with self._lock:
            self._s["synth"].noteon(MEL, key, vel)

    def off(self, key):
        with self._lock:
            self._s["synth"].noteoff(MEL, key)

    def all_off(self):
        with self._lock:
            self._s["synth"].notes_off(MEL)

    # ------------------------------------------------------------ Begleitung
    def start_groove(self):
        with self._lock:
            self._apply_groove(self._s)
            self._step = 0
            self._next_step = float(self._sample)
            self._seq_start = self._sample
            self._drum_offs, self._bass_note, self._pad_notes = [], None, []
            self.seq_on = True

    def stop_groove(self):
        with self._lock:
            self.seq_on = False
            syn = self._s["synth"]
            for ch in (BASS, PAD, DRUMS):
                syn.notes_off(ch)
            self._bass_note, self._pad_notes = None, []
        self.beat_index = -1

    def update_groove(self):
        """Stil/Lautstärke geändert: Kanäle neu einstellen (läuft weiter)."""
        with self._lock:
            self._apply_groove(self._s)

    def groove_clock(self):
        """Sekunden seit Start der Begleitung (taktgenau, aus dem Audio-Takt)."""
        t = (self._sample - self._seq_start) / SAMPLE_RATE
        return t + min(time.monotonic() - self._cb_time, 0.03)

    # ------------------------------------------------------------ SoundFonts
    def set_font(self, i):
        """SoundFont i benutzen (falls schon geladen). Gibt True bei Erfolg zurück."""
        if i not in self._synths:
            return False
        with self._lock:
            old = self._s["synth"]
            old.notes_off()
            self.font_index = i
            self._apply_melody(self._s)
            if self.seq_on:
                self._apply_groove(self._s)
                self._drum_offs, self._bass_note, self._pad_notes = [], None, []
        return True

    def next_font(self):
        for step in range(1, len(self.fonts)):
            if self.set_font((self.font_index + step) % len(self.fonts)):
                return True
        return False

    def close(self):
        try:
            self._stream.stop_stream()
            self._stream.close()
        finally:
            self._pa.terminate()


class MidiBackend:
    """Windows-MIDI-Synthesizer über pygame.midi (ohne Begleitung)."""

    reverb_on = False
    supports_groove = False
    seq_on = False
    level = 0.0
    last_beat_time = 0.0
    beat_index = -1

    def __init__(self, device_id=None):
        import numpy as np
        import pygame.midi

        self.wave = np.zeros(64, np.float32)
        self._midi = pygame.midi
        pygame.midi.init()
        if device_id is None:
            device_id = pygame.midi.get_default_output_id()
        if device_id is None or device_id < 0:
            pygame.midi.quit()
            raise RuntimeError("No MIDI output device found.")
        self.name = "MIDI: " + pygame.midi.get_device_info(device_id)[1].decode(errors="replace")
        self.out = pygame.midi.Output(device_id, latency=0)
        self._t0 = time.monotonic()

    def program(self, prog):
        self.out.set_instrument(prog, 0)

    def on(self, key, vel):
        self.out.note_on(key, vel, 0)

    def off(self, key):
        self.out.note_off(key, 0, 0)

    def all_off(self):
        self.out.write_short(0xB0, 123, 0)   # Control Change 123 = "All Notes Off"

    def next_font(self):
        return False

    def start_groove(self):
        self._t0 = time.monotonic()

    def stop_groove(self):
        pass

    def update_groove(self):
        pass

    def groove_clock(self):
        return time.monotonic() - self._t0

    def close(self):
        try:
            self.out.close()
        finally:
            self._midi.quit()


# ------------------------------------------------------------------ Engine
class SoundEngine:
    def __init__(self, backend="auto", velocity=110):
        self.backend = None
        fonts = [(name, os.path.join(SOUNDFONT_DIR, f)) for name, f in SOUNDFONTS
                 if os.path.exists(os.path.join(SOUNDFONT_DIR, f))]
        if backend in ("auto", "soundfont") and fonts:
            try:
                self.backend = SoundFontBackend(fonts)
            except Exception as e:  # noqa: BLE001
                if backend == "soundfont":
                    raise
                print("SoundFont not available, using MIDI:", e)
        if self.backend is None:
            self.backend = MidiBackend()
        self.velocity = velocity
        self.instrument_index = 0
        self.program = 0
        self.program_name = INSTRUMENTS[0][0]
        self.octave = 0           # Verschiebung in Oktaven (-2 ... +2)
        self.scale = "Dur"
        self.key = 0              # Grundton 0 = C ... 11 = H
        self.groove_on = False
        self.current_note = None  # aktuell klingende Note (Handzeichen), für monophones Spiel
        self.set_instrument(0)

    # ------------------------------------------------------------ Infos
    @property
    def device_name(self):
        return self.backend.name

    @property
    def sound_name(self):
        """Kurzname der Klangquelle für die Anzeige."""
        return self.backend.name.split(": ", 1)[-1]

    @property
    def reverb_on(self):
        return self.backend.reverb_on

    def toggle_reverb(self):
        if isinstance(self.backend, SoundFontBackend):
            self.backend.reverb_on = not self.backend.reverb_on

    @property
    def soundfont_names(self):
        fonts = getattr(self.backend, "fonts", None)
        return [name for name, _ in fonts] if fonts else ["Windows MIDI"]

    @property
    def soundfont_index(self):
        return getattr(self.backend, "font_index", 0)

    def set_soundfont(self, i):
        if not hasattr(self.backend, "set_font"):
            return False
        self.current_note = None
        return self.backend.set_font(i)

    def next_soundfont(self):
        self.current_note = None
        return self.backend.next_font()

    # Audiodaten für Visuals
    @property
    def level(self):
        return self.backend.level

    @property
    def wave(self):
        return self.backend.wave

    def beat_pulse(self, now=None):
        """1.0 direkt auf einem Schlag, klingt danach schnell ab (für Visuals)."""
        if not self.backend.seq_on:
            return 0.0
        dt = (now or time.monotonic()) - self.backend.last_beat_time
        return max(0.0, 1.0 - dt / 0.25)

    # ------------------------------------------------------------ Instrument
    def set_instrument(self, index):
        """Instrument aus der kurzen Liste INSTRUMENTS (für den Sound-Test)."""
        index %= len(INSTRUMENTS)
        self.instrument_index = index
        self.set_program(INSTRUMENTS[index][1], INSTRUMENTS[index][0])

    def set_program(self, prog, name=None):
        """Beliebiges General-MIDI-Instrument (0-127) wählen."""
        self.all_off()
        self.program = prog
        self.program_name = name or f"Program {prog}"
        self.backend.program(prog)

    def set_octave(self, octave):
        self.all_off()
        self.octave = max(-2, min(2, octave))

    @property
    def instrument_name(self):
        return self.program_name

    # ------------------------------------------------------------ Tonleiter
    def set_scale(self, name):
        self.all_off()
        self.scale = name
        self.backend.scale_mode = SCALES[name]["mode"]

    def set_key(self, key):
        self.all_off()
        self.key = key % 12
        self.backend.key = self.key

    def midi_for(self, note):
        """MIDI-Ton eines Handzeichens (Stufe) in Tonleiter, Grundton und Oktave."""
        if isinstance(note, str):
            base = 60 + self.key + SCALES[self.scale]["steps"][NOTE_ORDER.index(note)]
        else:
            base = int(note)
        return max(0, min(127, base + 12 * self.octave))

    def note_label(self, note):
        """Angezeigter Notenname eines Handzeichens (z. B. "Fis")."""
        if note is None:
            return None
        semis = self.key + SCALES[self.scale]["steps"][NOTE_ORDER.index(note)]
        return PITCH_NAMES[semis % 12] + ("'" * (semis // 12))      # ' = eine Oktave höher

    def labels(self):
        return tuple(self.note_label(n) for n in NOTE_ORDER)

    # ------------------------------------------------------------ Begleitung
    @property
    def supports_groove(self):
        return self.backend.supports_groove

    @property
    def groove_style(self):
        return getattr(self.backend, "style", "Pop")

    @property
    def bpm(self):
        return getattr(self.backend, "bpm", 100)

    def start_groove(self, style=None, bpm=None):
        if style:
            self.backend.style = style
        if bpm:
            self.backend.bpm = bpm
        self.backend.start_groove()
        self.groove_on = True

    def stop_groove(self):
        self.backend.stop_groove()
        self.groove_on = False

    def toggle_groove(self):
        if self.groove_on:
            self.stop_groove()
        else:
            self.start_groove()

    def set_groove_style(self, style):
        self.backend.style = style
        if self.groove_on:
            self.backend.update_groove()

    def set_bpm(self, bpm):
        self.backend.bpm = max(60, min(160, int(bpm)))

    def set_groove_volume(self, v):
        if hasattr(self.backend, "groove_volume"):
            self.backend.groove_volume = max(0.1, min(1.0, v))
            if self.groove_on:
                self.backend.update_groove()

    @property
    def groove_volume(self):
        return getattr(self.backend, "groove_volume", 0.8)

    def groove_clock(self):
        return self.backend.groove_clock()

    # ------------------------------------------------------------ polyphon
    def note_on(self, note):
        self.backend.on(self.midi_for(note), self.velocity)

    def note_off(self, note):
        self.backend.off(self.midi_for(note))

    # ------------------------------------------------------------ monophon
    def play(self, note):
        """Spielt `note`. Ein vorher klingender Ton wird beendet."""
        if note == self.current_note:
            return
        if self.current_note is not None:
            self.note_off(self.current_note)
        self.note_on(note)
        self.current_note = note

    def stop(self):
        if self.current_note is not None:
            self.note_off(self.current_note)
            self.current_note = None

    # ------------------------------------------------------------ Aufräumen
    def all_off(self):
        self.current_note = None
        self.backend.all_off()

    def close(self):
        try:
            self.all_off()
            if self.groove_on:
                self.backend.stop_groove()
        finally:
            self.backend.close()


def list_output_devices():
    import pygame.midi

    pygame.midi.init()
    devices = []
    for i in range(pygame.midi.get_count()):
        _interf, name, _is_in, is_out, _opened = pygame.midi.get_device_info(i)
        if is_out:
            devices.append((i, name.decode(errors="replace")))
    pygame.midi.quit()
    return devices
