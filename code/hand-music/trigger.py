"""
Auslöse-Logik für Hand Music.

Rechte Hand  -> welche Note
Linke Hand   -> wann sie klingt

    Linke Faust schließen        -> Note anschlagen
    Linke Faust halten           -> Ton wird gehalten
    Linke Hand öffnen            -> Ton stoppt
    Rechte Hand wechselt Zeichen,
    während die Faust zu ist     -> Ton wechselt direkt zur neuen Note
    Rechte Hand: Faust / weg     -> Ton stoppt
"""


class NoteTrigger:
    def __init__(self, engine):
        self.engine = engine
        self.last_event = None   # "on", "change", "off" – für die Anzeige
        self.event_time = 0.0

    @property
    def sounding(self):
        return self.engine.current_note

    def update(self, note, fist, now=0.0):
        """note: stabilisierte Note der rechten Hand (oder None)
        fist: True, wenn die linke Hand eine Faust macht"""
        wanted = note if (fist and note) else None
        current = self.engine.current_note
        if wanted == current:
            return None
        if wanted is None:
            self.engine.stop()
            event = "off"
        else:
            self.engine.play(wanted)
            event = "on" if current is None else "change"
        self.last_event, self.event_time = event, now
        return event

    def release(self):
        self.engine.stop()
