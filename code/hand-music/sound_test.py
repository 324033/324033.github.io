"""
Sound-Prototyp (Meilenstein 2) – Hand Music

Testet die Sound-Engine mit der Tastatur, bevor die Kamera dazukommt.

Zwei Modi (umschalten mit TAB):
  * Klavier-Modus:  A S D F G H J K spielen C D E F G A H C', solange die Taste gedrückt ist.
  * Hand-Modus:     simuliert die spätere Handsteuerung.
                    A ... K  = Note wählen        (später: rechte Hand, Fingerzeichen)
                    LEERTASTE = Faust             (später: linke Hand)
                      drücken -> Ton anschlagen, halten -> Ton halten, loslassen -> Stopp
                    Note wechseln bei gehaltener Leertaste -> Ton wechselt direkt.

1-9 = Instrument wählen, ESC = beenden.
"""

import os
import sys

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

from sound_engine import INSTRUMENTS, NOTE_ORDER, SoundEngine  # noqa: E402

KEYMAP = {
    pygame.K_a: "C", pygame.K_s: "D", pygame.K_d: "E", pygame.K_f: "F",
    pygame.K_g: "G", pygame.K_h: "A", pygame.K_j: "H", pygame.K_k: "C'",
}
KEY_LABELS = dict(zip(NOTE_ORDER, "ASDFGHJK"))

W, H = 900, 520
BG = (32, 25, 25)
FG = (240, 240, 240)
DIM = (150, 150, 150)
ACCENT = (255, 210, 0)
CYAN = (0, 200, 230)


def draw(screen, fonts, engine, mode, active, selected, fist):
    big, mid, small = fonts
    screen.fill(BG)
    screen.blit(big.render("Hand Music – Sound Test", True, FG), (30, 20))
    mode_txt = "Piano mode" if mode == "piano" else "Hand mode (simulation)"
    screen.blit(mid.render(f"Mode: {mode_txt}   [TAB] switch", True, ACCENT), (30, 75))
    screen.blit(mid.render(f"Instrument: {engine.instrument_index + 1} – {engine.instrument_name}", True, FG), (30, 110))

    # Instrumentliste
    for i, (name, _) in enumerate(INSTRUMENTS):
        col = ACCENT if i == engine.instrument_index else DIM
        screen.blit(small.render(f"{i + 1} {name}", True, col), (30 + i * 96, 150))

    # Klaviatur
    kw, kh, x0, y0 = 90, 200, 90, 190
    for i, note in enumerate(NOTE_ORDER):
        x = x0 + i * kw
        is_active = note in active
        is_selected = mode == "hand" and note == selected
        color = ACCENT if is_active else ((200, 235, 245) if is_selected else (245, 245, 245))
        pygame.draw.rect(screen, color, (x, y0, kw - 6, kh), border_radius=6)
        if is_selected:
            pygame.draw.rect(screen, CYAN, (x, y0, kw - 6, kh), 4, border_radius=6)
        screen.blit(mid.render(note, True, (30, 30, 30)), (x + 30, y0 + kh - 70))
        screen.blit(small.render(KEY_LABELS[note], True, (120, 120, 120)), (x + 36, y0 + kh - 30))

    # Status / Hilfe
    y = y0 + kh + 25
    if mode == "hand":
        state = "FIST – note sounding" if fist and active else ("FIST" if fist else "open – silent")
        screen.blit(mid.render(f"Right hand (note): {selected or '–'}     Left hand: {state}",
                               True, CYAN), (30, y))
        help_txt = "A–K = choose note  |  SPACE = fist (press = play, hold = sustain)"
    else:
        help_txt = "A S D F G H J K = play notes (hold key = sustain)"
    screen.blit(small.render(help_txt, True, DIM), (30, y + 40))
    screen.blit(small.render(f"Sound: {engine.device_name}   |   1–9 Instrument   |   ESC quit",
                             True, DIM), (30, H - 30))
    pygame.display.flip()


def main():
    try:
        engine = SoundEngine()
    except RuntimeError as e:
        print("FEHLER:", e)
        return 1

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Hand Music – Sound Test")
    fonts = (pygame.font.SysFont("segoeui", 34, bold=True),
             pygame.font.SysFont("segoeui", 24),
             pygame.font.SysFont("segoeui", 17))
    clock = pygame.time.Clock()

    mode = "hand"
    held_keys = []          # gedrückte Noten-Tasten in Reihenfolge (letzte = gewählte Note)
    piano_active = set()    # klingende Noten im Klavier-Modus
    fist = False
    last_selected = [None]  # zuletzt gewählte Note bleibt gewählt, auch nach Loslassen der Taste

    def selected_note():
        if held_keys:
            last_selected[0] = held_keys[-1]
        return last_selected[0]

    def update_hand_sound():
        note = selected_note()
        if fist and note:
            engine.play(note)
        else:
            engine.stop()

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif ev.key == pygame.K_TAB:
                    engine.all_off()
                    piano_active.clear()
                    held_keys.clear()
                    last_selected[0] = None
                    fist = False
                    mode = "piano" if mode == "hand" else "hand"
                elif pygame.K_1 <= ev.key <= pygame.K_9:
                    engine.set_instrument(ev.key - pygame.K_1)
                    piano_active.clear()
                    if mode == "hand":
                        update_hand_sound()
                elif ev.key in KEYMAP:
                    note = KEYMAP[ev.key]
                    if mode == "piano":
                        engine.note_on(note)
                        piano_active.add(note)
                    else:
                        if note in held_keys:
                            held_keys.remove(note)
                        held_keys.append(note)
                        if fist:
                            update_hand_sound()  # Legato-Wechsel
                elif ev.key == pygame.K_SPACE and mode == "hand":
                    fist = True
                    update_hand_sound()
            elif ev.type == pygame.KEYUP:
                if ev.key in KEYMAP:
                    note = KEYMAP[ev.key]
                    if mode == "piano":
                        engine.note_off(note)
                        piano_active.discard(note)
                    else:
                        if note in held_keys:
                            held_keys.remove(note)
                        # Wird noch eine andere Taste gehalten, wechselt die Auswahl zurück zu ihr
                        if fist and held_keys:
                            update_hand_sound()
                elif ev.key == pygame.K_SPACE and mode == "hand":
                    fist = False
                    update_hand_sound()

        if mode == "piano":
            active = piano_active
        else:
            active = {engine.current_note} if engine.current_note else set()
        draw(screen, fonts, engine, mode, active, selected_note(), fist)
        clock.tick(60)

    engine.close()
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
