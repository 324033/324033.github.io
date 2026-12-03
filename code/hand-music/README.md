# Hand Music 🎶

**Make music with your hands** – a webcam-controlled music game built with Google MediaPipe hand tracking.
Your right hand shows a finger sign for the note, your left hand makes a fist to play it.

Final project for *The New Frontiers of AI: From Perception to Agentic Intelligence* (MMI5194, Winter Semester 2026/27, Unit 2: MediaPipe).

![Practice mode](docs/screenshots/practice-mode.jpg)

## Features

- **Real-time hand tracking** with MediaPipe Hand Landmarker (21 landmarks per hand, both hands)
- **8 finger signs** for a full octave (C D E F G A B C') – recognized from the 3D finger angles
- **Left hand as trigger:** close fist = play, hold fist = sustain, open hand = stop
- **70 instruments in 8 categories** (synth leads, pads, FX, bass, keys, mallets, plucked, orchestra) with real SoundFont samples and reverb
- **Scales & backing track:** major, minor, pentatonic, blues in any key; drums, bass and chords in Pop / Chill / Synthwave style
- **Practice mode:** 25 songs in 6 categories on a 3D note highway with *Perfect / Good / Missed* scoring, combos, stars and high scores
- **Neon look:** glowing hand skeletons, light trails, music-reactive visuals, responsive layout and fullscreen
- **Hand-controlled instrument menu** (hold left index + pinky) and a mouse-driven settings panel

| Start screen | Free play |
|---|---|
| ![Start screen](docs/screenshots/start-screen.jpg) | ![Free play](docs/screenshots/free-play.jpg) |
| **Categories** | **Settings** |
| ![Categories](docs/screenshots/categories.jpg) | ![Settings](docs/screenshots/settings.jpg) |

*(Screenshots were taken with simulated hands from the automated test.)*

## Quick start (Windows)

Requirements: **Windows**, **Python 3.12** (MediaPipe does not support 3.14 yet), a **webcam**.

1. Clone or download this repository.
2. Double-click **`run_music.bat`**.

On the first start the batch file creates a virtual environment, installs the dependencies and downloads the
hand-tracking model (~8 MB) and the SoundFonts (GeneralUser GS 32 MB, MuseScore General 216 MB – press ESC to skip the optional one).
This takes a few minutes once; later starts are fast.

## How to play

| Hand | Gesture | Effect |
|---|---|---|
| Right | ☝️ index | C |
| Right | ✌️ index + middle | D |
| Right | 3 fingers | E |
| Right | 4 fingers (no thumb) | F |
| Right | 🖐️ all 5 | G |
| Right | 👍 thumb only | A |
| Right | thumb + index ("L") | B |
| Right | 🤙 thumb + pinky | C' (high C) |
| Left | ✊ close fist | play the note (hold = sustain) |
| Left | 🖐️ open hand | stop the note |
| Left | index + pinky for 1 s | instrument menu (point with the right index finger, select with a left fist) |

| Key | Action |
|---|---|
| `1`–`9` | Choose instrument (or song / category in practice mode) |
| `TAB` / `E` | Settings (instruments, music, display) |
| `G` | Backing track on/off |
| `M` | Hand-controlled instrument menu |
| `S` / `R` | Switch SoundFont / reverb on/off |
| `B` | Background: lines only, hands, dimmed camera, camera |
| `F` | Fullscreen |
| `H` | How to play |
| `ESC` / `Q` | Back / quit |

## Project structure

| File | Purpose |
|---|---|
| `hand_music.py` | Main program (start screen, free play, practice mode) |
| `hand_tracking.py` | Webcam + MediaPipe Hand Landmarker (threaded) |
| `finger_signs.py` | Finger states from 3D landmarks → finger sign → note |
| `trigger.py` | Left-hand trigger logic (play / sustain / stop) |
| `sound_engine.py` | SoundFont synth (TinySoundFont), reverb, backing-track sequencer |
| `music.py`, `songs.py`, `instruments.py` | Scales and styles, songs, instrument categories |
| `practice.py` | Practice mode: song selection, note highway, scoring |
| `ui.py`, `theme.py`, `effects.py` | Fonts, colors, glow, key cards, effects |
| `settings.py`, `start.py`, `instrument_menu.py` | Settings panel, start screen, hand menu |
| `downloads.py` | Downloads the model and SoundFonts on first start |
| `gesture_recognizer.py` | Assignment 2.4: two-hand gesture recognizer (`run_gesture.bat`) |
| `finger_test.py`, `sound_test.py` | Test tools for finger signs and sound |
| `PLAN.md` | Development plan and milestones (German) |

## Technology

Python 3.12 · MediaPipe Tasks (Hand Landmarker) · OpenCV 5 (rendering with TrueType fonts) ·
TinySoundFont + PyAudio · Spotify Pedalboard (reverb) · NumPy

## Credits & licenses

- **MediaPipe** hand landmarker model – Google, Apache License 2.0
- **GeneralUser GS** SoundFont – S. Christian Collins ([license](soundfonts/GeneralUser-GS-LICENSE.txt))
- **MuseScore General** SoundFont – MuseScore / S. Christian Collins, MIT License ([license](soundfonts/MuseScore_General-LICENSE.md))
- **Songs:** traditional or public domain melodies (composers deceased for over 70 years); the riffs and exercises are original
- Fonts: Georgia, Segoe UI and Consolas (included with Windows)
