#!/usr/bin/env python3
"""Soundtrack for the MicroDuck snow film: an original arrangement of "Jingle Bells"
(J. L. Pierpont, 1857, public domain), synthesised here from scratch: no samples, no recordings.
Glockenspiel melody (FM bell) doubled by an electric piano, stride bass, EP chords on the off-beats,
sleigh bells, a soft kick and brush, and a small synthetic room reverb. 140 BPM, G major.

    python make_music.py out.wav [2]

Version 1: 2 bars intro, the 16-bar chorus, a 1.5-bar ending (19.5 bars, 33.4 s).
Version 2 (used by the film): plays the chorus's second half once more and repeats its last line as a tag:
2 + 16 + 8 + 2 + 2.5 = 30.5 bars, 52.3 s. film/make_film.py cuts on these bars.
"""
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
BPM = 140.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT
VERSION = int(sys.argv[2]) if len(sys.argv) > 2 else 1
AD_BARS = 30.5 if VERSION == 2 else 19.5
LENGTH = AD_BARS * BAR
N = int(SR * LENGTH)
rng = np.random.default_rng(1857)

L = np.zeros(N)
R = np.zeros(N)


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def add(sig, start_s, gain=1.0, pan=0.0):
    """Mix a mono signal in at start_s, panned (-1 left .. 1 right, equal power)."""
    i = int(round(start_s * SR))
    if i >= N:
        return
    sig = sig[: N - i]
    a = (pan + 1) * np.pi / 4
    L[i:i + len(sig)] += gain * np.cos(a) * sig
    R[i:i + len(sig)] += gain * np.sin(a) * sig


def env(n, attack, tau, hold_s=None, release=0.03):
    t = np.arange(n) / SR
    e = np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-t / tau)
    if hold_s is not None:
        e *= np.clip(1 - (t - hold_s) / release, 0, 1)
    return e


def bell(m, dur):
    """Glockenspiel-like FM bell: inharmonic modulator, bright attack, long ring."""
    f = hz(m)
    n = int(SR * (dur + 1.6))
    t = np.arange(n) / SR
    idx = 2.2 * np.exp(-t / 0.06) + 0.25
    y = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * 3.5 * f * t))
    y += 0.25 * np.sin(2 * np.pi * 2.0 * f * t) * np.exp(-t / 0.25)
    return y * env(n, 0.002, 0.55)


def epiano(m, dur):
    """Soft electric piano: FM ratio 1 with a decaying index, released at the note's end."""
    f = hz(m)
    n = int(SR * (dur + 0.25))
    t = np.arange(n) / SR
    idx = 1.4 * np.exp(-t / 0.25) + 0.2
    y = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t + 0.3))
    return y * env(n, 0.004, 0.9, hold_s=dur, release=0.2)


def bass(m, dur):
    f = hz(m)
    n = int(SR * (dur + 0.06))
    t = np.arange(n) / SR
    y = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) + 0.12 * np.sin(6 * np.pi * f * t)
    return y * env(n, 0.006, 0.45, hold_s=dur, release=0.05)


_bp = butter(4, [5500, 11500], "bandpass", fs=SR, output="sos")


def jingle(vel=1.0, length=0.16):
    """One shake of sleigh bells: band-passed noise plus a few metallic partials."""
    n = int(SR * length)
    t = np.arange(n) / SR
    y = sosfilt(_bp, rng.normal(0, 1, n)) * 0.9
    for f in rng.uniform(6000, 11000, 5):
        y += 0.18 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    return vel * y * env(n, 0.003, 0.045)


def kick():
    n = int(SR * 0.35)
    t = np.arange(n) / SR
    f = 45 + 70 * np.exp(-t / 0.04)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * env(n, 0.001, 0.12)


_br = butter(2, [1500, 7000], "bandpass", fs=SR, output="sos")


def brush():
    n = int(SR * 0.2)
    return sosfilt(_br, rng.normal(0, 1, n)) * env(n, 0.01, 0.06)


def at(bar, beat=0.0):
    return bar * BAR + beat * BEAT


# ------------------------------------------------------------------ the tune (chorus), beats within each bar
A = [(0, 1, 71), (1, 1, 71), (2, 2, 71)]
B3 = [(0, 1, 71), (1, 1, 74), (2, 1.5, 67), (3.5, 0.5, 69)]
B4 = [(0, 4, 71)]
B5 = [(0, 1, 72), (1, 1, 72), (2, 1.5, 72), (3.5, 0.5, 72)]
B6 = [(0, 1, 72), (1, 1, 71), (2, 1, 71), (3, 0.5, 71), (3.5, 0.5, 71)]
B7 = [(0, 1, 71), (1, 1, 69), (2, 1, 69), (3, 1, 71)]
B8 = [(0, 2, 69), (2, 2, 74)]
B15 = [(0, 1, 74), (1, 1, 74), (2, 1, 72), (3, 1, 69)]
B16 = [(0, 4, 67)]
MELODY = [A, A, B3, B4, B5, B6, B7, B8, A, A, B3, B4, B5, B6, B15, B16]
CHORDS = ["G", "G", "G", "G", "C", "G", "A7", "D7", "G", "G", "G", "G", "C", "G", "D7", "G"]
VOICE = {"G": [59, 62, 67], "C": [60, 64, 67], "A7": [61, 64, 67, 69], "D7": [60, 62, 66, 69]}
ROOT = {"G": (43, 50), "C": (48, 43), "A7": (45, 52), "D7": (50, 45)}  # (root, fifth)

CHORUS0 = 2      # bars 0-1 intro, 2-17 chorus, 18-19.5 ending


def comp(bar, chord, gain=1.0):
    root, fifth = ROOT[chord]
    add(bass(root, 0.9 * BEAT), at(bar, 0), 0.26 * gain, -0.1)
    add(bass(fifth, 0.9 * BEAT), at(bar, 2), 0.23 * gain, -0.1)
    for b in (1, 3):
        for k, m in enumerate(VOICE[chord]):
            add(epiano(m, 0.45 * BEAT), at(bar, b) + 0.004 * k, 0.075 * gain, 0.25)


# intro: sparkling arpeggios over G, then D7; sleigh bells from the first beat
for bar, (chord, notes) in enumerate([("G", [67, 71, 74, 79, 74, 71, 67, 71]), ("D7", [66, 69, 72, 74, 72, 69, 66, 62])]):
    for k, m in enumerate(notes):
        add(bell(m + 12, 0.5 * BEAT), at(bar, 0.5 * k), 0.20 * (0.75 + 0.25 * (k % 2 == 0)), 0.35)
    comp(bar, chord, gain=0.8)

# chorus (version 2: and its second half again)
if VERSION == 2:
    # ... plus the last line once more as a tag ("one-horse open sleigh"), and a longer final chord
    MELODY, CHORDS = MELODY + MELODY[8:] + [B15, B16], CHORDS + CHORDS[8:] + ["D7", "G"]
NCHORUS = len(MELODY)
for i, (notes, chord) in enumerate(zip(MELODY, CHORDS)):
    bar = CHORUS0 + i
    for b, d, m in notes:
        add(bell(m + 12, d * BEAT), at(bar, b), 0.30, -0.15)
        add(epiano(m, 0.92 * d * BEAT), at(bar, b), 0.15, 0.1)
    comp(bar, chord)
    for b in (0, 2):
        add(kick(), at(bar, b), 0.24)
    for b in (1, 3):
        add(brush(), at(bar, b), 0.05, 0.2)

# sleigh bells: 8ths, accents on the beat, through the intro and chorus
for k in range(int((CHORUS0 + NCHORUS) * 8)):
    add(jingle(1.0 if k % 2 == 0 else 0.55), k * BEAT / 2, 0.11, 0.45 if k % 4 < 2 else 0.3)

# ending: a G major chord with a glockenspiel run up to the top G, bells shaking and dying away
end = at(CHORUS0 + NCHORUS)
for k, m in enumerate([67, 69, 71, 72, 74, 76, 78, 79]):
    add(bell(m + 12, 0.25 * BEAT), end + k * BEAT / 4, 0.18, 0.3)
add(bell(79 + 12, 4 * BEAT), end + 2 * BEAT, 0.32, 0.0)
add(bell(74 + 12, 4 * BEAT), end + 2 * BEAT + 0.01, 0.16, -0.3)
for k, m in enumerate([55, 59, 62, 67, 71]):
    add(epiano(m, 4.5 * BEAT), end + 2 * BEAT + 0.012 * k, 0.12, 0.2)
add(bass(43, 4.5 * BEAT), end + 2 * BEAT, 0.38, -0.1)
add(kick(), end + 2 * BEAT, 0.35)
for k in range(28):
    add(jingle(0.9 * np.exp(-k / 12)), end + k * BEAT / 4, 0.11, 0.35)

# ------------------------------------------------------------------ room reverb, fades, gentle limit
ir_n = int(SR * 1.6)
t = np.arange(ir_n) / SR
irs = [rng.normal(0, 1, ir_n) * np.exp(-t / 0.35) for _ in range(2)]
for ir in irs:
    ir[: int(0.012 * SR)] = 0
    ir /= np.sqrt(np.sum(ir ** 2))
wetL = fftconvolve(L, irs[0])[:N]
wetR = fftconvolve(R, irs[1])[:N]
hp = butter(2, 30, "highpass", fs=SR, output="sos")
out = np.stack([sosfilt(hp, L + 0.22 * wetL), sosfilt(hp, R + 0.22 * wetR)], axis=1)
tt = np.arange(N) / SR
fade = np.clip(tt / 0.02, 0, 1) * np.clip((LENGTH - tt) / 1.2, 0, 1)
out *= fade[:, None]
out = np.tanh(1.2 * out / np.abs(out).max()) / np.tanh(1.2) * 0.89     # soft-knee peak control, -1 dBFS
sf.write(sys.argv[1] if len(sys.argv) > 1 else "music.wav", out.astype(np.float32), SR, subtype="PCM_24")
print(f"[music] {LENGTH:.2f} s, {BPM:.0f} BPM, written", flush=True)
