"""Pass 6: MIDI file export and synthesized audio generation (pure Python without fluidsynth)."""

import io
import logging
from pathlib import Path
from typing import Optional, Union
import mido
import numpy as np
from scipy.io import wavfile

import config
from swaralens.schema import SheetTranscription

logger = logging.getLogger(__name__)


def midi_pitch_to_freq(midi_pitch: int) -> float:
    """Convert standard MIDI pitch number to frequency in Hertz."""
    return 440.0 * (2.0 ** ((midi_pitch - 69.0) / 12.0))


def render_midi(
    transcription: SheetTranscription,
    output_path: Optional[Union[str, Path]] = None,
) -> mido.MidiFile:
    """Generate a standard MIDI file from a SheetTranscription."""
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    # Set Tempo
    tempo_bpm = transcription.tempo_bpm or config.DEFAULT_TEMPO_BPM
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm)))
    track.append(mido.MetaMessage("track_name", name=transcription.title or "Swara Lens Composition"))

    # Track delta time in ticks
    ticks_per_beat = mid.ticks_per_beat
    pending_delta = 0

    for line in transcription.lines:
        for bar in line.bars:
            for note in bar.notes:
                duration_ticks = int(note.duration_beats * ticks_per_beat)

                if note.midi_pitch is None or note.swara == "rest":
                    # Rest: accumulate delta delay without playing note
                    pending_delta += duration_ticks
                else:
                    pitch = max(0, min(127, note.midi_pitch))
                    # Note on
                    track.append(mido.Message("note_on", note=pitch, velocity=85, time=pending_delta))
                    pending_delta = 0
                    # Note off
                    track.append(mido.Message("note_off", note=pitch, velocity=64, time=duration_ticks))

    track.append(mido.MetaMessage("end_of_track", time=0))

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mid.save(str(out))
        logger.info("MIDI file saved to: %s", out)

    return mid


def midi_to_bytes(mid: mido.MidiFile) -> bytes:
    """Export a MidiFile object to in-memory bytes."""
    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()


def synthesize_wav(
    transcription: SheetTranscription,
    output_path: Optional[Union[str, Path]] = None,
    sample_rate: int = config.AUDIO_SAMPLE_RATE,
) -> bytes:
    """Synthesize audio (WAV) using numpy and an acoustic harmonium/flute timbre with ADSR envelope."""
    tempo_bpm = transcription.tempo_bpm or config.DEFAULT_TEMPO_BPM
    seconds_per_beat = 60.0 / tempo_bpm

    audio_chunks = []

    for line in transcription.lines:
        for bar in line.bars:
            for note in bar.notes:
                duration_sec = note.duration_beats * seconds_per_beat
                num_samples = int(duration_sec * sample_rate)
                if num_samples <= 0:
                    continue

                if note.midi_pitch is None or note.swara == "rest":
                    # Silence chunk
                    chunk = np.zeros(num_samples, dtype=np.float32)
                else:
                    freq = midi_pitch_to_freq(note.midi_pitch)
                    t = np.linspace(0, duration_sec, num_samples, endpoint=False)

                    # Rich Indian Harmonium / Flute timbre:
                    # Fundamental + 2nd Harmonic + 3rd Harmonic
                    signal = (
                        1.00 * np.sin(2.0 * np.pi * freq * t)
                        + 0.35 * np.sin(2.0 * np.pi * 2.0 * freq * t)
                        + 0.15 * np.sin(2.0 * np.pi * 3.0 * freq * t)
                        + 0.05 * np.sin(2.0 * np.pi * 4.0 * freq * t)
                    )

                    # Apply ADSR envelope to remove clicks and simulate breathing instrument
                    attack_time = min(0.02, duration_sec * 0.15)
                    release_time = min(0.03, duration_sec * 0.20)

                    attack_len = int(attack_time * sample_rate)
                    release_len = int(release_time * sample_rate)

                    envelope = np.ones(num_samples, dtype=np.float32)
                    if attack_len > 0:
                        envelope[:attack_len] = np.linspace(0, 1, attack_len)
                    if release_len > 0:
                        envelope[-release_len:] = np.linspace(1, 0, release_len)

                    chunk = (signal * envelope).astype(np.float32)

                audio_chunks.append(chunk)

    if not audio_chunks:
        # 1-second silence fallback
        full_audio = np.zeros(sample_rate, dtype=np.float32)
    else:
        full_audio = np.concatenate(audio_chunks)

    # Normalize audio to prevent clipping (-1.0 to 1.0)
    max_amp = np.max(np.abs(full_audio))
    if max_amp > 0:
        full_audio = full_audio / max_amp * 0.85

    # Convert to 16-bit PCM
    pcm_audio = (full_audio * 32767).astype(np.int16)

    # Write to in-memory WAV buffer
    wav_buf = io.BytesIO()
    wavfile.write(wav_buf, sample_rate, pcm_audio)
    wav_bytes = wav_buf.getvalue()

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(wav_bytes)
        logger.info("Synthesized WAV saved to: %s", out)

    return wav_bytes
