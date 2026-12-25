# Pronunciator

Single-word English pronunciation assessment for Indian English learners using open-source phoneme recognition (`wav2vec2`), CMUdict/G2P, and accent-aware weighted phonetic alignment.

Project lives in `D:\pronunciator` with `.venv` inside it and Hugging Face cache at `D:\hf_cache`.

## Architecture (v1)

1. **G2P (`src/g2p.py`)**: Looks up all standard pronunciations in `cmudict` with `g2p_en` fallback for OOV words, converting ARPAbet to normalized IPA tokens.
2. **Audio Preprocessing (`src/audio.py`)**: Reads WAV/FLAC/OGG, resamples to 16 kHz mono, trims leading/trailing silence via energy VAD, normalizes peak amplitude, and rejects silent/clipped clips.
3. **Phoneme Recognition (`src/recognizer.py`)**: Runs `Wav2Vec2ForCTC` on CUDA (FP16 by default for 4 GB VRAM safety, with automatic CPU fallback on OOM) or CPU. Supports CTC logit masking (`restrict_vocab`) to English IPA + Indian-English variants while logging any non-allowed tokens emitted by unrestricted decoding.
4. **Accent-Aware Aligner (`src/aligner.py`)**: Weighted Needleman-Wunsch alignment configured via `config.yaml`:
   - `ok` (`0.0`): exact match or transcription equivalence.
   - `accent_ok` (`0.05–0.84`): acceptable Indian English realizations (e.g., dental stops `[t̪ʰ]/[d̪]` for `/θ/`/`/ð/`, monophthongized `/eɪ/`/`/oʊ/`), optional soft tip, never fails.
   - `fix` (`>= 0.85`): intelligibility/meaning-changing errors (e.g., `/θ/→/s/` or `/f/`, `/ð/→/z/`, `/v/↔/w/`, `/ʃ/↔/s/`, `/z/→/dʒ/`, epenthetic vowel before `/s/+C`).

## Phase 1 CLI

```powershell
# Activate venv
D:\pronunciator\.venv\Scripts\Activate.ps1

# Record the 6 Phase 1 test clips (think, vine, ship, sink, wine, sip)
python scripts/record_clips.py

# Assess clips on CUDA & CPU, comparing restricted vs unrestricted CTC decoding
python cli.py batch think=samples/think.wav vine=samples/vine.wav ship=samples/ship.wav sink=samples/sink.wav wine=samples/wine.wav sip=samples/sip.wav --device both --vocab-mode compare
```

## Tests

```powershell
python -m pytest -v
```
