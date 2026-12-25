# Standing Rules for Pronunciator

- Keep the existing pipeline: `src/g2p.py`, `src/audio.py`, `src/recognizer.py`, `src/aligner.py`, `src/assess.py`. Extend it, do not rewrite it.
- All thresholds, costs and tips live in `config.yaml`, never in code.
- The server processes recordings in memory only and never writes them to disk, a database or logs. The web page saves the user's recordings in their own browser so they can be replayed. Clips recorded on purpose by the developer in `samples/` and `eval/data/` are the only files.
- Never commit secrets, `.env` files, keystores, model weights or voice recordings.
- Never weaken, skip or delete a test to make it pass.
- Development is on Windows with PowerShell and an RTX 3050 4 GB. Everything must also run on CPU on Linux.
- Do only the task in the current prompt. Run the full test suite at the end and show the output.
