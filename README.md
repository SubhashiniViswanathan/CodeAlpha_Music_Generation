# AI Music Generation with LSTM

An AI-based Music Generation project built with **Python**, **PyTorch**, **music21**, and **NumPy** for **CodeAlpha AI Internship - Task 3**. It prepares MIDI note sequences from Carnatic raga swarasthanas (or custom MIDI files), trains a deep learning LSTM sequence model, and generates a new playable MIDI composition (`generated_music.mid`).

## Features
- Automatic MIDI dataset generation using Carnatic raga swara-to-MIDI mappings (with support for custom `.mid` files)
- Note and chord sequence extraction and preprocessing powered by `music21`
- Multi-layer LSTM sequence model built in PyTorch for learning melodic transitions
- Generates new note sequences and exports them as a playable `generated_music.mid` file

## Project Structure
```text
CodeAlpha_Music_Generation/
├── music_generator.py
├── generated_music.mid
├── requirements.txt
└── README.md