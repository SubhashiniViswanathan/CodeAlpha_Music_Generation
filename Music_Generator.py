import os
import numpy as np
import torch
import torch.nn as nn
from music21 import converter, instrument, note, chord, stream

# Swarasthana to MIDI note mapping (from Carnatic raga notes)
SWARA_TO_MIDI = {
    "S": "C4",
    "R1": "C#4",
    "R2": "D4",
    "G2": "Eb4",
    "G3": "E4",
    "M1": "F4",
    "M2": "F#4",
    "P": "G4",
    "D1": "Ab4",
    "D2": "A4",
    "N2": "Bb4",
    "N3": "B4",
}

# Raga note patterns
RAGA_DICT = {
    "Mayamalavagowla": ["S", "R1", "G3", "M1", "P", "D1", "N3"],
    "Kharaharapriya": ["S", "R2", "G2", "M1", "P", "D2", "N2"],
    "Sankarabharanam": ["S", "R2", "G3", "M1", "P", "D2", "N3"],
    "Mechakalyani": ["S", "R2", "G3", "M2", "P", "D2", "N3"],
    "Hanumatodi": ["S", "R1", "G2", "M1", "P", "D1", "N2"],
    "Mohanam": ["S", "R2", "G3", "P", "D2"],
    "Hamsadhwani": ["S", "R2", "G3", "P", "N3"],
    "Hindolam": ["S", "G2", "M1", "D1", "N2"],
    "Madhyamavati": ["S", "R2", "M1", "P", "N2"],
    "SuddhaDhanyasi": ["S", "G2", "M1", "P", "N2"],
    "Abhogi": ["S", "R2", "G2", "M1", "D2"],
    "Sivaranjani": ["S", "R2", "G2", "P", "D2"],
    "Chakravakam": ["S", "R1", "G3", "M1", "P", "D2", "N2"],
    "Shanmukhapriya": ["S", "R2", "G2", "M2", "P", "D1", "N2"],
    "Keeravani": ["S", "R2", "G2", "M1", "P", "D1", "N3"],
    "Harikambhoji": ["S", "R2", "G3", "M1", "P", "D2", "N2"],
    "Pantuvarali": ["S", "R1", "G3", "M2", "P", "D1", "N3"],
    "Simhendramadhyamam": ["S", "R2", "G2", "M2", "P", "D1", "N3"],
    "Latangi": ["S", "R2", "G3", "M2", "P", "D1", "N3"],
    "Charukesi": ["S", "R2", "G3", "M1", "P", "D1", "N2"],
}


def build_midi_dataset(dataset_dir="midi_dataset", samples_per_raga=5, notes_per_file=24):
    """Creates sample MIDI files from raga note sequences if dataset folder is empty."""
    os.makedirs(dataset_dir, exist_ok=True)
    existing_midis = [f for f in os.listdir(dataset_dir) if f.lower().endswith((".mid", ".midi"))]
    if existing_midis:
        return [os.path.join(dataset_dir, f) for f in existing_midis]

    created_files = []
    for raga, swaras in RAGA_DICT.items():
        for i in range(samples_per_raga):
            seq = [np.random.choice(swaras) for _ in range(notes_per_file)]
            offset = 0.0
            midi_notes = []
            for sw in seq:
                n = note.Note(SWARA_TO_MIDI[sw])
                n.offset = offset
                n.storedInstrument = instrument.Piano()
                midi_notes.append(n)
                offset += 0.5

            filepath = os.path.join(dataset_dir, f"{raga}_{i+1}.mid")
            stream.Stream(midi_notes).write("midi", fp=filepath)
            created_files.append(filepath)

    return created_files


def extract_notes_from_midis(midi_files):
    """Parses MIDI files using music21 and extracts note/chord sequences."""
    notes = []
    for file_path in midi_files:
        try:
            midi = converter.parse(file_path)
            parts = instrument.partitionByInstrument(midi)
            elements = parts.parts[0].recurse() if parts else midi.flat.notes
            for el in elements:
                if isinstance(el, note.Note):
                    notes.append(str(el.pitch))
                elif isinstance(el, chord.Chord):
                    notes.append(".".join(str(p) for p in el.normalOrder))
        except Exception:
            continue
    return notes


class MusicGeneratorLSTM(nn.Module):
    """Deep learning LSTM sequence model for music generation."""

    def __init__(self, vocab_size, embed_dim=64, hidden_size=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        emb = self.embedding(x)
        lstm_out, _ = self.lstm(emb)
        last_step = lstm_out[:, -1, :]
        return self.fc(last_step)


def prepare_sequences(notes, seq_length=8):
    pitchnames = sorted(set(notes))
    vocab_size = len(pitchnames)
    note_to_int = {n: idx for idx, n in enumerate(pitchnames)}
    int_to_note = {idx: n for idx, n in enumerate(pitchnames)}

    if len(notes) <= seq_length:
        notes = notes * (seq_length + 2)

    X, y = [], []
    for i in range(len(notes) - seq_length):
        seq_in = notes[i : i + seq_length]
        seq_out = notes[i + seq_length]
        X.append([note_to_int[n] for n in seq_in])
        y.append(note_to_int[seq_out])

    return (
        torch.tensor(X, dtype=torch.long),
        torch.tensor(y, dtype=torch.long),
        X,
        note_to_int,
        int_to_note,
        vocab_size,
    )


def save_generated_midi(predicted_notes, output_path="generated_music.mid"):
    """Converts generated note sequence into a playable MIDI file."""
    offset = 0.0
    output_stream_items = []

    for token in predicted_notes:
        if "." in token or token.isdigit():
            chord_notes = []
            for p in token.split("."):
                n = note.Note(int(p))
                n.storedInstrument = instrument.Piano()
                chord_notes.append(n)
            c = chord.Chord(chord_notes)
            c.offset = offset
            output_stream_items.append(c)
        else:
            n = note.Note(token)
            n.offset = offset
            n.storedInstrument = instrument.Piano()
            output_stream_items.append(n)
        offset += 0.5

    midi_stream = stream.Stream(output_stream_items)
    midi_stream.write("midi", fp=output_path)
    return output_path


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    print("Step 1: Preparing MIDI dataset...")
    midi_files = build_midi_dataset(dataset_dir="midi_dataset", samples_per_raga=5, notes_per_file=24)
    print(f"Total MIDI files ready: {len(midi_files)}")

    print("Step 2: Extracting note sequences with music21...")
    notes = extract_notes_from_midis(midi_files)
    print(f"Total extracted notes: {len(notes)}")

    seq_length = 8
    X_tensor, y_tensor, raw_X, _, int_to_note, vocab_size = prepare_sequences(notes, seq_length=seq_length)

    print("Step 3: Training LSTM music generation model...")
    model = MusicGeneratorLSTM(vocab_size=vocab_size, embed_dim=64, hidden_size=128)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    epochs = 50
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}] - Loss: {loss.item():.4f}")

    print("Step 4: Generating new music sequence...")
    model.eval()
    start_idx = int(np.random.randint(0, len(raw_X)))
    pattern = raw_X[start_idx].copy()
    generated_notes = []

    with torch.no_grad():
        for _ in range(60):
            inp = torch.tensor([pattern], dtype=torch.long)
            logits = model(inp)
            probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
            next_idx = int(np.random.choice(range(vocab_size), p=probs))
            generated_notes.append(int_to_note[next_idx])
            pattern.append(next_idx)
            pattern = pattern[1:]

    out_midi = save_generated_midi(generated_notes, output_path="generated_music.mid")
    print(f"Step 5: Done! Generated MIDI saved at '{out_midi}'.")


if __name__ == "__main__":
    main()
