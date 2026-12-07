from music21 import converter, note


def read_notes(midi_path):
    midi = converter.parse(midi_path)
    return [str(el.pitch) for el in midi.recurse().notes if isinstance(el, note.Note)]


sample_file = "midi_dataset/Abhogi_1.mid"
generated_file = "generated_music.mid"

sample_notes = read_notes(sample_file)
generated_notes = read_notes(generated_file)

print("=== 1. Dataset Sample (Abhogi_1.mid) ===")
print("Total notes :", len(sample_notes))
print("Unique notes:", sorted(set(sample_notes)))
print("First 15    :", sample_notes[:15])

print("\n=== 2. AI Generated Music (generated_music.mid) ===")
print("Total notes :", len(generated_notes))
print("Unique notes:", sorted(set(generated_notes)))
print("First 15    :", generated_notes[:15])
