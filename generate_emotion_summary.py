import pandas as pd
import os

def generate_emotion_summary(output_path):
    # These are the 15 emotions found in the synthetic fallback
    # with their approximate normalized coordinates.
    # We map them back to 1-9 scale to work with the script's normalization logic.
    emotions = {
        "happy":       (0.9, 0.15),
        "joy":         (0.85, 0.6),
        "fun":         (0.55, 0.35),
        "exciting":    (0.6, 0.65),
        "love":        (0.5, -0.3),
        "cheerful":    (0.45, -0.5),
        "lovely":      (0.4, -0.52),
        "sentimental": (-0.15, -0.7),
        "mellow":      (-0.2, -0.82),
        "depressing":  (-0.25, -0.4),
        "sad":         (-0.5, -0.02),
        "hate":        (-0.5, 0.15),
        "terrible":    (-0.52, 0.28),
        "shock":       (-0.5, 0.85),
        "melancholy":  (-0.8, -0.45),
    }

    data = []
    for emotion, (v_norm, a_norm) in emotions.items():
        # Map from [-1, 1] to [1, 9]
        valence = v_norm * 4 + 5
        arousal = a_norm * 4 + 5
        data.append({"Emotion": emotion, "Valence": valence, "Arousal": arousal})

    df = pd.DataFrame(data)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"Generated {output_path}")

if __name__ == "__main__":
    # Default path based on the project structure
    path = r".\deap-dataset\metadata_xls\emotion_summary.csv"
    generate_emotion_summary(path)
