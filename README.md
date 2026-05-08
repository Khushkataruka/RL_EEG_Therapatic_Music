# 🎵 Helping People Feel Better with Music & AI

Hey there! This is our project where we tried to figure out if an AI could actually understand music well enough to help someone change their mood. Imagine you're feeling really angry or stressed, and you want to feel "happy" or "calm" but you don't know what to listen to. We built a Reinforcement Learning (RL) system that acts like a Master DJ, picking a 6-song journey to get you to that happy place.

## 🎧 The Data: What we worked with
We used the **DEAP dataset**. It's basically a bunch of data from 32 people who listened to 40 different songs and told us exactly how those songs made them feel on a scale of 1 to 9 for things like "Valence" (how pleasant it was) and "Arousal" (how intense it felt). We took all that raw feedback and turned it into a "map" of human emotion.

## 💡 The "Big Ideas" that actually worked
When we started, the models in this field weren't doing so great—usually ending up about 57 degrees away from the target. We tried a few things that made our results way better:

1.  **The "Master DJ" Action Pool**: Usually, people only let the AI pick from songs that *one* person had heard. That's like a DJ with only 40 records—eventually, they run out of options. We combined everything. We gave our AI a "Global Pool" of over **1,200 song responses**. This meant the AI always had the perfect song for the moment, no matter where you started.
2.  **Stopping the "Loop" (Reward Shaping)**: We noticed our AI sometimes got lazy and would just play the same type of song over and over without actually changing your mood. We had to get tough with it. We added a **stagnation penalty** of -100. It was our way of telling the agent: *"If you don't move the listener's mood, you're failing!"*
3.  **The 20x20 Grid**: We divided the emotional map into 400 tiny squares. It's like a chessboard for your feelings, and our AI learned exactly which moves would get you to the "Happy" corner.

## 🤖 The Robots we trained
We didn't just try one AI; we tried four!
*   **Q-Learning**: The classic "greedy" learner.
*   **SARSA**: The "cautious" learner. This one ended up being our favorite because it actually accounts for the fact that it might make mistakes during training.
*   **Double Q & Double SARSA**: These are the "smart" versions that use two brains to make sure they aren't overestimating how good a song is.

## 🚀 How to see it in action
If you want to run this yourself and see the plots we made:

1.  **Get the gear**:
    ```powershell
    pip install -r requirements.txt
    ```
2.  **Start the show**:
    ```powershell
    python music_emotion_compare.py --episodes 1000 --grid_search
    ```

## 🏆 The Results (We actually beat the paper!)
We were honestly blown away by how well this worked. While the original paper was way off target, our **SARSA** model got **28 out of 32 people** within 30 degrees of their goal. 

| AI Model | Success Rate (<30°) | Average Error |
| :--- | :---: | :--- |
| **SARSA (Our Best)** | **88%** | **19.2°** |
| Double SARSA | 84% | 19.2° |
| Q-Learning | 63% | 25.8° |
| *Original Paper* | *N/A* | *57.0°* |

**The bottom line**: Music is powerful, but when you give an AI 1,200 songs and tell it exactly what NOT to do (stagnate), it becomes an incredible tool for mood regulation.

---
*Created with 💙 by Khush, Harshit, and Muzammil.*
