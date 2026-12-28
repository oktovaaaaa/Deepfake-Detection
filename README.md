# Fake News Detection

A course project that reads Indonesian text and says whether it leans hoax or valid.

![Fake News Detection](docs/cover.webp)

## How it works

1. **Paste the text** of a news story or a social media post.
2. **The model reads it.** It combines IndoBERT with a BiLSTM and was trained on 49 thousand texts.
3. **Get one answer:** leans hoax, leans valid, or not sure.

| One box, one answer | Test set and new claims |
| --- | --- |
| ![Answer](docs/answer.webp) | ![Findings](docs/findings.webp) |

## Findings

- The model got 97% of the test set right, but only 63% of 506 new claims already rated by fact-checkers.
- It reads writing style, not facts. It caught 91% of the false claims but recognized only 34% of the true ones, so it should not be used to decide what is true.

Dataset, training, and how to run the project: [FLOW.md](FLOW.md).

## Credits

Group project for the course *AI untuk Deteksi Misinformasi dan Deepfake* at Institut Teknologi Del, by [oktovaaaaa](https://github.com/oktovaaaaa), [Laura-Aurelia](https://github.com/Laura-Aurelia), [glory2107](https://github.com/glory2107), and [joyceajaa](https://github.com/joyceajaa).
