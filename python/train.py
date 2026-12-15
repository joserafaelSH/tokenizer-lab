import time
from pathlib import Path

from minitok.basic import BasicTokenizer

ROOT = Path(__file__).resolve().parent.parent

FILE_NAME = "kakashi_hatake.txt"


def main():
    start_time = time.perf_counter()

    data_path = ROOT / "data" / FILE_NAME
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()

    models_path = ROOT / "models"
    models_path.mkdir(parents=True, exist_ok=True)

    tokenizer = BasicTokenizer()
    tokenizer.train(text, vocab_size=512, verbose=True)

    model_path = models_path / "basic.model"
    tokenizer.save(model_path)

    end_time = time.perf_counter()
    print(f"Training completed in {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    main()