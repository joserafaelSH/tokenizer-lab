class ByteTokenizer:
    
    def __init__(self):
        self.encoding = "utf-8"  

    def encode(self, text: str) -> list[int]:
        # text -> UTF-8 bytes -> list of integers
        return list(text.encode(self.encoding))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode(self.encoding, errors="replace")

class CharTokenizer:
    def __init__(self):
        self.char_to_id = {}
        self.id_to_char = {}

    def train(self, text: str) -> None:
        # build two dicts: char -> id and id -> char
        unique_chars = sorted(set(text))
        self.char_to_id = {char: idx for idx, char in enumerate(unique_chars)}
        self.id_to_char = {idx: char for idx, char in enumerate(unique_chars)}


    def encode(self, text: str) -> list[int]:
        return [self.char_to_id[char] for char in text]

    def decode(self, ids: list[int]) -> str:
        return ''.join(self.id_to_char[i] for i in ids)