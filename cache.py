from json import load, dump
from typing import Any, Callable, Iterable

K = Iterable[Any] | str


class Cache:
    def __init__(self, filename: str):
        self._filename = filename
        self._in_memory = dict()
        self.load()

    def set(self, key: K, value: Any, dump: bool = True) -> None:
        self._in_memory[self._get_key(key)] = value

        if dump:
            self.dump()

    def get(self, key: K, raise_if_none: bool = True) -> Any | None:
        key = self._get_key(key)

        if not self.has(key) and raise_if_none:
            raise KeyError(f'Key {key} not found')
        return self._in_memory.get(key, None)

    def get_or_compute(
            self, 
            key: K, 
            fallback: Callable[[], Any],
            dump: bool = True
    ) -> Any:
        key = self._get_key(key)

        if not self.has(key):
            print(f'Entry with key "{key} was not found in cache and will be computed."')
            self.set(key, fallback(), dump)
        return self.get(key)

    def has(self, key: K) -> bool:
        return self._get_key(key) in self._in_memory

    def load(self) -> None:
        try:
            with open(self._filename, 'r', encoding='utf-8') as file:
                self._in_memory = load(file)
        except FileNotFoundError:
            with open(self._filename, 'w', encoding='utf-8') as file:
                file.write('{}')
                self._in_memory = dict()

    def dump(self) -> None:
        with open(self._filename, 'w', encoding='utf-8') as file:
            dump(self._in_memory, file, ensure_ascii=False, indent=2)

    @staticmethod
    def _get_key(key: Iterable[Any] | str):
        if isinstance(key, str):
            return key
        if isinstance(key, (tuple, list)):
            return ".".join(list(map(str, key)))
        return str(key)
