import csv
from typing import Callable


class Store:
    _fieldnames = ['text', 'is_toxic']

    def __init__(
            self, 
            filename: str = 'dataset.csv', 
            write_init_header: bool = True
        ) -> None:
        self._filename = filename
        self._write_init_header = write_init_header
        self._init_header_written = False

    def save(self, text: str, is_toxic: bool) -> None:
        def callback(writer: csv.DictWriter) -> None:
            writer.writerow({'text': text, 'is_toxic': is_toxic})

        self._save(callback)

    def save_all(self, items: list[dict]) -> None:
        if any('text' not in i or 'is_toxic' not in i for i in items):
            raise ValueError('One of items do not comform to save structure')
        
        def callback(writer: csv.DictWriter) -> None:
            writer.writerows(items)

        self._save(callback)
    
    def get_all(self) -> list[dict]:
        with open(self._filename, 'r', encoding='utf-8') as file:
            reader = csv.reader(file)
            next(reader, None)  # Пропускаем шапку
            return list({'text': x[0], 'is_toxic': x[1] == 'True'} for x in reader)
   
    def _save(self, callback: Callable[[csv.DictWriter], None]) -> None:
        if self._write_init_header and not self._init_header_written:
            self._create_file_and_handle_writer(callback)
        else:
            self._handle_writer(callback)

    def _create_file_and_handle_writer(
            self, 
            callback: Callable[[csv.DictWriter], None]
    ) -> None:
        with open(self._filename, 'w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=self._fieldnames)
            writer.writeheader()
            callback(writer)
        
        self._init_header_written = True

    def _handle_writer(self, callback: Callable[[csv.DictWriter], None]) -> None:
        with open(self._filename, 'a+', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=self._fieldnames)
            callback(writer)
