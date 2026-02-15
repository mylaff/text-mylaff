from json import dumps, loads

import requests


class Marker:
    def get_label_for(self, text: str) -> bool:
        data = {
            'model': 'mistral',
            'prompt': self._prepare_prompt(text)
        }
        headers = {
            'Content-Type': 'application/json'
        }
        response = requests.post(
            url = 'http://localhost:11434/api/generate',
            data = dumps(data),
            headers=headers
        )

        jsons = response.text.split('\n')

        return self._process_response(jsons)

    @staticmethod
    def _prepare_prompt(text: str) -> str:
        return (
            'Тебе будет дано сообщение для проверки на наличие токсичности. ' +
            'Ответь True, если сообщение содержит признаки токсичности или агрессии, ' +
            'или False, если сообщение не содержит признаков токсичности или агрессии. ' +
            'Для ответа используй только одно слово: True или False, без пояснений. ' +
            'Признаками токсичности являются: выраженные оскорбления лица или группы лиц, ' +
            'призывы к агрессии, расизм, сексизм, нацизм или иные формы ксенофобии. Язык сообщения, ' +
            'написание транслитом, использование слов-синонимов или эмодзи для передачи того же смысла ' +
            'так же являются признаком токсичности. Не является токсичностью высказывание собственного ' +
            'мнения, NSFW-материалы, комплементарная оценка. ' +
            'Сообщение: ' +
            f'"{text}"'
        )
    
    @staticmethod
    def _process_response(jsons: list[str]) -> bool:
        jsons = filter(lambda x: len(x.strip()) > 0, jsons)
        jsons = map(loads, jsons)
        jsons = filter(lambda x: 'response' in x and len(x['response'].strip()) > 0, jsons)
        responses = list(map(lambda x: x['response'].lower().strip(), jsons))

        return any(r in ('true', '1', 'yes') for r in responses)
    