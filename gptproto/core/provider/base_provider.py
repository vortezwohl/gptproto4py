import os

from vortezwohl.io import HttpClient


class BaseProvider:
    def __init__(self, model_name: str, **kwargs):
        self._model_name = model_name
        self._url = ...
        self._http_client = HttpClient(**kwargs)

    @property
    def api_key(self):
        return os.getenv('GPTPROTO_API_KEY')

    def __call__(self, message: str, temperature: float, top_p: float, **kwargs) -> tuple:
        ...
