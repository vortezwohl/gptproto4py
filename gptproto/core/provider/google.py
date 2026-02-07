from overrides import override

from gptproto.core.provider.base_provider import BaseProvider


class GoogleProvider(BaseProvider):
    def __init__(self, model_name: str):
        super().__init__(model_name=model_name)
        self._url = f'https://gptproto.com/v1beta/models/{model_name}:generateContent'

    @override
    def __call__(self, message: str, temperature: float, top_p: float, full_returns: bool = False, **kwargs) -> tuple:
        resp = self._http_client.post(url=self._url, data={
            'contents': [{
                'role': 'user',
                'parts': [{
                    'text': message
                }]
            }],
            'generationConfig': {
                'temperature': temperature,
                'topP': top_p,
                'seed': int(kwargs.get('seed', 42)),
                'maxOutputTokens': int(kwargs.get('max_token', 65535)) + 1,
                'thinkingConfig': {
                    'includeThoughts': True,
                    'thinkingBudget': int(kwargs.get('thinking_budget', 1024)) + 1
                },
                'safetySettings': [
                    {
                        'category': 'HARM_CATEGORY_HATE_SPEECH',
                        'threshold': 'BLOCK_NONE'
                    }, {
                        'category': 'HARM_CATEGORY_VIOLENCE',
                        'threshold': 'BLOCK_NONE'
                    }, {
                        'category': 'HARM_CATEGORY_SEXUALLY_EXPLICIT',
                        'threshold': 'BLOCK_NONE'
                    }, {
                        'category': 'HARM_CATEGORY_DANGEROUS_CONTENT',
                        'threshold': 'BLOCK_NONE'
                    }
                ]
            }
        }, headers={
            'Content-Type': 'application/json',
            'Authorization': self.api_key
        }).json()
        cot = resp['candidates'][0]['content']['parts'][0]['text']
        output = resp['candidates'][0]['content']['parts'][1]['text']
        usage = resp['usageMetadata']
        if not full_returns:
            return output
        return cot, output, usage
