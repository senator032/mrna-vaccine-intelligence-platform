"""Explicitly opt-in remote inference. No identifiers, labels or credentials in logs."""
import os
import httpx
from langchain_core.runnables import RunnableLambda


def openai_generator(system):
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise RuntimeError('Set OPENAI_API_KEY for the OpenAI provider.')
    model = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')

    def generate(request):
        response = httpx.post('https://api.openai.com/v1/chat/completions',
            headers={'Authorization': 'Bearer '+key}, timeout=90,
            json={'model': model, 'store': False, 'response_format': {'type': 'json_object'},
                  'messages': [{'role':'system','content':system},
                               {'role':'user','content':request['prompt']}]})
        response.raise_for_status()
        return response.json()['choices'][0]['message'].get('content') or ''
    return RunnableLambda(generate)
