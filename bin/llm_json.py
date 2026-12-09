"""Asking an OpenAI-compatible chat model for a JSON object (annotate.py's highlight pass and
recap.py's director)."""
import json
import re
from urllib.parse import urlparse

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def parse_json(text):
    """The first JSON object in a reply, ignoring code fences and text around it."""
    match = re.search(r"\{[\s\S]*\}", text or "")
    if not match:
        raise ValueError(f"no JSON object in the reply: {str(text)[:200]!r}")
    return json.loads(match.group(0))


def output_format(base_url, schema, name):
    """The response_format to request: a strict JSON schema from OpenAI's own API, a JSON object
    from a local server (Ollama, LM Studio), and nothing from other hosts, which don't all accept
    either; the prompt asks for JSON regardless."""
    host = urlparse(str(base_url or "")).hostname or ""
    if schema and (host == "api.openai.com" or host.endswith(".openai.com")):
        return {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}}
    if host in LOCAL_HOSTS or re.fullmatch(r"(10|127|172|192)\.[\d.]+", host):
        return {"type": "json_object"}
    return None


def chat_json(client, model, system, user, schema=None, name="result", reasoning_effort=None):
    """Sends one chat request and returns (the reply's JSON object, token usage or None). Asks for
    `reasoning_effort` where given, and retries without it if the model doesn't take one."""
    request = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    response_format = output_format(getattr(client, "base_url", None), schema, name)
    if response_format:
        request["response_format"] = response_format
    if reasoning_effort:
        request["reasoning_effort"] = reasoning_effort
    try:
        response = client.chat.completions.create(**request)
    except Exception as error:
        if "reasoning_effort" not in request or "reasoning" not in str(error).lower():
            raise
        del request["reasoning_effort"]
        response = client.chat.completions.create(**request)
    return parse_json(response.choices[0].message.content), getattr(response, "usage", None)
