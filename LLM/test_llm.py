"""Send a small test prompt to a local Ollama model."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import config


def request_json(url, payload=None):
    data = None
    headers = {}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(url, data=data, headers=headers)

    try:
        with urlopen(request, timeout=config.REQUEST_TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama returned HTTP {error.code}: {details}"
        ) from error
    except URLError as error:
        reason = error.reason
        if isinstance(reason, TimeoutError):
            raise RuntimeError(
                f"Timed out connecting to Ollama at {config.OLLAMA_BASE_URL}. "
                "Check that Ollama is running and try again."
            ) from error
        raise RuntimeError(
            f"Cannot connect to Ollama at {config.OLLAMA_BASE_URL}. "
            "Start it with `ollama serve` or the Ollama app, then retry."
        ) from error
    except TimeoutError as error:
        raise RuntimeError(
            f"Timed out connecting to Ollama at {config.OLLAMA_BASE_URL}. "
            "Check that Ollama is running and try again."
        ) from error
    except json.JSONDecodeError as error:
        raise RuntimeError("Ollama returned an invalid JSON response.") from error


def find_model(models, requested_model):
    requested_name, separator, requested_tag = requested_model.partition(":")

    for model in models:
        installed_name = model.get("name") or model.get("model", "")
        installed_base, installed_separator, installed_tag = installed_name.partition(":")

        if installed_base != requested_name:
            continue
        if not separator or requested_tag == installed_tag:
            return installed_name

    return None


def main():
    base_url = config.OLLAMA_BASE_URL.rstrip("/")

    try:
        model_data = request_json(f"{base_url}/api/tags")
        installed_model = find_model(
            model_data.get("models", []),
            config.MODEL,
        )

        if installed_model is None:
            raise RuntimeError(
                f"Model '{config.MODEL}' is not installed. "
                f"Download it with `ollama pull {config.MODEL}`."
            )

        result = request_json(
            f"{base_url}/api/generate",
            {
                "model": installed_model,
                "prompt": config.PROMPT,
                "stream": False,
            },
        )
        answer = result.get("response", "").strip()
        if not answer:
            raise RuntimeError("Ollama completed the request without a response.")

    except RuntimeError as error:
        raise SystemExit(f"LLM test failed: {error}") from error

    print(f"Model: {installed_model}")
    print(f"Prompt: {config.PROMPT}")
    print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
