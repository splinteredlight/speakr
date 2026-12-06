"""
Anthropic (Claude) provider for the LLM calls -- fork addition.

A role whose base URL points at anthropic.com is served through the Anthropic
SDK instead of the OpenAI client. ``complete`` returns OpenAI-shaped response
objects (or, for a stream, OpenAI-shaped chunks), so the callers of
src/services/llm.py need no changes. llm.py's ``_run_completion`` is the only
caller: it keeps the budget check, token tracking, logging and error path.

Kept in its own module so that merging upstream changes to llm.py stays a
matter of re-adding the few routing lines there.
"""

import logging
import os
import re
import threading

from src.services import llm_config

try:
    from anthropic import Anthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

logger = logging.getLogger(__name__)


def handles(base_url):
    """Whether a role's base URL points at Anthropic."""
    return 'anthropic.com' in (base_url or '').lower()


def _base_url(url):
    """Normalize a base URL for the Anthropic SDK (strip trailing /v1 if present)."""
    url = (url or '').rstrip('/')
    if url.endswith('/v1'):
        url = url[:-3]
    return url or None


# Anthropic SDK clients, one per (key, server, timeouts, retries). Upstream
# resolves the model configuration at call time since 0.11.4 (models can be
# assigned in the admin panel without a restart), so the clients are built on
# first use instead of at import and follow a changed configuration.
_clients = {}
_clients_lock = threading.Lock()


def client_for(api_key, base_url):
    """The Anthropic SDK client for a key and server, built once per configuration."""
    if not HAS_ANTHROPIC:
        from src.services.llm import LLMNotConfiguredError
        raise LLMNotConfiguredError(
            "The model's base URL points at Anthropic but the anthropic SDK client "
            "is unavailable (is the 'anthropic' package installed?)")
    runtime = llm_config.runtime_settings()
    signature = (api_key, _base_url(base_url), runtime.connect_timeout,
                 float(runtime.request_timeout), runtime.write_timeout, runtime.max_retries)
    with _clients_lock:
        cl = _clients.get(signature)
        if cl is None:
            # anthropic SDK 1.x is built on httpx2: a Timeout from the old
            # ``httpx`` package makes every request die with "'Timeout' object
            # cannot be interpreted as an integer" (surfaced as
            # APIConnectionError), so build the SDK's own Timeout type.
            try:
                from anthropic import Timeout as _AnthropicTimeout
                timeout = _AnthropicTimeout(
                    connect=runtime.connect_timeout, read=float(runtime.request_timeout),
                    write=runtime.write_timeout, pool=30.0)
            except ImportError:  # very old SDK without the export
                timeout = float(runtime.request_timeout)
            if len(_clients) >= 8:
                _clients.clear()
            cl = Anthropic(
                api_key=api_key or "not-needed",
                base_url=signature[1],
                timeout=timeout,
                max_retries=runtime.max_retries,
            )
            _clients[signature] = cl
        return cl


class _AttrDict:
    """Simple object that allows attribute access for OpenAI-compatible response wrapping."""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def _model_version(model_name):
    m = re.search(r'claude-(?:[a-z]+-)?(\d+)(?:-(\d{1,2})(?!\d))?', model_name or '')
    if not m:
        return None
    return int(m.group(1)), int(m.group(2) or 0)


def accepts_temperature(model_name):
    """Whether the Anthropic API still honours a sampling temperature for this model.

    anthropic SDK 1.x removed the typed ``temperature`` kwarg from
    ``messages.create()`` / ``.stream()`` (passing it is a TypeError), but the
    API itself still accepts it on Claude 3.x and Claude 4.0-4.6 and rejects it
    with a 400 on Opus 4.7+ and every Claude 5 model.  We forward it via
    ``extra_body`` only where it is accepted, so summaries keep the same
    sampling behaviour as before the SDK upgrade.
    """
    version = _model_version(model_name)
    if version is None:
        return False
    major, minor = version
    return major <= 3 or (major == 4 and minor <= 6)


def accepts_effort(model_name):
    """Whether ``output_config.effort`` is accepted: Claude 4.6 and newer."""
    version = _model_version(model_name)
    if version is None:
        return False
    major, minor = version
    return major >= 5 or (major == 4 and minor >= 6)


def complete(api_key, base_url, messages, model_name, *, temperature=0.7, max_tokens=None,
             stream=False, response_format=None, extra_body=None):
    """One completion through the Anthropic SDK, in OpenAI-compatible shape.

    ``extra_body`` is the role's configured request parameters
    (TEXT_MODEL_EXTRA_BODY or the Extra Body of an admin-panel model); it is
    applied last, as upstream does. Tools are not supported on this path.
    """
    return _request(client_for(api_key, base_url), messages, model_name,
                    temperature=temperature, max_tokens=max_tokens, stream=stream,
                    response_format=response_format, extra_body_config=extra_body)


def _request(anthropic_cl, messages, model_name, temperature=0.7, max_tokens=None,
             stream=False, response_format=None, extra_body_config=None):
    # Extract system messages (Anthropic takes system as a separate parameter)
    system_parts = []
    user_messages = []
    for msg in messages:
        if msg['role'] == 'system':
            system_parts.append(msg['content'])
        else:
            user_messages.append({'role': msg['role'], 'content': msg['content']})

    system_text = '\n\n'.join(system_parts) if system_parts else None

    # Anthropic has no response_format param — add JSON instruction to system prompt
    if response_format and response_format.get('type') == 'json_object':
        json_instruction = '\n\nIMPORTANT: You must respond ONLY with valid JSON. No other text.'
        system_text = (system_text + json_instruction) if system_text else json_instruction

    kwargs = {
        'model': model_name,
        'messages': user_messages,
        'max_tokens': max_tokens or 4096,
    }
    if system_text:
        kwargs['system'] = system_text
    # SDK 1.x has no temperature kwarg; send it in the raw body only where the
    # model still accepts it (see accepts_temperature).
    extra_body = {}
    if temperature is not None and accepts_temperature(model_name):
        extra_body['temperature'] = temperature
    # output_config.effort (Claude 4.6+ only; older models reject the field).
    # ANTHROPIC_EFFORT empty/unset => let the model use its default.
    effort = (os.environ.get('ANTHROPIC_EFFORT') or '').strip()
    if effort and accepts_effort(model_name):
        extra_body['output_config'] = {'effort': effort}
    if extra_body_config:
        extra_body.update(extra_body_config)
    if extra_body:
        kwargs['extra_body'] = extra_body

    if stream:
        return _stream(anthropic_cl, kwargs)

    # Non-streaming request (retries and timeout handled by the SDK client)
    response = anthropic_cl.messages.create(**kwargs)

    # Map response to OpenAI-compatible shape
    text = ''.join(block.text for block in response.content if block.type == 'text')

    finish_map = {'end_turn': 'stop', 'max_tokens': 'length', 'stop_sequence': 'stop'}
    finish_reason = finish_map.get(response.stop_reason, response.stop_reason)

    usage = _AttrDict(
        prompt_tokens=response.usage.input_tokens,
        completion_tokens=response.usage.output_tokens,
        total_tokens=response.usage.input_tokens + response.usage.output_tokens,
        cost=None
    )
    message = _AttrDict(content=text, refusal=None, tool_calls=None)
    choice = _AttrDict(message=message, finish_reason=finish_reason, index=0)

    return _AttrDict(choices=[choice], usage=usage, id=response.id, model=response.model)


def _stream(anthropic_cl, kwargs):
    """Stream from Anthropic SDK, yielding OpenAI-compatible chunk objects."""
    with anthropic_cl.messages.stream(**kwargs) as stream:
        for text in stream.text_stream:
            chunk_delta = _AttrDict(content=text)
            chunk_choice = _AttrDict(delta=chunk_delta, index=0)
            yield _AttrDict(choices=[chunk_choice], usage=None)

        # Get final message for usage stats
        final = stream.get_final_message()
        if final.usage:
            final_usage = _AttrDict(
                prompt_tokens=final.usage.input_tokens,
                completion_tokens=final.usage.output_tokens,
                total_tokens=final.usage.input_tokens + final.usage.output_tokens,
                cost=None
            )
            yield _AttrDict(choices=[], usage=final_usage)
