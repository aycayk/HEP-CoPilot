"""
Ollama Client Configuration
Local LLM client for HEP-CoPilot
"""

from config import config
from utils.logger import logger


def _as_dict(resp):
    """Normalize ollama python client responses across versions.

    Newer ollama clients may return pydantic objects instead of plain dicts.
    We normalize to a dict so downstream code can rely on resp['response'] / resp['message'].
    """
    if isinstance(resp, dict):
        return resp
    # pydantic v2
    if hasattr(resp, "model_dump"):
        try:
            return resp.model_dump()
        except Exception:
            pass
    # pydantic v1
    if hasattr(resp, "dict"):
        try:
            return resp.dict()
        except Exception:
            pass
    # Best-effort fallback
    out = {}
    if hasattr(resp, "response"):
        out["response"] = getattr(resp, "response")
    if hasattr(resp, "message"):
        out["message"] = getattr(resp, "message")
    return out or {"response": str(resp)}


class _OllamaClientWrapper:
    def __init__(self, client):
        self._client = client

    def generate(self, *args, **kwargs):
        return _as_dict(self._client.generate(*args, **kwargs))

    def chat(self, *args, **kwargs):
        return _as_dict(self._client.chat(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._client, name)



# Global singleton instance
_OLLAMA_CLIENT_INSTANCE = None

def get_ollama_client():
    """
    Get Ollama client configured for HEP-CoPilot (Singleton)
    
    Returns:
        ollama.Client: Configured Ollama client
    """
    global _OLLAMA_CLIENT_INSTANCE
    
    if _OLLAMA_CLIENT_INSTANCE is not None:
        return _OLLAMA_CLIENT_INSTANCE

    try:
        try:
            import ollama  # lazy import to keep offline tooling/test imports working
        except Exception as e:
            raise ImportError(
                "Python package 'ollama' is not available. Install it in your environment (pip install ollama) "
                "or disable LLM usage for offline tests."
            ) from e

        # Get Ollama config
        ollama_config = config.get('ollama', default={})
        base_url = ollama_config.get('base_url', 'http://localhost:11434')
        
        # Create client
        client = ollama.Client(host=base_url)
        client = _OllamaClientWrapper(client)
        
        logger.info(f"✅ Ollama client initialized: {base_url}")
        _OLLAMA_CLIENT_INSTANCE = client
        return client
        
    except Exception as e:
        logger.error(f"❌ Failed to create Ollama client: {e}")
        raise


def generate_response(prompt: str, model: str = None, temperature: float = None) -> str:
    """
    Generate response from Ollama
    
    Args:
        prompt: User prompt
        model: Model name (default from config)
        temperature: Temperature (default from config)
        
    Returns:
        str: Generated response
    """
    try:
        client = get_ollama_client()
        ollama_config = config.get('ollama', default={})
        
        # Use config defaults if not specified
        if model is None:
            model = ollama_config.get('model', 'llama3.2')
        if temperature is None:
            temperature = ollama_config.get('temperature', 0.2)
        
        # Generate response
        response = client.generate(
            model=model,
            prompt=prompt,
            options={
                'temperature': temperature,
                'num_predict': ollama_config.get('max_tokens', 4096)
            }
        )

        return response.get('response', '')
        
    except Exception as e:
        logger.error(f"❌ Ollama generation failed: {e}")
        raise


def chat_response(messages: list, model: str = None, temperature: float = None) -> str:
    """
    Chat-style interaction with Ollama
    
    Args:
        messages: List of message dicts [{"role": "user", "content": "..."}]
        model: Model name (default from config)
        temperature: Temperature (default from config)
        
    Returns:
        str: Generated response
    """
    try:
        client = get_ollama_client()
        ollama_config = config.get('ollama', default={})
        
        # Use config defaults if not specified
        if model is None:
            model = ollama_config.get('model', 'llama3.2')
        if temperature is None:
            temperature = ollama_config.get('temperature', 0.2)
        
        # Chat
        response = client.chat(
            model=model,
            messages=messages,
            options={
                'temperature': temperature,
                'num_predict': ollama_config.get('max_tokens', 4096)
            }
        )

        msg = response.get('message') or {}
        if isinstance(msg, dict):
            return msg.get('content', '')
        # best-effort
        return getattr(msg, 'content', '') or ''
        
    except Exception as e:
        logger.error(f"❌ Ollama chat failed: {e}")
        raise
