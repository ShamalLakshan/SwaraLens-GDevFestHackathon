"""Gemini API client wrapper with multi-key pooling, automatic quota fallback, disk caching, and backoff."""

import hashlib
import json
import logging
import threading
import time
from io import BytesIO
from typing import Any, Dict, List, Optional, Type, TypeVar, Union
from PIL import Image
from pydantic import BaseModel, ValidationError
from google import genai
from google.genai import types

import config

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def mask_key(key: str) -> str:
    """Mask API key for safe logging and UI display."""
    if not key:
        return "None"
    if len(key) <= 8:
        return "****"
    return f"{key[:6]}...{key[-4:]}"


class KeyPool:
    """Manages a pool of Gemini API keys with health status and fallback rotation."""

    def __init__(self, keys: Optional[Union[str, List[str]]] = None):
        self.keys: List[str] = []
        if isinstance(keys, str):
            for part in keys.replace(";", ",").replace("\n", ",").split(","):
                clean = part.strip()
                if clean and clean not in self.keys:
                    self.keys.append(clean)
        elif isinstance(keys, list):
            self.keys = [k.strip() for k in keys if k and k.strip()]
        else:
            self.keys = list(config.GEMINI_API_KEYS)

        self.current_index: int = 0
        self.exhausted_keys: Dict[str, float] = {}  # key -> timestamp when exhausted
        self.permanently_invalid: set = set()  # keys rejected with 400/401/403
        self.cooldown_seconds: float = 65.0  # Cooldown before re-testing rate-limited key (~1 min RPM window)
        self._lock = threading.Lock()

    @property
    def has_keys(self) -> bool:
        return len(self.keys) > 0

    @property
    def current_key(self) -> Optional[str]:
        with self._lock:
            if not self.keys:
                return None
            return self.keys[self.current_index]

    def has_recoverable_keys(self) -> bool:
        """Return True if at least one key in the pool is not permanently invalid."""
        with self._lock:
            return any(k not in self.permanently_invalid for k in self.keys)

    def reset_to_oldest_valid_key(self) -> Optional[str]:
        """Switch to the non-invalid key whose cooldown is oldest, if any exist."""
        with self._lock:
            valid = [
                (i, k, self.exhausted_keys.get(k, 0.0))
                for i, k in enumerate(self.keys)
                if k not in self.permanently_invalid
            ]
            if not valid:
                return None
            best_idx, best_key, _ = min(valid, key=lambda x: x[2])
            self.current_index = best_idx
            return best_key

    def rotate_on_quota(self, reason: str = "Quota Exceeded", permanent: bool = False) -> Optional[str]:
        """Mark current key as exhausted/invalid and rotate to the next available key in pool."""
        with self._lock:
            if not self.keys:
                return None

            current = self.keys[self.current_index]
            if permanent:
                self.permanently_invalid.add(current)
                self.exhausted_keys[current] = time.time() + 86400.0 * 30
            else:
                self.exhausted_keys[current] = time.time()

            logger.warning(
                "Gemini API key [%s] (Key %d/%d) %s: %s. Searching for fallback key...",
                mask_key(current),
                self.current_index + 1,
                len(self.keys),
                "invalid/rejected" if permanent else "exhausted",
                reason,
            )

            now = time.time()
            # Search for next available key not invalid and not in cooldown
            for i in range(1, len(self.keys)):
                candidate_idx = (self.current_index + i) % len(self.keys)
                candidate_key = self.keys[candidate_idx]
                if candidate_key in self.permanently_invalid:
                    continue
                exhausted_time = self.exhausted_keys.get(candidate_key, 0.0)
                if (now - exhausted_time) <= self.cooldown_seconds:
                    continue
                self.current_index = candidate_idx
                logger.info(
                    "Switched to fallback Gemini API key [%s] (Key %d/%d).",
                    mask_key(candidate_key),
                    self.current_index + 1,
                    len(self.keys),
                )
                return candidate_key

            logger.error("All %d Gemini API keys in pool are currently exhausted or invalid!", len(self.keys))
            return None

    def get_status(self) -> Dict[str, Any]:
        """Return pool status for UI diagnostics."""
        with self._lock:
            now = time.time()
            cur = self.keys[self.current_index] if self.keys else None
            return {
                "total_keys": len(self.keys),
                "current_key_index": self.current_index + 1 if self.keys else 0,
                "current_key_masked": mask_key(cur) if cur else "No Key",
                "exhausted_keys_count": sum(
                    1 for t in self.exhausted_keys.values() if (now - t) <= self.cooldown_seconds
                ),
                "keys_masked": [mask_key(k) for k in self.keys],
            }


class GeminiService:
    """Wrapper for the Google GenAI SDK with multi-key pool, caching, and fallback logic."""

    def __init__(self, api_key: Optional[Union[str, List[str]]] = None):
        self.pool = KeyPool(keys=api_key)
        self._clients: Dict[str, genai.Client] = {}
        self._client_lock = threading.Lock()

        if not self.pool.has_keys:
            logger.warning("No Gemini API keys provided in pool. Calls will fail unless cached or mocked.")

    @property
    def client(self) -> genai.Client:
        active_key = self.pool.current_key
        if not active_key:
            raise ValueError(
                "No Gemini API key available in pool. Please set GEMINI_API_KEY or GEMINI_API_KEYS in .env."
            )
        with self._client_lock:
            if active_key not in self._clients:
                self._clients[active_key] = genai.Client(
                    api_key=active_key,
                    http_options=types.HttpOptions(api_version="v1beta"),
                )
            return self._clients[active_key]

    def _is_quota_error(self, err: Exception) -> bool:
        """Check if exception represents a rate limit / quota exhaustion error."""
        err_str = str(err).lower()
        quota_indicators = [
            "429",
            "resource_exhausted",
            "quota",
            "rate_limit",
            "daily limit",
            "quota exceeded",
        ]
        return any(indicator in err_str for indicator in quota_indicators)

    def _is_invalid_key_error(self, err: Exception) -> bool:
        """Check if exception indicates an invalid/unauthorized API key."""
        err_str = str(err).lower()
        invalid_indicators = [
            "api_key_invalid",
            "api key not valid",
            "permission_denied",
            "unauthenticated",
            "401",
            "403",
        ]
        return any(indicator in err_str for indicator in invalid_indicators)

    def _compute_cache_key(self, model: str, prompt: str, image: Optional[Image.Image] = None) -> str:
        hasher = hashlib.sha256()
        hasher.update(model.encode("utf-8"))
        hasher.update(prompt.encode("utf-8"))
        if image is not None:
            buf = BytesIO()
            image.convert("RGB").save(buf, format="PNG")
            hasher.update(buf.getvalue())
        return hasher.hexdigest()

    def generate_content(
        self,
        model: str,
        prompt: str,
        image: Optional[Image.Image] = None,
        use_cache: bool = True,
        max_retries: int = 3,
    ) -> str:
        """Generate text response from Gemini with automatic fallback on quota exhaustion."""
        cache_key = self._compute_cache_key(model, prompt, image)
        cache_file = config.CACHE_DIR / f"{cache_key}.txt"

        if use_cache and cache_file.exists():
            logger.info("Serving response from cache: %s", cache_key[:8])
            return cache_file.read_text(encoding="utf-8")

        contents = []
        if image is not None:
            contents.append(image)
        contents.append(prompt)

        backoff = 2.0
        total_attempts = max(max_retries + len(self.pool.keys), len(self.pool.keys) * 3)

        for attempt in range(total_attempts):
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=contents,
                )
                text = response.text or ""
                if use_cache:
                    cache_file.write_text(text, encoding="utf-8")
                return text
            except Exception as e:
                if self._is_invalid_key_error(e):
                    fallback_key = self.pool.rotate_on_quota(reason=str(e), permanent=True)
                    if fallback_key is not None:
                        continue
                    if self.pool.has_recoverable_keys():
                        self.pool.reset_to_oldest_valid_key()
                        logger.warning("Valid keys are temporarily cooling down; waiting %.1fs...", backoff)
                        time.sleep(backoff)
                        backoff = min(backoff * 2, 32.0)
                        continue
                    logger.error("No valid Gemini API keys remaining in pool: %s", e)
                    raise
                if self._is_quota_error(e):
                    # Try falling back to next key in pool immediately
                    fallback_key = self.pool.rotate_on_quota(reason=str(e))
                    if fallback_key is not None:
                        logger.info("Retrying request immediately with fallback key [%s]...", mask_key(fallback_key))
                        continue  # Immediately retry with fallback key without delay

                    if self.pool.has_recoverable_keys():
                        self.pool.reset_to_oldest_valid_key()
                    # If all keys exhausted, back off
                    logger.warning("All keys exhausted or in cooldown. Backing off for %.1fs...", backoff)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 32.0)
                else:
                    err_str = str(e).lower()
                    if ("404" in err_str or "not found" in err_str or "no longer available" in err_str) and model != "gemini-2.5-flash":
                        logger.warning("Model '%s' not found (404). Falling back to 'gemini-2.5-flash'.", model)
                        model = "gemini-2.5-flash"
                        continue
                    if "503" in err_str or "temporarily unavailable" in err_str:
                        logger.warning("Temporary 503 error on attempt %d/%d: %s. Retrying in %.1fs...", attempt + 1, total_attempts, e, backoff)
                        time.sleep(backoff)
                        backoff *= 2
                    else:
                        logger.error("Gemini API call failed: %s", e)
                        raise

        raise RuntimeError("Exceeded maximum retries across all API keys for Gemini call.")

    def generate_structured(
        self,
        model: str,
        prompt: str,
        response_schema: Type[T],
        image: Optional[Image.Image] = None,
        use_cache: bool = True,
        max_retries: int = 3,
        thinking_budget: Optional[int] = None,
        max_output_tokens: Optional[int] = 4096,
        temperature: float = 0.1,
    ) -> T:
        """Generate structured response validated against a Pydantic schema with fallback keys."""
        schema_sig = json.dumps(response_schema.model_json_schema(), sort_keys=True)
        cache_tag = f"{prompt}|{schema_sig}|tb={thinking_budget}|mot={max_output_tokens}|t={temperature}"
        cache_key = self._compute_cache_key(model, cache_tag, image)
        cache_file = config.CACHE_DIR / f"{cache_key}.json"

        if use_cache and cache_file.exists():
            logger.info("Serving structured response from cache: %s", cache_key[:8])
            cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
            return response_schema.model_validate(cached_data)

        contents = []
        if image is not None:
            contents.append(image)
        contents.append(prompt)

        config_kwargs: Dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "temperature": temperature,
        }
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens
        if thinking_budget is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
        gen_config = types.GenerateContentConfig(**config_kwargs)

        backoff = 2.0
        total_attempts = max(max_retries + len(self.pool.keys), len(self.pool.keys) * 3)

        for attempt in range(total_attempts):
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=gen_config,
                )
                text = response.text or "{}"
                parsed = response_schema.model_validate_json(text)
                if use_cache:
                    cache_file.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
                return parsed
            except Exception as e:
                if self._is_invalid_key_error(e):
                    fallback_key = self.pool.rotate_on_quota(reason=str(e), permanent=True)
                    if fallback_key is not None:
                        continue
                    if self.pool.has_recoverable_keys():
                        self.pool.reset_to_oldest_valid_key()
                        logger.warning("Valid keys are temporarily cooling down; waiting %.1fs...", backoff)
                        time.sleep(backoff)
                        backoff = min(backoff * 2, 32.0)
                        continue
                    logger.error("No valid Gemini API keys remaining in pool: %s", e)
                    raise
                if self._is_quota_error(e):
                    # Try falling back to next key in pool immediately
                    fallback_key = self.pool.rotate_on_quota(reason=str(e))
                    if fallback_key is not None:
                        logger.info("Retrying structured request with fallback key [%s]...", mask_key(fallback_key))
                        continue  # Immediately retry with fallback key without delay

                    if self.pool.has_recoverable_keys():
                        self.pool.reset_to_oldest_valid_key()
                    logger.warning("All keys exhausted. Backing off for %.1fs...", backoff)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 32.0)
                else:
                    err_str = str(e).lower()
                    if ("404" in err_str or "not found" in err_str or "no longer available" in err_str) and model != "gemini-2.5-flash":
                        logger.warning("Model '%s' not found (404). Falling back to 'gemini-2.5-flash'.", model)
                        model = "gemini-2.5-flash"
                        continue
                    if any(tok in err_str for tok in ["503", "504", "500", "temporarily unavailable", "deadline", "timed out"]) or (
                        isinstance(e, ValidationError) and attempt < max_retries - 1
                    ):
                        logger.warning(
                            "Transient error on attempt %d/%d: %s. Retrying in %.1fs...",
                            attempt + 1,
                            total_attempts,
                            e,
                            backoff,
                        )
                        time.sleep(backoff)
                        backoff *= 2
                    else:
                        logger.error("Gemini structured call failed: %s", e)
                        raise

        raise RuntimeError("Exceeded maximum retries across all API keys for Gemini structured call.")
