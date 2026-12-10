"""Tests for multi-key pooling and automatic fallback on quota exhaustion."""

from unittest.mock import MagicMock, patch
import pytest
from swaralens.gemini import GeminiService, KeyPool, mask_key


def test_key_pool_parsing():
    # Test comma and newline separation
    raw = "key_alpha, key_beta\nkey_gamma; key_delta"
    pool = KeyPool(keys=raw)
    assert pool.keys == ["key_alpha", "key_beta", "key_gamma", "key_delta"]
    assert pool.current_key == "key_alpha"
    assert pool.current_index == 0


def test_key_masking():
    assert mask_key("AIzaSyB1234567890XYZ") == "AIzaSy...0XYZ"
    assert mask_key("short") == "****"
    assert mask_key("") == "None"


def test_key_pool_rotation_on_quota():
    pool = KeyPool(keys=["key1", "key2", "key3"])
    assert pool.current_key == "key1"

    # Simulate quota exhaustion on key1
    fallback = pool.rotate_on_quota("429 Resource Exhausted")
    assert fallback == "key2"
    assert pool.current_key == "key2"

    # Simulate quota exhaustion on key2
    fallback2 = pool.rotate_on_quota("Quota Exceeded")
    assert fallback2 == "key3"
    assert pool.current_key == "key3"

    # Simulate quota exhaustion on key3
    fallback3 = pool.rotate_on_quota("Rate Limit")
    assert fallback3 is None  # All keys exhausted


def test_gemini_service_automatic_fallback_on_429():
    service = GeminiService(api_key=["exhausted_key", "good_fallback_key"])

    # Create mock clients
    mock_client_bad = MagicMock()
    mock_client_bad.models.generate_content.side_effect = Exception("429 RESOURCE_EXHAUSTED: Quota exceeded for model")

    mock_response = MagicMock()
    mock_response.text = "Success from fallback key!"
    mock_client_good = MagicMock()
    mock_client_good.models.generate_content.return_value = mock_response

    # Inject mock clients
    service._clients["exhausted_key"] = mock_client_bad
    service._clients["good_fallback_key"] = mock_client_good

    # Call generate_content (with cache disabled)
    result = service.generate_content(model="gemini-2.5-flash", prompt="test", use_cache=False)

    assert result == "Success from fallback key!"
    assert service.pool.current_key == "good_fallback_key"
    assert "exhausted_key" in service.pool.exhausted_keys


def test_gemini_service_rotates_on_invalid_key():
    service = GeminiService(api_key=["invalid_key_placeholder", "valid_key"])

    mock_client_bad = MagicMock()
    mock_client_bad.models.generate_content.side_effect = Exception(
        "400 INVALID_ARGUMENT: API_KEY_INVALID. API key not valid."
    )

    mock_response = MagicMock()
    mock_response.text = "Recovered with valid key!"
    mock_client_good = MagicMock()
    mock_client_good.models.generate_content.return_value = mock_response

    service._clients["invalid_key_placeholder"] = mock_client_bad
    service._clients["valid_key"] = mock_client_good

    result = service.generate_content(model="gemini-2.5-flash", prompt="test", use_cache=False)

    assert result == "Recovered with valid key!"
    assert service.pool.current_key == "valid_key"
    assert "invalid_key_placeholder" in service.pool.exhausted_keys
