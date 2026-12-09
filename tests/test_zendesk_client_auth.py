"""
Characterization tests for the authentication behaviour that shipped before
OAuth support was added.

These lock in the exact wire format of API-token (basic) authentication and the
attachment-fetch safety checks, so the refactor to pluggable auth providers can
be shown not to change observable behaviour.
"""
import base64
import json
import urllib.request

import pytest
import responses

from zendesk_mcp_server.zendesk_client import ZendeskClient

SUBDOMAIN = "example"
EMAIL = "agent@example.com"
API_TOKEN = "test-api-token"

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
ATTACHMENT_URL = "https://example.zendesk.com/attachments/token/abc/?name=x.png"


@pytest.fixture
def client():
    return ZendeskClient(subdomain=SUBDOMAIN, email=EMAIL, token=API_TOKEN)


class FakeUrlopenResponse:
    """Minimal stand-in for the object urllib.request.urlopen returns."""

    def __init__(self, payload: dict):
        self._payload = json.dumps(payload).encode()

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def test_api_token_auth_header_is_basic_email_slash_token(client):
    expected_credentials = f"{EMAIL}/token:{API_TOKEN}"
    expected = "Basic " + base64.b64encode(expected_credentials.encode()).decode("ascii")

    assert client.auth_header == expected


def test_get_tickets_sends_the_auth_header(client, monkeypatch):
    captured = {}

    def fake_urlopen(request, *args, **kwargs):
        captured["url"] = request.full_url
        # urllib normalizes header names to title case.
        captured["authorization"] = request.get_header("Authorization")
        return FakeUrlopenResponse({"tickets": [], "next_page": None})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    client.get_tickets(page=2, per_page=10)

    assert captured["authorization"] == client.auth_header
    assert captured["url"].startswith(
        f"https://{SUBDOMAIN}.zendesk.com/api/v2/tickets.json?"
    )


@responses.activate
def test_get_ticket_attachment_returns_base64_for_allowed_image(client):
    body = PNG_MAGIC + b"payload"
    responses.add(
        responses.GET,
        ATTACHMENT_URL,
        body=body,
        content_type="image/png",
        status=200,
    )

    result = client.get_ticket_attachment(ATTACHMENT_URL)

    assert result["content_type"] == "image/png"
    assert base64.b64decode(result["data"]) == body
    assert responses.calls[0].request.headers["Authorization"] == client.auth_header


@responses.activate
def test_get_ticket_attachment_returns_svg_as_text_not_an_image(client):
    """SVG can carry active content when rendered, so it is never handed over as an image."""
    responses.add(
        responses.GET,
        ATTACHMENT_URL,
        body=b"<svg/>",
        content_type="image/svg+xml",
        status=200,
    )

    result = client.get_ticket_attachment(ATTACHMENT_URL)

    assert result == {"text": "<svg/>", "content_type": "image/svg+xml", "truncated": False}


@responses.activate
def test_get_ticket_attachment_reads_logs_sent_as_octet_stream(client):
    responses.add(
        responses.GET,
        ATTACHMENT_URL,
        body="gateway: café ✓\n".encode(),
        content_type="application/octet-stream",
    )

    result = client.get_ticket_attachment(ATTACHMENT_URL)

    assert result["text"] == "gateway: café ✓\n"
    assert result["truncated"] is False


@pytest.mark.parametrize(
    "body",
    [
        b"PK\x03\x04\x14\x00\x00\x00",  # zip: NUL bytes
        b"\x1f\x8b\x08\x00\x00\x00",    # gzip, as pprof profiles are: NUL bytes
        "café".encode("latin-1"),  # text, but not UTF-8
    ],
)
@responses.activate
def test_get_ticket_attachment_refuses_binary(client, body):
    responses.add(responses.GET, ATTACHMENT_URL, body=body, content_type="application/octet-stream")

    with pytest.raises(ValueError, match="only images .* and UTF-8 text files"):
        client.get_ticket_attachment(ATTACHMENT_URL)


@responses.activate
def test_text_cut_off_mid_character_still_decodes(client, monkeypatch):
    # The 4-byte cut-off lands between the two bytes of "é".
    monkeypatch.setattr(ZendeskClient, "_MAX_TEXT_BYTES", 4)
    responses.add(responses.GET, ATTACHMENT_URL, body="abcé and more".encode(), content_type="text/plain")

    result = client.get_ticket_attachment(ATTACHMENT_URL)

    assert result == {"text": "abc", "content_type": "text/plain", "truncated": True}


@responses.activate
def test_get_ticket_attachment_rejects_spoofed_magic_bytes(client):
    responses.add(
        responses.GET,
        ATTACHMENT_URL,
        body=b"definitely-not-a-png",
        content_type="image/png",
        status=200,
    )

    with pytest.raises(ValueError, match="does not match declared content type"):
        client.get_ticket_attachment(ATTACHMENT_URL)
