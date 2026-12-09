"""
The read-only lookup tools, called through the MCP handler over OAuth against a
mocked Zendesk.
"""
import pytest
import responses

from test_server_oauth_integration import (  # noqa: F401  (oauth_server is a fixture)
    API, BEARER, TICKET_JSON, authorization_headers, call_tool, oauth_server, payload_of,
)

FIELDS = {
    "ticket_fields": [
        {"id": 1, "title": "Jira Issue", "type": "text", "active": True},
        {"id": 2, "title": "Product", "type": "tagger", "active": True,
         "custom_field_options": [{"id": 10, "name": "Gateway", "value": "gateway"}]},
    ],
    "next_page": None,
}


@responses.activate
def test_get_user(oauth_server):
    responses.add(responses.GET, f"{API}/users/7.json", json={"user": {
        "id": 7, "name": "Jane", "email": "jane@example.com", "role": "end-user",
        "organization_id": 3, "photo": {"big": "blob"},
    }})

    user = payload_of(call_tool(oauth_server, "get_user", {"user_id": 7}))

    assert user["name"] == "Jane"
    assert user["organization_id"] == 3
    assert "photo" not in user
    assert authorization_headers() == [BEARER]


@responses.activate
def test_get_organization_drops_empty_custom_fields(oauth_server):
    responses.add(responses.GET, f"{API}/organizations/3.json", json={"organization": {
        "id": 3, "name": "Acme", "domain_names": ["acme.com"],
        "organization_fields": {"tier": "enterprise", "csm": None, "trial": False},
    }})

    org = payload_of(call_tool(oauth_server, "get_organization", {"organization_id": 3}))

    assert org["name"] == "Acme"
    assert org["organization_fields"] == {"tier": "enterprise"}


@responses.activate
def test_organization_scope_error_names_the_scope(oauth_server):
    responses.add(responses.GET, f"{API}/organizations/3.json", json={"error": "Forbidden"}, status=403)

    result = call_tool(oauth_server, "get_organization", {"organization_id": 3})

    assert result[0].text.startswith("Error:")
    assert "`organizations:read` scope" in result[0].text


@responses.activate
def test_list_ticket_fields_includes_dropdown_values(oauth_server):
    responses.add(responses.GET, f"{API}/ticket_fields.json", json=FIELDS)

    fields = payload_of(call_tool(oauth_server, "list_ticket_fields", {}))

    assert fields[0] == {"id": 1, "title": "Jira Issue", "type": "text", "active": True}
    assert fields[1]["options"] == [{"name": "Gateway", "value": "gateway"}]


@responses.activate
def test_search_articles_returns_snippets(oauth_server):
    responses.add(responses.GET, f"{API}/help_center/articles/search.json", json={
        "results": [{"id": 5, "title": "Rate limits", "snippet": "how <em>rate</em>", "body": "long"}],
        "count": 1, "next_page": None,
    })

    body = payload_of(call_tool(oauth_server, "search_articles", {"query": "rate limit", "locale": "en-us"}))

    assert body["articles"] == [{
        "id": 5, "title": "Rate limits", "snippet": "how <em>rate</em>", "html_url": None,
        "section_id": None, "locale": None, "updated_at": None,
    }]
    assert body["has_more"] is False
    sent = responses.calls[0].request
    assert sent.params == {"query": "rate limit", "locale": "en-us", "page": "1", "per_page": "25"}


@pytest.mark.parametrize("locale,path", [(None, "help_center/articles/5.json"), ("fr", "help_center/fr/articles/5.json")])
@responses.activate
def test_get_article(oauth_server, locale, path):
    responses.add(responses.GET, f"{API}/{path}", json={"article": {"id": 5, "title": "Rate limits", "body": "<p>x</p>"}})

    args = {"article_id": 5, **({"locale": locale} if locale else {})}
    article = payload_of(call_tool(oauth_server, "get_article", args))

    assert article["body"] == "<p>x</p>"


@responses.activate
def test_get_ticket_metrics_includes_sla_targets(oauth_server):
    responses.add(responses.GET, f"{API}/tickets/42/metrics.json", json={"ticket_metric": {
        "url": "https://x", "reopens": 1, "reply_time_in_minutes": {"business": 30, "calendar": 45},
    }})
    sla = {"metric": "first_reply_time", "stage": "active", "breach_at": "2026-12-10T10:00:00Z"}
    responses.add(responses.GET, f"{API}/tickets/42.json", json={"ticket": {**TICKET_JSON, "slas": {"policy_metrics": [sla]}}})

    body = payload_of(call_tool(oauth_server, "get_ticket_metrics", {"ticket_id": 42}))

    assert body["metrics"] == {"reopens": 1, "reply_time_in_minutes": {"business": 30, "calendar": 45}}
    assert body["sla"] == [sla]
    assert responses.calls[1].request.params == {"include": "slas"}


@responses.activate
def test_ticket_metrics_without_sla_policy(oauth_server):
    responses.add(responses.GET, f"{API}/tickets/42/metrics.json", json={"ticket_metric": {"reopens": 0}})
    responses.add(responses.GET, f"{API}/tickets/42.json", json={"ticket": TICKET_JSON})

    assert payload_of(call_tool(oauth_server, "get_ticket_metrics", {"ticket_id": 42}))["sla"] == []


@responses.activate
def test_list_views(oauth_server):
    responses.add(responses.GET, f"{API}/views/active.json", json={
        "views": [{"id": 360, "title": "Unassigned", "execution": {}}], "count": 1, "next_page": None,
    })

    body = payload_of(call_tool(oauth_server, "list_views", {}))

    assert body["views"] == [{"id": 360, "title": "Unassigned"}]


@responses.activate
def test_get_view_tickets_names_custom_fields(oauth_server):
    responses.add(responses.GET, f"{API}/ticket_fields.json", json=FIELDS)
    ticket = {**TICKET_JSON, "custom_fields": [{"id": 1, "value": "TD-1"}, {"id": 2, "value": None}]}
    responses.add(responses.GET, f"{API}/views/360/tickets.json", json={
        "tickets": [ticket], "count": 30, "next_page": f"{API}/views/360/tickets.json?page=2",
    })

    body = payload_of(call_tool(oauth_server, "get_view_tickets", {"view_id": 360}))

    assert body["tickets"][0]["id"] == 42
    assert body["tickets"][0]["custom_fields"] == {"Jira Issue": "TD-1"}
    assert body["total_count"] == 30
    assert body["next_page"] == 2
    view_call = next(c for c in responses.calls if "/views/" in c.request.url)
    assert view_call.request.params == {"page": "1", "per_page": "25"}, "no sort unless asked, so the view's order stands"


@pytest.mark.parametrize("tool", ["get_user", "get_organization", "search_articles", "get_article",
                                  "get_ticket_metrics", "get_view_tickets"])
def test_required_argument_is_enforced(oauth_server, tool):
    result = call_tool(oauth_server, tool, {})

    assert result[0].text.startswith("Error: Missing required argument")
