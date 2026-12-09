from collections import Counter
from functools import cached_property
from typing import Dict, Any, List
import json
import urllib.request
import urllib.parse
import base64
import itertools
import threading
import requests as _requests

from markdown_it import MarkdownIt
from requests.adapters import HTTPAdapter
from zenpy import Zenpy
from zenpy.lib.api_objects import Comment
from zenpy.lib.api_objects import Ticket as ZenpyTicket

from zendesk_mcp_server import attachments
from zendesk_mcp_server.auth import ApiTokenAuthProvider, AuthProvider

# CommonMark renderer used for ticket comments.
#   breaks=True -> a single newline becomes <br>, so plain text and
#                  soft-wrapped prose keep their line breaks.
#   html=True   -> raw HTML embedded in the input is passed through rather
#                  than escaped, so a caller can still hand-write HTML.
#                  Zendesk sanitizes html_body server-side (stripping scripts,
#                  event handlers, etc.), which is the safety boundary.
# table/strikethrough are enabled because agents commonly use them.
_MD = MarkdownIt("commonmark", {"breaks": True, "html": True}).enable(["table", "strikethrough"])


def markdown_to_html(text: str) -> str:
    """
    Render Markdown (or plain text) to the HTML that Zendesk stores as html_body.

    Zendesk renders a comment's html_body as HTML, which collapses runs of
    whitespace, so plain text posted verbatim loses all its newlines and any
    Markdown appears as literal characters. Rendering here keeps both intact:
    newlines survive (breaks=True) and Markdown syntax (bold, lists, links,
    code, tables) becomes real HTML. Raw HTML in the input is preserved and
    left for Zendesk to sanitize.
    """
    return _MD.render(text or "")


class ZendeskClient:
    def __init__(
        self,
        subdomain: str,
        email: str | None = None,
        token: str | None = None,
        auth: AuthProvider | None = None,
    ):
        """
        Initialize the Zendesk client using zenpy lib and direct API.

        Authentication is supplied by an AuthProvider. Passing ``email`` and
        ``token`` instead selects deprecated API-token authentication and is
        retained for backwards compatibility.

        The provider is attached to a single requests Session that is shared
        with zenpy. Because requests invokes a session's auth callable on every
        request, credentials that expire (OAuth) are refreshed transparently for
        zenpy calls and direct calls alike.
        """
        if auth is None:
            auth = ApiTokenAuthProvider(email=email, token=token)
        self.auth = auth

        self.session = self._build_session(auth)
        # zenpy skips its own authentication when the session it is handed
        # reports being already authorized, which leaves our provider in charge.
        self.client = Zenpy(subdomain=subdomain, session=self.session)
        # zenpy hands every caller the same cached Ticket object, so tool calls
        # running in parallel threads would otherwise mutate and send each
        # other's pending changes (e.g. post one comment twice).
        self._ticket_write_lock = threading.Lock()

        # For direct API calls
        self.subdomain = subdomain
        self.base_url = f"https://{subdomain}.zendesk.com/api/v2"
        # Retained for backwards compatibility. Both are None under OAuth, where
        # there is no email/token pair.
        self.email = email
        self.token = token

    @staticmethod
    def _build_session(auth: AuthProvider) -> _requests.Session:
        session = _requests.Session()
        # zenpy only mounts its retrying adapter on sessions it creates itself,
        # so mount it here to keep the same retry behaviour.
        session.mount("https://", HTTPAdapter(**Zenpy.http_adapter_kwargs()))
        session.auth = auth
        session.authorized = True
        # Providers holding expiring credentials opt into retrying a request once
        # after the credential is rejected mid-flight.
        response_hook = getattr(auth, "response_hook", None)
        if response_hook is not None:
            session.hooks["response"].append(response_hook)
        return session

    @property
    def auth_header(self) -> str:
        """
        Current Authorization header value.

        Read through the provider on every access rather than cached once, so a
        rotated OAuth token is picked up.
        """
        return self.auth.auth_header()

    def get_ticket(self, ticket_id: int) -> Dict[str, Any]:
        """
        Query a ticket by its ID
        """
        try:
            ticket = self.client.tickets(id=ticket_id)
            return {
                'id': ticket.id,
                'subject': ticket.subject,
                'description': ticket.description,
                'status': ticket.status,
                'priority': ticket.priority,
                'created_at': str(ticket.created_at),
                'updated_at': str(ticket.updated_at),
                'requester_id': ticket.requester_id,
                'assignee_id': ticket.assignee_id,
                'organization_id': ticket.organization_id
            }
        except Exception as e:
            raise Exception(f"Failed to get ticket {ticket_id}: {str(e)}")

    def get_ticket_comments(
        self,
        ticket_id: int,
        page: int = 1,
        per_page: int = 25,
        sort_order: str = 'asc',
    ) -> Dict[str, Any]:
        """
        One page of a ticket's comments, including attachment metadata.

        Paged because long tickets run to well over 100 KB of comment text,
        more than a client can take in one response. sort_order 'desc' gives
        the newest first.

        Only the plain-text body is returned: the HTML copy roughly doubled the
        output on long tickets. Inline images (pasted screenshots) are listed
        as attachments so their links are not lost with it.
        """
        data = self._get_json(
            f"tickets/{ticket_id}/comments.json", f"get comments for ticket {ticket_id}", scope="tickets:read",
            params={
                'page': page,
                'per_page': min(per_page, 100),
                'sort_order': sort_order,
                'include_inline_images': 'true',
            },
        )
        comments = [
            {
                'id': c.get('id'),
                'author_id': c.get('author_id'),
                'body': c.get('body'),
                'public': c.get('public'),
                'created_at': c.get('created_at'),
                'attachments': [
                    {k: a.get(k) for k in ('id', 'file_name', 'content_url', 'content_type', 'size')}
                    for a in c.get('attachments') or []
                ],
            }
            for c in data.get('comments', [])
        ]
        return {'ticket_id': ticket_id, 'comments': comments, **self._page_info(data, page, len(comments))}

    # Allowed image MIME types. SVG is excluded — it can contain active XML/JS content.
    _ALLOWED_IMAGE_TYPES = {'image/jpeg', 'image/png', 'image/gif', 'image/webp'}

    # Magic bytes (file signatures) for each allowed type.
    _MAGIC_BYTES: Dict[str, List[bytes]] = {
        'image/jpeg': [b'\xff\xd8\xff'],
        'image/png':  [b'\x89PNG\r\n\x1a\n'],
        'image/gif':  [b'GIF87a', b'GIF89a'],
        'image/webp': [b'RIFF'],  # RIFF....WEBP — checked further below
    }

    # 10 MB hard cap to guard against image bombs and token budget blowout.
    _MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024

    # Archives are never handed to the model whole, so they may be larger.
    _MAX_ARCHIVE_BYTES = 50 * 1024 * 1024

    def get_ticket_attachment(self, content_url: str, member: str | None = None) -> Dict[str, Any]:
        """
        Fetch an attachment. Images come back base64-encoded under 'data';
        text files (logs, configs, YAML, JSON) come back decoded under 'text',
        with 'truncated' set when they were cut off at 1 MB. A zip or tar.gz
        comes back as a listing under 'files'; pass member to read one text
        file from inside it. A gzip of a single text file comes back as text.
        Anything else (pprof profiles, PDFs, other binaries) is refused.

        Security measures applied:
        - The URL must be https on this account's own host, because the
          session attaches our credentials to whatever URL it is given and the
          URL can come from untrusted ticket content.
        - Allowlist of safe image MIME types (no SVG or arbitrary binary).
        - Magic byte validation so the file header must match the declared type.
        - 10 MB size cap to prevent image bombs and excessive token usage.
        - Text is judged by content, not the declared type (logs often arrive
          as application/octet-stream): it must be UTF-8 with no NUL bytes.
          It is returned as text and never rendered, so SVG or HTML is inert.
        - Archives are read in memory with bounded decompression; see attachments.py.

        Zendesk attachment URLs redirect to zdusercontent.com (Zendesk's CDN).
        requests strips the Authorization header on cross-origin redirects,
        which is required — the CDN returns 403 if it receives an auth header.
        The session's auth callable is applied when the request is prepared and
        is not reapplied by requests on redirect, so this still holds.
        """
        parsed = urllib.parse.urlparse(content_url)
        if parsed.scheme != 'https' or parsed.hostname != f"{self.subdomain}.zendesk.com":
            raise ValueError(
                f"Attachment URL must be an https URL on {self.subdomain}.zendesk.com, "
                "as returned by get_ticket_comments."
            )
        try:
            response = self.session.get(
                content_url,
                timeout=30,
                stream=True,
            )
            response.raise_for_status()

            content_type = response.headers.get('Content-Type', '').split(';')[0].strip().lower()

            if content_type not in self._ALLOWED_IMAGE_TYPES or member is not None:
                return self._read_other_attachment(response, content_type, member)

            # Read with size cap — stops download as soon as limit is exceeded.
            chunks = []
            total = 0
            for chunk in response.iter_content(chunk_size=65536):
                total += len(chunk)
                if total > self._MAX_ATTACHMENT_BYTES:
                    raise ValueError(
                        f"Attachment exceeds the {self._MAX_ATTACHMENT_BYTES // (1024*1024)} MB size limit."
                    )
                chunks.append(chunk)
            content = b''.join(chunks)

            # Validate magic bytes to catch MIME type spoofing.
            magic_signatures = self._MAGIC_BYTES.get(content_type, [])
            if magic_signatures and not any(content.startswith(sig) for sig in magic_signatures):
                raise ValueError(
                    f"File header does not match declared content type '{content_type}'. "
                    "The attachment may be spoofed."
                )
            # Extra check for WebP: bytes 8–12 must be b'WEBP'.
            if content_type == 'image/webp' and content[8:12] != b'WEBP':
                raise ValueError("File header does not match declared content type 'image/webp'.")

            return {
                'data': base64.b64encode(content).decode('ascii'),
                'content_type': content_type,
            }
        except (ValueError, _requests.HTTPError):
            raise
        except Exception as e:
            raise Exception(f"Failed to fetch attachment from {content_url}: {str(e)}")

    def _read_other_attachment(
        self, response: _requests.Response, content_type: str, member: str | None,
    ) -> Dict[str, Any]:
        """A text file as text, or an archive as a listing or one member's text."""
        chunks = response.iter_content(chunk_size=65536)
        first = next(chunks, b'')
        archive = attachments.is_archive(first)
        limit = self._MAX_ARCHIVE_BYTES if archive else attachments.MAX_TEXT_BYTES
        content, truncated = b'', False
        for chunk in itertools.chain([first], chunks):
            content += chunk
            if len(content) > limit:
                content, truncated = content[:limit], True
                break
        response.close()

        if archive:
            if truncated:
                raise ValueError(
                    f"The archive is over {self._MAX_ARCHIVE_BYTES // (1024 * 1024)} MB, "
                    "too large to open here. Open it in Zendesk instead."
                )
            return {**attachments.read_archive(content, member), 'content_type': content_type}
        if member is not None:
            raise ValueError("member only applies to zip, tar.gz and gzip attachments.")
        text = attachments.decode_text(content, truncated)
        if text is None:
            raise ValueError(
                f"Attachment type '{content_type}' is not supported: only images "
                f"({', '.join(sorted(self._ALLOWED_IMAGE_TYPES))}), UTF-8 text files and zip, tar.gz "
                f"and gzip archives of text can be fetched. {attachments.BINARY_HINT}"
            )
        return {'text': text, 'content_type': content_type, 'truncated': truncated}

    def post_comment(self, ticket_id: int, comment: str, public: bool = True) -> str:
        """
        Post a comment to an existing ticket.

        The comment is treated as Markdown (plain text is valid Markdown) and
        rendered to HTML so newlines and formatting survive in Zendesk.
        """
        try:
            with self._ticket_write_lock:
                ticket = self.client.tickets(id=ticket_id)
                ticket.comment = Comment(
                    html_body=markdown_to_html(comment),
                    public=public
                )
                self.client.tickets.update(ticket)
            return comment
        except Exception as e:
            raise Exception(f"Failed to post comment on ticket {ticket_id}: {str(e)}")

    def get_tickets(self, page: int = 1, per_page: int = 25, sort_by: str = 'created_at', sort_order: str = 'desc') -> Dict[str, Any]:
        """
        Get the latest tickets with proper pagination support using direct API calls.

        Args:
            page: Page number (1-based)
            per_page: Number of tickets per page (max 100)
            sort_by: Field to sort by (created_at, updated_at, priority, status)
            sort_order: Sort order (asc or desc)

        Returns:
            Dict containing tickets and pagination info
        """
        try:
            # Cap at reasonable limit
            per_page = min(per_page, 100)

            # Build URL with parameters for offset pagination
            params = {
                'page': str(page),
                'per_page': str(per_page),
                'sort_by': sort_by,
                'sort_order': sort_order
            }
            query_string = urllib.parse.urlencode(params)
            url = f"{self.base_url}/tickets.json?{query_string}"

            # Create request with auth header
            req = urllib.request.Request(url)
            req.add_header('Authorization', self.auth_header)
            req.add_header('Content-Type', 'application/json')

            # Make the API request
            with urllib.request.urlopen(req) as response:
                data = json.loads(response.read().decode())

            tickets_data = data.get('tickets', [])

            # Process tickets to return only essential fields
            ticket_list = []
            for ticket in tickets_data:
                ticket_list.append({
                    'id': ticket.get('id'),
                    'subject': ticket.get('subject'),
                    'status': ticket.get('status'),
                    'priority': ticket.get('priority'),
                    'description': ticket.get('description'),
                    'created_at': ticket.get('created_at'),
                    'updated_at': ticket.get('updated_at'),
                    'requester_id': ticket.get('requester_id'),
                    'assignee_id': ticket.get('assignee_id'),
                    'organization_id': ticket.get('organization_id')
                })

            return {
                'tickets': ticket_list,
                'page': page,
                'per_page': per_page,
                'count': len(ticket_list),
                'sort_by': sort_by,
                'sort_order': sort_order,
                'has_more': data.get('next_page') is not None,
                'next_page': page + 1 if data.get('next_page') else None,
                'previous_page': page - 1 if data.get('previous_page') and page > 1 else None
            }
        except urllib.error.HTTPError as e:
            error_body = e.read().decode() if e.fp else "No response body"
            raise Exception(f"Failed to get latest tickets: HTTP {e.code} - {e.reason}. {error_body}")
        except Exception as e:
            raise Exception(f"Failed to get latest tickets: {str(e)}")

    def search_tickets(
        self,
        query: str,
        page: int = 1,
        per_page: int = 25,
        sort_by: str = 'created_at',
        sort_order: str = 'desc',
    ) -> Dict[str, Any]:
        """
        Search tickets with the Zendesk search syntax, e.g.
        'status:open organization:"Acme"'.

        Goes through self.session so an expired OAuth token is refreshed and
        the request retried. Zendesk returns at most 1000 results per query.
        """
        if 'type:ticket' not in query:
            query = f'type:ticket {query}'
        data = self._get_json(
            "search.json", "search tickets", scope="read",
            params={
                'query': query,
                'page': page,
                'per_page': min(per_page, 100),
                'sort_by': sort_by,
                'sort_order': sort_order,
            },
        )
        tickets = [
            self._ticket_summary(t)
            for t in data.get('results', [])
            if t.get('result_type') == 'ticket'
        ]
        return {
            'tickets': tickets,
            'query': query,
            **self._page_info(data, page, len(tickets)),
        }

    def _get_json(
        self,
        path: str,
        what: str,
        scope: str,
        params: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """
        GET an API path through self.session, so an expired OAuth token is
        refreshed and the request retried. A 403 names the OAuth scope needed.
        """
        try:
            response = self.session.get(f"{self.base_url}/{path}", params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except _requests.HTTPError as e:
            hint = ""
            if e.response.status_code == 403:
                hint = (f" Under OAuth this needs the `{scope}` scope: add it to "
                        "ZENDESK_OAUTH_SCOPES and re-run zendesk-auth.")
            raise Exception(
                f"Failed to {what}: HTTP {e.response.status_code} - {e.response.reason}. {e.response.text}{hint}"
            )
        except Exception as e:
            raise Exception(f"Failed to {what}: {str(e)}")

    @staticmethod
    def _page_info(data: Dict[str, Any], page: int, count: int) -> Dict[str, Any]:
        """Pagination metadata for an offset-paginated Zendesk list response."""
        return {
            'page': page,
            'count': count,
            'total_count': data.get('count', count),
            'has_more': data.get('next_page') is not None,
            'next_page': page + 1 if data.get('next_page') else None,
        }

    def _ticket_summary(self, t: Dict[str, Any]) -> Dict[str, Any]:
        """The ticket fields returned by list-style tools, with custom fields by name."""
        return {
            'id': t.get('id'),
            'subject': t.get('subject'),
            'status': t.get('status'),
            'priority': t.get('priority'),
            'created_at': t.get('created_at'),
            'updated_at': t.get('updated_at'),
            'requester_id': t.get('requester_id'),
            'assignee_id': t.get('assignee_id'),
            'organization_id': t.get('organization_id'),
            'tags': t.get('tags', []),
            'custom_fields': self._named_custom_fields(t.get('custom_fields', [])),
        }

    def get_user(self, user_id: int) -> Dict[str, Any]:
        """A user's name, email, role and organization, e.g. to resolve a requester_id."""
        u = self._get_json(f"users/{user_id}.json", f"get user {user_id}", scope="users:read")['user']
        return {k: u.get(k) for k in (
            'id', 'name', 'email', 'role', 'organization_id', 'time_zone', 'locale',
            'suspended', 'tags', 'created_at',
        )}

    def get_organization(self, organization_id: int) -> Dict[str, Any]:
        """An organization's name, domains, tags, notes and non-empty custom fields."""
        o = self._get_json(
            f"organizations/{organization_id}.json", f"get organization {organization_id}",
            scope="organizations:read",
        )['organization']
        result = {k: o.get(k) for k in (
            'id', 'name', 'domain_names', 'tags', 'details', 'notes', 'group_id', 'created_at',
        )}
        result['organization_fields'] = {
            k: v for k, v in (o.get('organization_fields') or {}).items() if v not in (None, '', [], False)
        }
        return result

    def list_ticket_fields(self) -> List[Dict[str, Any]]:
        """Every ticket field with its id, type and, for dropdowns, the allowed values."""
        try:
            fields = [f.to_dict() for f in self.client.ticket_fields()]
        except Exception as e:
            raise Exception(f"Failed to list ticket fields: {str(e)}")
        result = []
        for f in fields:
            entry = {k: f.get(k) for k in ('id', 'title', 'type', 'active')}
            options = f.get('custom_field_options')
            if options:
                entry['options'] = [{'name': o.get('name'), 'value': o.get('value')} for o in options]
            result.append(entry)
        return result

    def search_articles(
        self,
        query: str,
        locale: str | None = None,
        page: int = 1,
        per_page: int = 25,
    ) -> Dict[str, Any]:
        """Help Center articles matching a query, with a snippet rather than the full body."""
        params: Dict[str, Any] = {'query': query, 'page': page, 'per_page': min(per_page, 100)}
        if locale:
            params['locale'] = locale
        data = self._get_json("help_center/articles/search.json", "search articles", scope="hc:read", params=params)
        articles = [
            {k: a.get(k) for k in ('id', 'title', 'snippet', 'html_url', 'section_id', 'locale', 'updated_at')}
            for a in data.get('results', [])
        ]
        return {'articles': articles, **self._page_info(data, page, len(articles))}

    def get_article(self, article_id: int, locale: str | None = None) -> Dict[str, Any]:
        """One Help Center article with its full HTML body."""
        path = f"help_center/{locale}/articles/{article_id}.json" if locale else f"help_center/articles/{article_id}.json"
        a = self._get_json(path, f"get article {article_id}", scope="hc:read")['article']
        return {k: a.get(k) for k in (
            'id', 'title', 'body', 'html_url', 'section_id', 'locale', 'label_names', 'updated_at',
        )}

    def get_ticket_metrics(self, ticket_id: int) -> Dict[str, Any]:
        """
        A ticket's reply, resolution and wait times, plus the state of each SLA
        target applied to it (active, paused or achieved, with its breach time).
        SLA data is empty on plans or tickets without an SLA policy.
        """
        metric = self._get_json(
            f"tickets/{ticket_id}/metrics.json", f"get metrics for ticket {ticket_id}", scope="tickets:read",
        )['ticket_metric']
        ticket = self._get_json(
            f"tickets/{ticket_id}.json", f"get SLAs for ticket {ticket_id}", scope="tickets:read",
            params={'include': 'slas'},
        )['ticket']
        metric.pop('url', None)
        return {
            'ticket_id': ticket_id,
            'metrics': metric,
            'sla': (ticket.get('slas') or {}).get('policy_metrics', []),
        }

    def list_views(self, page: int = 1, per_page: int = 100) -> Dict[str, Any]:
        """The active shared and personal views available to the authenticated agent."""
        data = self._get_json(
            "views/active.json", "list views", scope="read",
            params={'page': page, 'per_page': min(per_page, 100)},
        )
        views = [{'id': v.get('id'), 'title': v.get('title')} for v in data.get('views', [])]
        return {'views': views, **self._page_info(data, page, len(views))}

    def get_view_tickets(
        self,
        view_id: int,
        page: int = 1,
        per_page: int = 25,
        sort_by: str | None = None,
        sort_order: str | None = None,
    ) -> Dict[str, Any]:
        """The tickets in a view, in the view's own order unless sort_by is given."""
        params: Dict[str, Any] = {'page': page, 'per_page': min(per_page, 100)}
        if sort_by:
            params['sort_by'] = sort_by
        if sort_order:
            params['sort_order'] = sort_order
        data = self._get_json(f"views/{view_id}/tickets.json", f"get tickets in view {view_id}", scope="read", params=params)
        tickets = [self._ticket_summary(t) for t in data.get('tickets', [])]
        return {'view_id': view_id, 'tickets': tickets, **self._page_info(data, page, len(tickets))}

    @cached_property
    def _ticket_field_names(self) -> Dict[int, str]:
        """Ticket field id -> title, fetched once per client. Duplicate titles get the id appended."""
        try:
            fields = [(f.id, f.title) for f in self.client.ticket_fields()]
        except Exception as e:
            raise Exception(f"Failed to fetch ticket field names: {str(e)}")
        counts = Counter(title for _, title in fields)
        return {fid: title if counts[title] == 1 else f"{title} ({fid})" for fid, title in fields}

    def _named_custom_fields(self, custom_fields: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Non-empty custom field values keyed by field title."""
        # Unset fields come back as None, '' or [], and unticked checkboxes as False.
        set_fields = [cf for cf in custom_fields if cf.get('value') not in (None, '', [], False)]
        if not set_fields:
            return {}
        names = self._ticket_field_names
        return {names.get(cf['id'], str(cf['id'])): cf['value'] for cf in set_fields}

    def get_all_articles(self) -> Dict[str, Any]:
        """
        Fetch help center articles as knowledge base.
        Returns a Dict of section -> [article].
        """
        try:
            # Get all sections
            sections = self.client.help_center.sections()

            # Get articles for each section
            kb = {}
            for section in sections:
                articles = self.client.help_center.sections.articles(section.id)
                kb[section.name] = {
                    'section_id': section.id,
                    'description': section.description,
                    'articles': [{
                        'id': article.id,
                        'title': article.title,
                        'body': article.body,
                        'updated_at': str(article.updated_at),
                        'url': article.html_url
                    } for article in articles]
                }

            return kb
        except Exception as e:
            raise Exception(f"Failed to fetch knowledge base: {str(e)}")

    def create_ticket(
        self,
        subject: str,
        description: str,
        requester_id: int | None = None,
        assignee_id: int | None = None,
        priority: str | None = None,
        type: str | None = None,
        tags: List[str] | None = None,
        custom_fields: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """
        Create a new Zendesk ticket using Zenpy and return essential fields.

        Args:
            subject: Ticket subject
            description: Ticket description (plain text). Will also be used as initial comment.
            requester_id: Optional requester user ID
            assignee_id: Optional assignee user ID
            priority: Optional priority (low, normal, high, urgent)
            type: Optional ticket type (problem, incident, question, task)
            tags: Optional list of tags
            custom_fields: Optional list of dicts: {id: int, value: Any}
        """
        try:
            ticket = ZenpyTicket(
                subject=subject,
                description=description,
                requester_id=requester_id,
                assignee_id=assignee_id,
                priority=priority,
                type=type,
                tags=tags,
                custom_fields=custom_fields,
            )
            created_audit = self.client.tickets.create(ticket)
            # Fetch created ticket id from audit
            created_ticket_id = getattr(getattr(created_audit, 'ticket', None), 'id', None)
            if created_ticket_id is None:
                # Fallback: try to read id from audit events
                created_ticket_id = getattr(created_audit, 'id', None)

            # Fetch full ticket to return consistent data
            created = self.client.tickets(id=created_ticket_id) if created_ticket_id else None

            return {
                'id': getattr(created, 'id', created_ticket_id),
                'subject': getattr(created, 'subject', subject),
                'description': getattr(created, 'description', description),
                'status': getattr(created, 'status', 'new'),
                'priority': getattr(created, 'priority', priority),
                'type': getattr(created, 'type', type),
                'created_at': str(getattr(created, 'created_at', '')),
                'updated_at': str(getattr(created, 'updated_at', '')),
                'requester_id': getattr(created, 'requester_id', requester_id),
                'assignee_id': getattr(created, 'assignee_id', assignee_id),
                'organization_id': getattr(created, 'organization_id', None),
                'tags': list(getattr(created, 'tags', tags or []) or []),
            }
        except Exception as e:
            raise Exception(f"Failed to create ticket: {str(e)}")

    def update_ticket(self, ticket_id: int, **fields: Any) -> Dict[str, Any]:
        """
        Update a Zendesk ticket with provided fields using Zenpy.

        Supported fields include common ticket attributes like:
        subject, status, priority, type, assignee_id, requester_id,
        tags (list[str]), custom_fields (list[dict]), due_at, etc.
        """
        try:
            with self._ticket_write_lock:
                # Load the ticket, mutate fields directly, and update
                ticket = self.client.tickets(id=ticket_id)
                for key, value in fields.items():
                    if value is None:
                        continue
                    setattr(ticket, key, value)

                # This call returns a TicketAudit (not a Ticket). Don't read attrs from it.
                self.client.tickets.update(ticket)

            # Fetch the fresh ticket to return consistent data
            refreshed = self.client.tickets(id=ticket_id)

            return {
                'id': refreshed.id,
                'subject': refreshed.subject,
                'description': refreshed.description,
                'status': refreshed.status,
                'priority': refreshed.priority,
                'type': getattr(refreshed, 'type', None),
                'created_at': str(refreshed.created_at),
                'updated_at': str(refreshed.updated_at),
                'requester_id': refreshed.requester_id,
                'assignee_id': refreshed.assignee_id,
                'organization_id': refreshed.organization_id,
                'tags': list(getattr(refreshed, 'tags', []) or []),
            }
        except Exception as e:
            raise Exception(f"Failed to update ticket {ticket_id}: {str(e)}")