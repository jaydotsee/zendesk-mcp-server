import asyncio
import json
import logging
from typing import Any, Dict

from cachetools.func import ttl_cache
from dotenv import load_dotenv
from mcp.server import InitializationOptions, NotificationOptions
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import AnyUrl

from zendesk_mcp_server.factory import build_client
from zendesk_mcp_server.zendesk_client import ZendeskClient

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("zendesk-mcp-server")
logger.info("zendesk mcp server started")

load_dotenv()

_zendesk_client: ZendeskClient | None = None


def get_zendesk_client() -> ZendeskClient:
    """
    Return the shared client, building it on first use.

    Construction is deferred rather than done at import time so that a
    configuration problem surfaces as a tool error the MCP client can display,
    instead of preventing the module from being imported at all.
    """
    global _zendesk_client
    if _zendesk_client is None:
        _zendesk_client = build_client()
    return _zendesk_client

server = Server("Zendesk Server")

TICKET_ANALYSIS_TEMPLATE = """
You are a helpful Zendesk support analyst. You've been asked to analyze ticket #{ticket_id}.

Please fetch the ticket info and comments to analyze it and provide:
1. A summary of the issue
2. The current status and timeline
3. Key points of interaction

Remember to be professional and focus on actionable insights.
"""

COMMENT_DRAFT_TEMPLATE = """
You are a helpful Zendesk support agent. You need to draft a response to ticket #{ticket_id}.

Please fetch the ticket info, comments and knowledge base to draft a professional and helpful response that:
1. Acknowledges the customer's concern
2. Addresses the specific issues raised
3. Provides clear next steps or ask for specific details need to proceed
4. Maintains a friendly and professional tone
5. Ask for confirmation before commenting on the ticket

The response should be formatted well and ready to be posted as a comment.
"""


@server.list_prompts()
async def handle_list_prompts() -> list[types.Prompt]:
    """List available prompts"""
    return [
        types.Prompt(
            name="analyze-ticket",
            description="Analyze a Zendesk ticket and provide insights",
            arguments=[
                types.PromptArgument(
                    name="ticket_id",
                    description="The ID of the ticket to analyze",
                    required=True,
                )
            ],
        ),
        types.Prompt(
            name="draft-ticket-response",
            description="Draft a professional response to a Zendesk ticket",
            arguments=[
                types.PromptArgument(
                    name="ticket_id",
                    description="The ID of the ticket to respond to",
                    required=True,
                )
            ],
        )
    ]


@server.get_prompt()
async def handle_get_prompt(name: str, arguments: Dict[str, str] | None) -> types.GetPromptResult:
    """Handle prompt requests"""
    if not arguments or "ticket_id" not in arguments:
        raise ValueError("Missing required argument: ticket_id")

    ticket_id = int(arguments["ticket_id"])
    try:
        if name == "analyze-ticket":
            prompt = TICKET_ANALYSIS_TEMPLATE.format(
                ticket_id=ticket_id
            )
            description = f"Analysis prompt for ticket #{ticket_id}"

        elif name == "draft-ticket-response":
            prompt = COMMENT_DRAFT_TEMPLATE.format(
                ticket_id=ticket_id
            )
            description = f"Response draft prompt for ticket #{ticket_id}"

        else:
            raise ValueError(f"Unknown prompt: {name}")

        return types.GetPromptResult(
            description=description,
            messages=[
                types.PromptMessage(
                    role="user",
                    content=types.TextContent(type="text", text=prompt.strip()),
                )
            ],
        )

    except Exception as e:
        logger.error(f"Error generating prompt: {e}")
        raise


@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    """List available Zendesk tools"""
    return [
        types.Tool(
            name="get_ticket",
            description="Retrieve a Zendesk ticket by its ID",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "integer",
                        "description": "The ID of the ticket to retrieve"
                    }
                },
                "required": ["ticket_id"]
            }
        ),
        types.Tool(
            name="create_ticket",
            description="Create a new Zendesk ticket",
            inputSchema={
                "type": "object",
                "properties": {
                    "subject": {"type": "string", "description": "Ticket subject"},
                    "description": {"type": "string", "description": "Ticket description"},
                    "requester_id": {"type": "integer"},
                    "assignee_id": {"type": "integer"},
                    "priority": {"type": "string", "description": "low, normal, high, urgent"},
                    "type": {"type": "string", "description": "problem, incident, question, task"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "custom_fields": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["subject", "description"],
            }
        ),
        types.Tool(
            name="get_tickets",
            description="Fetch the latest tickets with pagination support",
            inputSchema={
                "type": "object",
                "properties": {
                    "page": {
                        "type": "integer",
                        "description": "Page number",
                        "default": 1
                    },
                    "per_page": {
                        "type": "integer",
                        "description": "Number of tickets per page (max 100)",
                        "default": 25
                    },
                    "sort_by": {
                        "type": "string",
                        "description": "Field to sort by (created_at, updated_at, priority, status)",
                        "default": "created_at"
                    },
                    "sort_order": {
                        "type": "string",
                        "description": "Sort order (asc or desc)",
                        "default": "desc"
                    }
                },
                "required": []
            }
        ),
        types.Tool(
            name="search_tickets",
            description=(
                "Search tickets using Zendesk search syntax. Examples: "
                "'status:open organization:\"Acme\"', 'requester:jane@example.com created>2025-01-01', "
                "'tags:billing status<solved', or free text like 'login error'. "
                "Returns at most 1000 results per query; narrow by date to see more. "
                "Each ticket includes its tags and non-empty custom fields by name (e.g. 'Jira Issue'). "
                "Filter on a custom field with custom_field_<id>:<value>. "
                "Under OAuth this needs the `read` scope."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Zendesk search query; type:ticket is added automatically"
                    },
                    "page": {
                        "type": "integer",
                        "description": "Page number",
                        "default": 1
                    },
                    "per_page": {
                        "type": "integer",
                        "description": "Number of tickets per page (max 100)",
                        "default": 25
                    },
                    "sort_by": {
                        "type": "string",
                        "description": "Field to sort by (created_at, updated_at, priority, status, ticket_type)",
                        "default": "created_at"
                    },
                    "sort_order": {
                        "type": "string",
                        "description": "Sort order (asc or desc)",
                        "default": "desc"
                    }
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="get_ticket_comments",
            description=(
                "Retrieve a page of a ticket's comments, oldest first by default. "
                "Long tickets span several pages: check has_more and request next_page to read on, "
                "or use sort_order 'desc' to get the newest comments first."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "integer",
                        "description": "The ID of the ticket to get comments for"
                    },
                    "page": {
                        "type": "integer",
                        "description": "Page number",
                        "default": 1
                    },
                    "per_page": {
                        "type": "integer",
                        "description": "Number of comments per page (max 100)",
                        "default": 25
                    },
                    "sort_order": {
                        "type": "string",
                        "description": "asc (oldest first) or desc (newest first)",
                        "default": "asc"
                    }
                },
                "required": ["ticket_id"]
            }
        ),
        types.Tool(
            name="create_ticket_comment",
            description="Create a new comment on an existing Zendesk ticket",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "integer",
                        "description": "The ID of the ticket to comment on"
                    },
                    "comment": {
                        "type": "string",
                        "description": "The comment text. Markdown, plain text, and HTML are all accepted."
                    },
                    "public": {
                        "type": "boolean",
                        "description": "Whether the comment should be public",
                        "default": True
                    }
                },
                "required": ["ticket_id", "comment"]
            }
        ),
        types.Tool(
            name="get_ticket_attachment",
            description=(
                "Fetch a Zendesk ticket attachment by its content_url, from get_ticket_comments. "
                "Images (JPEG, PNG, GIF, WebP, including pasted screenshots) come back as images; "
                "text files such as logs, configs, YAML and JSON come back as text, cut off after 1 MB. "
                "A zip or tar.gz (up to 50 MB) comes back as a list of its files, each marked text or not: "
                "call again with member set to a file's name to read that file. A .gz of a single text "
                "file comes back as text. Binary files such as pprof profiles and PDFs are refused."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "content_url": {
                        "type": "string",
                        "description": "The content_url of the attachment from get_ticket_comments"
                    },
                    "member": {
                        "type": "string",
                        "description": "For a zip or tar.gz: the name of a file inside it to read, as listed"
                    }
                },
                "required": ["content_url"]
            }
        ),
        types.Tool(
            name="update_ticket",
            description="Update fields on an existing Zendesk ticket (e.g., status, priority, assignee_id)",
            inputSchema={
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "integer", "description": "The ID of the ticket to update"},
                    "subject": {"type": "string"},
                    "status": {"type": "string", "description": "new, open, pending, on-hold, solved, closed"},
                    "priority": {"type": "string", "description": "low, normal, high, urgent"},
                    "type": {"type": "string"},
                    "assignee_id": {"type": "integer"},
                    "requester_id": {"type": "integer"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "custom_fields": {"type": "array", "items": {"type": "object"}},
                    "due_at": {"type": "string", "description": "ISO8601 datetime"}
                },
                "required": ["ticket_id"]
            }
        ),
        types.Tool(
            name="get_user",
            description="Get a user's name, email, role and organization by ID, e.g. a ticket's requester_id or assignee_id",
            inputSchema={
                "type": "object",
                "properties": {"user_id": {"type": "integer", "description": "The ID of the user"}},
                "required": ["user_id"]
            }
        ),
        types.Tool(
            name="get_organization",
            description=(
                "Get an organization's name, domains, tags, notes and custom fields by ID, "
                "e.g. a ticket's organization_id. Under OAuth this needs the `organizations:read` scope."
            ),
            inputSchema={
                "type": "object",
                "properties": {"organization_id": {"type": "integer", "description": "The ID of the organization"}},
                "required": ["organization_id"]
            }
        ),
        types.Tool(
            name="list_ticket_fields",
            description=(
                "List every ticket field with its ID, type and, for dropdowns, the allowed values. "
                "Use the ID to filter search_tickets with custom_field_<id>:<value>, or to set custom_fields."
            ),
            inputSchema={"type": "object", "properties": {}, "required": []}
        ),
        types.Tool(
            name="search_articles",
            description="Search Help Center articles. Returns titles, URLs and a snippet; use get_article for the full text.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search text"},
                    "locale": {"type": "string", "description": "Optional locale, e.g. en-us"},
                    "page": {"type": "integer", "description": "Page number", "default": 1},
                    "per_page": {"type": "integer", "description": "Articles per page (max 100)", "default": 25}
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="get_article",
            description="Get a Help Center article's full HTML body by ID",
            inputSchema={
                "type": "object",
                "properties": {
                    "article_id": {"type": "integer", "description": "The ID of the article"},
                    "locale": {"type": "string", "description": "Optional locale, e.g. en-us"}
                },
                "required": ["article_id"]
            }
        ),
        types.Tool(
            name="get_ticket_metrics",
            description=(
                "Get a ticket's reply, resolution and wait times, reopens and replies, plus each SLA "
                "target applied to it (metric, stage active/paused/achieved, breach_at)"
            ),
            inputSchema={
                "type": "object",
                "properties": {"ticket_id": {"type": "integer", "description": "The ID of the ticket"}},
                "required": ["ticket_id"]
            }
        ),
        types.Tool(
            name="list_views",
            description="List the active shared and personal views (ticket queues). Under OAuth this needs the `read` scope.",
            inputSchema={
                "type": "object",
                "properties": {
                    "page": {"type": "integer", "description": "Page number", "default": 1},
                    "per_page": {"type": "integer", "description": "Views per page (max 100)", "default": 100}
                },
                "required": []
            }
        ),
        types.Tool(
            name="get_view_tickets",
            description=(
                "List the tickets in a view, with tags and custom fields by name. "
                "Under OAuth this needs the `read` scope."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "view_id": {"type": "integer", "description": "The ID of the view, from list_views"},
                    "page": {"type": "integer", "description": "Page number", "default": 1},
                    "per_page": {"type": "integer", "description": "Tickets per page (max 100)", "default": 25},
                    "sort_by": {"type": "string", "description": "Optional field to sort by; defaults to the view's own order"},
                    "sort_order": {"type": "string", "description": "Optional sort order (asc or desc)"}
                },
                "required": ["view_id"]
            }
        )
    ]


# Read-only tools whose client method has the same name and takes the tool's
# arguments as keyword arguments: tool name -> required arguments.
LOOKUP_TOOLS = {
    "get_user": ["user_id"],
    "get_organization": ["organization_id"],
    "list_ticket_fields": [],
    "search_articles": ["query"],
    "get_article": ["article_id"],
    "get_ticket_metrics": ["ticket_id"],
    "list_views": [],
    "get_view_tickets": ["view_id"],
}


@server.call_tool()
async def handle_call_tool(
        name: str,
        arguments: dict[str, Any] | None
) -> list[types.TextContent]:
    """
    Handle Zendesk tool execution requests.

    The Zendesk calls block, so they run in a worker thread. That keeps the
    event loop free to serve other requests and to act on a cancellation
    while a slow call is in flight.
    """
    return await asyncio.to_thread(_call_tool, name, arguments)


def _call_tool(
        name: str,
        arguments: dict[str, Any] | None
) -> list[types.TextContent]:
    try:
        if name == "get_ticket":
            if not arguments:
                raise ValueError("Missing arguments")
            ticket = get_zendesk_client().get_ticket(arguments["ticket_id"])
            return [types.TextContent(
                type="text",
                text=json.dumps(ticket)
            )]

        elif name == "create_ticket":
            if not arguments:
                raise ValueError("Missing arguments")
            created = get_zendesk_client().create_ticket(
                subject=arguments.get("subject"),
                description=arguments.get("description"),
                requester_id=arguments.get("requester_id"),
                assignee_id=arguments.get("assignee_id"),
                priority=arguments.get("priority"),
                type=arguments.get("type"),
                tags=arguments.get("tags"),
                custom_fields=arguments.get("custom_fields"),
            )
            return [types.TextContent(
                type="text",
                text=json.dumps({"message": "Ticket created successfully", "ticket": created}, indent=2)
            )]

        elif name == "get_tickets":
            page = arguments.get("page", 1) if arguments else 1
            per_page = arguments.get("per_page", 25) if arguments else 25
            sort_by = arguments.get("sort_by", "created_at") if arguments else "created_at"
            sort_order = arguments.get("sort_order", "desc") if arguments else "desc"

            tickets = get_zendesk_client().get_tickets(
                page=page,
                per_page=per_page,
                sort_by=sort_by,
                sort_order=sort_order
            )
            return [types.TextContent(
                type="text",
                text=json.dumps(tickets, indent=2)
            )]

        elif name == "search_tickets":
            if not arguments or not arguments.get("query"):
                raise ValueError("Missing required argument: query")
            results = get_zendesk_client().search_tickets(
                query=arguments["query"],
                page=arguments.get("page", 1),
                per_page=arguments.get("per_page", 25),
                sort_by=arguments.get("sort_by", "created_at"),
                sort_order=arguments.get("sort_order", "desc"),
            )
            return [types.TextContent(
                type="text",
                text=json.dumps(results, indent=2)
            )]

        elif name == "get_ticket_comments":
            if not arguments:
                raise ValueError("Missing arguments")
            comments = get_zendesk_client().get_ticket_comments(
                ticket_id=arguments["ticket_id"],
                page=arguments.get("page", 1),
                per_page=arguments.get("per_page", 25),
                sort_order=arguments.get("sort_order", "asc"),
            )
            return [types.TextContent(
                type="text",
                text=json.dumps(comments)
            )]

        elif name == "create_ticket_comment":
            if not arguments:
                raise ValueError("Missing arguments")
            public = arguments.get("public", True)
            result = get_zendesk_client().post_comment(
                ticket_id=arguments["ticket_id"],
                comment=arguments["comment"],
                public=public
            )
            return [types.TextContent(
                type="text",
                text=f"Comment created successfully: {result}"
            )]

        elif name == "get_ticket_attachment":
            if not arguments:
                raise ValueError("Missing arguments")
            result = get_zendesk_client().get_ticket_attachment(
                arguments["content_url"], member=arguments.get("member") or None,
            )
            # Keyed on what the client returned, not the type: an SVG comes back as text.
            if "data" in result:
                return [types.ImageContent(
                    type="image",
                    data=result["data"],
                    mimeType=result["content_type"],
                )]
            if "files" in result:
                hint = "Call get_ticket_attachment again with member set to a file's name to read it."
                return [types.TextContent(type="text", text=json.dumps({**result, "hint": hint}, indent=2))]
            text = result["text"]
            if result["truncated"]:
                text += "\n\n[Attachment cut off after the first 1 MB]"
            return [types.TextContent(type="text", text=text)]

        elif name == "update_ticket":
            if not arguments:
                raise ValueError("Missing arguments")
            ticket_id = arguments.get("ticket_id")
            if ticket_id is None:
                raise ValueError("ticket_id is required")
            update_fields = {k: v for k, v in arguments.items() if k != "ticket_id"}
            updated = get_zendesk_client().update_ticket(ticket_id=int(ticket_id), **update_fields)
            return [types.TextContent(
                type="text",
                text=json.dumps({"message": "Ticket updated successfully", "ticket": updated}, indent=2)
            )]

        elif name in LOOKUP_TOOLS:
            arguments = arguments or {}
            missing = [a for a in LOOKUP_TOOLS[name] if arguments.get(a) in (None, "")]
            if missing:
                raise ValueError(f"Missing required argument: {', '.join(missing)}")
            result = getattr(get_zendesk_client(), name)(**arguments)
            return [types.TextContent(
                type="text",
                text=json.dumps(result, indent=2)
            )]

        else:
            raise ValueError(f"Unknown tool: {name}")

    except Exception as e:
        return [types.TextContent(
            type="text",
            text=f"Error: {str(e)}"
        )]


@server.list_resources()
async def handle_list_resources() -> list[types.Resource]:
    logger.debug("Handling list_resources request")
    return [
        types.Resource(
            uri=AnyUrl("zendesk://knowledge-base"),
            name="Zendesk Knowledge Base",
            description="Access to Zendesk Help Center articles and sections",
            mimeType="application/json",
        )
    ]


@ttl_cache(ttl=3600)
def get_cached_kb():
    return get_zendesk_client().get_all_articles()


@server.read_resource()
async def handle_read_resource(uri: AnyUrl) -> str:
    logger.debug(f"Handling read_resource request for URI: {uri}")
    if uri.scheme != "zendesk":
        logger.error(f"Unsupported URI scheme: {uri.scheme}")
        raise ValueError(f"Unsupported URI scheme: {uri.scheme}")

    path = str(uri).replace("zendesk://", "")
    if path != "knowledge-base":
        logger.error(f"Unknown resource path: {path}")
        raise ValueError(f"Unknown resource path: {path}")

    try:
        kb_data = await asyncio.to_thread(get_cached_kb)
        return json.dumps({
            "knowledge_base": kb_data,
            "metadata": {
                "sections": len(kb_data),
                "total_articles": sum(len(section['articles']) for section in kb_data.values()),
            }
        }, indent=2)
    except Exception as e:
        logger.error(f"Error fetching knowledge base: {e}")
        raise


async def main():
    # Run the server using stdin/stdout streams
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream=read_stream,
            write_stream=write_stream,
            initialization_options=InitializationOptions(
                server_name="Zendesk",
                server_version="0.1.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


if __name__ == "__main__":
    asyncio.run(main())
