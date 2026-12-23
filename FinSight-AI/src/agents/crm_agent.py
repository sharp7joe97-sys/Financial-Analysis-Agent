"""Basic deterministic LangGraph CRM agent for FinSight AI."""

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.crm_tools import (
    CONTACT_STAGES,
    DEAL_STAGES,
    INTERACTION_TYPES,
    CRMStore,
    add_contact,
    add_deal,
    get_follow_ups,
    get_pipeline_summary,
    list_contacts,
    log_interaction,
    search_crm,
    update_contact_stage,
    use_crm_store,
)


class CRMAgentState(TypedDict):
    message: str
    tool_name: str
    tool_args: dict[str, Any]
    tool_result: str
    response: str


_TOOLS_BY_NAME = {
    "add_contact": add_contact,
    "list_contacts": list_contacts,
    "update_contact_stage": update_contact_stage,
    "log_interaction": log_interaction,
    "add_deal": add_deal,
    "get_pipeline_summary": get_pipeline_summary,
    "get_follow_ups": get_follow_ups,
    "search_crm": search_crm,
}

_EMAIL_PATTERN = re.compile(r"[^\s,;<>]+@[^\s,;<>]+\.[^\s,;<>]+")
_DATE_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_CURRENCY_PATTERN = re.compile(r"\$\s*([\d,]+(?:\.\d{1,2})?)")


def _format_currency(amount: float) -> str:
    return f"${amount:,.2f}"


def _extract_contact_stage(text: str) -> str | None:
    lowered = text.lower()
    stage_aliases = {
        "lead": ["leads", "lead"],
        "prospect": ["prospects", "prospect"],
        "customer": ["customers", "customer"],
        "churned": ["churned"],
    }
    for stage, aliases in stage_aliases.items():
        if any(re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in aliases):
            return stage
    return None


def _extract_deal_stage(text: str) -> str:
    lowered = text.lower()
    for stage in DEAL_STAGES:
        label = stage.replace("_", " ")
        if label in lowered or stage in lowered:
            return stage
    return "qualification"


def _parse_add_contact(message: str) -> dict[str, Any] | None:
    email_match = _EMAIL_PATTERN.search(message)
    if not email_match:
        return None
    email = email_match.group(0).rstrip(".,;")

    cleaned = re.sub(
        r"^(?:please\s+)?(?:add|create|new)\s+(?:a\s+)?(?:contact|lead|prospect|customer)\s*[:\-]?\s*",
        "",
        message.strip(),
        flags=re.IGNORECASE,
    )

    # Detect explicit stage word in the leading verb phrase (e.g. "create lead ...").
    stage = "lead"
    verb_match = re.match(
        r"^(?:please\s+)?(?:add|create|new)\s+(?:a\s+)?(lead|prospect|customer|churned)\b",
        message.strip(),
        flags=re.IGNORECASE,
    )
    if verb_match:
        stage = verb_match.group(1).lower()

    # Remove the email and split remaining fields on commas or " at ".
    without_email = (
        cleaned[: cleaned.lower().find(email.lower())]
        + " "
        + cleaned[cleaned.lower().find(email.lower()) + len(email) :]
    )
    parts = [part.strip(" ,;") for part in re.split(r"[,;]", without_email) if part.strip(" ,;")]

    name = ""
    company = ""
    if len(parts) >= 2:
        name = parts[0]
        company = re.sub(r"^(?:at|from|company\s*:)\s*", "", parts[1], flags=re.IGNORECASE).strip()
    elif len(parts) == 1:
        at_split = re.split(r"\s+at\s+", parts[0], maxsplit=1, flags=re.IGNORECASE)
        name = at_split[0].strip()
        if len(at_split) == 2:
            company = at_split[1].strip()

    company = re.sub(r"\s*\b(?:stage|status)\s*[:=]?\s*(?:lead|prospect|customer|churned)\b.*$", "", company, flags=re.IGNORECASE).strip()
    stage_override = re.search(r"\b(?:stage|status)\s*[:=]?\s*(lead|prospect|customer|churned)\b", message, flags=re.IGNORECASE)
    if stage_override:
        stage = stage_override.group(1).lower()

    if not name:
        return None

    return {
        "name": name,
        "email": email,
        "company": company,
        "stage": stage,
    }


def _parse_update_stage(message: str) -> dict[str, Any] | None:
    pattern = re.compile(
        r"(?:move|update|set|mark|change)\s+(?:contact\s+)?(.+?)(?:\s+stage)?\s+(?:to|as)\s+(lead|prospect|customer|churned)\b",
        re.IGNORECASE,
    )
    match = pattern.search(message.strip())
    if not match:
        return None
    identifier = match.group(1).strip(" .,:'\"")
    stage = match.group(2).lower()
    if not identifier or stage not in CONTACT_STAGES:
        return None
    return {"identifier": identifier, "stage": stage}


def _parse_log_interaction(message: str) -> dict[str, Any] | None:
    types_regex = "|".join(INTERACTION_TYPES)
    pattern = re.compile(
        rf"(?:log|record|add)\s+(?:a\s+)?({types_regex})\s+(?:with|for|to)\s+([^:;\-]+?)\s*[:;\-]\s*(.+)",
        re.IGNORECASE,
    )
    match = pattern.search(message.strip())
    if not match:
        return None

    interaction_type = match.group(1).lower()
    contact_identifier = match.group(2).strip(" .,")
    summary = match.group(3).strip()

    follow_up_date = None
    follow_up_match = re.search(
        r"(?:,?\s*follow[\s-]?up(?:\s+on)?\s+)(\d{4}-\d{2}-\d{2})",
        summary,
        flags=re.IGNORECASE,
    )
    if follow_up_match:
        follow_up_date = follow_up_match.group(1)
        summary = (summary[: follow_up_match.start()] + summary[follow_up_match.end() :]).strip(" ,;.")
    else:
        date_match = _DATE_PATTERN.search(summary)
        if date_match:
            follow_up_date = date_match.group(1)

    return {
        "contact_identifier": contact_identifier,
        "interaction_type": interaction_type,
        "summary": summary,
        "follow_up_date": follow_up_date,
    }


def _parse_add_deal(message: str) -> dict[str, Any] | None:
    value_match = _CURRENCY_PATTERN.search(message)
    if not value_match:
        value_match = re.search(r"\bworth\s+([\d,]+(?:\.\d{1,2})?)", message, flags=re.IGNORECASE)
    if not value_match:
        return None

    value = float(value_match.group(1).replace(",", ""))
    contact_match = re.search(r"\bfor\s+([^,;$]+?)(?:\s+(?:closing|close|stage)\b|$)", message, flags=re.IGNORECASE)
    if not contact_match:
        return None
    contact_identifier = contact_match.group(1).strip(" .,")

    title_section = re.sub(
        r"^(?:please\s+)?(?:add|create|new)\s+(?:a\s+)?(?:deal|opportunity)\s*[:\-]?\s*",
        "",
        message.strip(),
        flags=re.IGNORECASE,
    )
    title = re.split(r"\b(?:worth|for)\b|\$", title_section, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,:-")
    if not title:
        title = f"Deal for {contact_identifier}"

    close_match = _DATE_PATTERN.search(message)
    expected_close_date = close_match.group(1) if close_match else None

    return {
        "contact_identifier": contact_identifier,
        "title": title,
        "value": value,
        "stage": _extract_deal_stage(message),
        "expected_close_date": expected_close_date,
    }


def select_crm_action(message: str) -> tuple[str, dict[str, Any]]:
    """Deterministically route a natural-language CRM request to a tool and arguments."""
    text = message.strip()
    lowered = text.lower()

    if any(lowered.startswith(prefix) for prefix in ("add ", "create ", "new ", "please add ", "please create ")):
        if any(word in lowered for word in ("deal", "opportunity")):
            args = _parse_add_deal(text)
            if args:
                return "add_deal", args
        if any(word in lowered for word in ("contact", "lead", "prospect", "customer")):
            args = _parse_add_contact(text)
            if args:
                return "add_contact", args

    if any(word in lowered for word in ("log ", "record ", "add call", "add email", "add meeting", "add note")):
        args = _parse_log_interaction(text)
        if args:
            return "log_interaction", args

    if any(word in lowered for word in ("move ", "update ", "set ", "mark ", "change ")):
        args = _parse_update_stage(text)
        if args:
            return "update_contact_stage", args

    if any(phrase in lowered for phrase in ("pipeline", "deals summary", "deal summary", "deals overview", "win rate", "sales summary")):
        return "get_pipeline_summary", {}

    if any(phrase in lowered for phrase in ("follow up", "follow-up", "followup", "uncontacted", "next step", "pending task")):
        return "get_follow_ups", {}

    if any(word in lowered for word in ("search ", "find ", "look up ", "lookup ")):
        query = re.sub(r"^(?:please\s+)?(?:search|find|look\s*up)\s+(?:for\s+)?", "", text, flags=re.IGNORECASE).strip(" ?.")
        if query:
            return "search_crm", {"query": query}

    if any(word in lowered for word in ("list", "show", "all contacts", "contacts", "leads", "prospects", "customers")):
        stage = _extract_contact_stage(lowered)
        return "list_contacts", {"stage": stage} if stage else {}

    return "help", {}


def _format_help() -> str:
    return "\n".join(
        [
            "### CRM Assistant Commands",
            "",
            "Try one of these requests:",
            "- **List contacts:** `List contacts` or `Show leads`",
            "- **Add a contact:** `Add contact Jane Doe, jane@acme.com, Acme Corp`",
            "- **Update stage:** `Move jane@acme.com to customer`",
            "- **Log an interaction:** `Log call with Jane Doe: Discussed pricing, follow up 2027-01-05`",
            "- **Add a deal:** `Add deal Annual Plan worth $12,000 for Jane Doe`",
            "- **Pipeline summary:** `Show pipeline summary`",
            "- **Follow-ups:** `Show follow-ups`",
            "- **Search CRM:** `Search Acme`",
        ]
    )


def _format_tool_response(tool_name: str, payload: Any) -> str:
    if tool_name == "add_contact":
        return "\n".join(
            [
                "### Contact Added",
                "",
                f"- **ID:** `{payload['id']}`",
                f"- **Name:** {payload['name']}",
                f"- **Email:** {payload['email']}",
                f"- **Company:** {payload['company'] or '—'}",
                f"- **Stage:** {payload['stage'].title()}",
            ]
        )

    if tool_name == "update_contact_stage":
        return "\n".join(
            [
                "### Contact Stage Updated",
                "",
                f"- **Contact:** {payload['name']} (`{payload['id']}`)",
                f"- **New stage:** **{payload['stage'].title()}**",
            ]
        )

    if tool_name == "log_interaction":
        lines = [
            "### Interaction Logged",
            "",
            f"- **ID:** `{payload['id']}`",
            f"- **Type:** {payload['interaction_type'].title()}",
            f"- **Contact ID:** `{payload['contact_id']}`",
            f"- **Summary:** {payload['summary']}",
        ]
        if payload.get("follow_up_date"):
            lines.append(f"- **Follow-up date:** {payload['follow_up_date']}")
        return "\n".join(lines)

    if tool_name == "add_deal":
        lines = [
            "### Deal Created",
            "",
            f"- **ID:** `{payload['id']}`",
            f"- **Title:** {payload['title']}",
            f"- **Value:** {_format_currency(payload['value'])}",
            f"- **Stage:** {payload['stage'].replace('_', ' ').title()}",
            f"- **Contact ID:** `{payload['contact_id']}`",
        ]
        if payload.get("expected_close_date"):
            lines.append(f"- **Expected close:** {payload['expected_close_date']}")
        return "\n".join(lines)

    if tool_name == "list_contacts":
        if not payload:
            return "### Contacts\n\nNo matching contacts found."
        lines = [f"### Contacts ({len(payload)})", ""]
        for contact in payload:
            company = f" — {contact['company']}" if contact.get("company") else ""
            lines.append(
                f"- **{contact['name']}** (`{contact['id']}`){company} | {contact['email']} | *{contact['stage'].title()}*"
            )
        return "\n".join(lines)

    if tool_name == "get_pipeline_summary":
        lines = [
            "### Pipeline Summary",
            "",
            f"- **Open deals:** {payload['open_deals']}",
            f"- **Open pipeline value:** **{_format_currency(payload['open_pipeline_value'])}**",
            f"- **Closed won:** {payload['closed_won_deals']} ({_format_currency(payload['closed_won_value'])})",
            f"- **Win rate:** {payload['win_rate_pct']:.2f}%",
            "",
            "#### By Stage",
        ]
        for stage, metrics in payload["by_stage"].items():
            label = stage.replace("_", " ").title()
            lines.append(
                f"- **{label}:** {metrics['count']} deal(s) — {_format_currency(metrics['value'])}"
            )
        return "\n".join(lines)

    if tool_name == "get_follow_ups":
        lines = ["### Follow-Ups", ""]
        scheduled = payload["scheduled_follow_ups"]
        uncontacted = payload["uncontacted_leads"]

        lines.append(f"#### Scheduled ({len(scheduled)})")
        if scheduled:
            for item in scheduled:
                company = f" ({item['company']})" if item.get("company") else ""
                lines.append(
                    f"- **{item['follow_up_date']}** — {item['contact_name']}{company}: "
                    f"[{item['interaction_type'].title()}] {item['summary']}"
                )
        else:
            lines.append("- None scheduled.")

        lines.extend(["", f"#### Uncontacted Leads & Prospects ({len(uncontacted)})"])
        if uncontacted:
            for contact in uncontacted:
                company = f" — {contact['company']}" if contact.get("company") else ""
                lines.append(f"- **{contact['name']}**{company} ({contact['email']})")
        else:
            lines.append("- All active leads and prospects have been contacted.")
        return "\n".join(lines)

    if tool_name == "search_crm":
        lines = [f"### Search Results for '{payload['query']}'", ""]
        lines.append(f"- **Contacts:** {len(payload['contacts'])}")
        for contact in payload["contacts"]:
            lines.append(f"  - {contact['name']} ({contact['email']}) — {contact['company'] or 'No company'}")
        lines.append(f"- **Deals:** {len(payload['deals'])}")
        for deal in payload["deals"]:
            lines.append(
                f"  - {deal['title']} — {_format_currency(deal['value'])} ({deal['stage'].replace('_', ' ').title()})"
            )
        lines.append(f"- **Interactions:** {len(payload['interactions'])}")
        for interaction in payload["interactions"]:
            lines.append(f"  - [{interaction['interaction_type'].title()}] {interaction['summary']}")
        return "\n".join(lines)

    return _format_help()


def crm_agent_node(state: CRMAgentState) -> dict[str, Any]:
    message = state["message"]
    tool_name, tool_args = select_crm_action(message)

    if tool_name == "help":
        return {
            "tool_name": "help",
            "tool_args": {},
            "tool_result": "",
            "response": _format_help(),
        }

    tool = _TOOLS_BY_NAME[tool_name]
    try:
        raw_result = tool.invoke(tool_args)
        parsed = json.loads(raw_result)
        response = _format_tool_response(tool_name, parsed)
    except ValueError as error:
        raw_result = json.dumps({"error": str(error)})
        response = f"### Could Not Complete Request\n\n{error}"

    return {
        "tool_name": tool_name,
        "tool_args": tool_args,
        "tool_result": raw_result,
        "response": response,
    }


def build_crm_graph():
    """Build and compile the LangGraph workflow for the CRM agent."""
    workflow = StateGraph(CRMAgentState)
    workflow.add_node("crm_agent", crm_agent_node)
    workflow.add_edge(START, "crm_agent")
    workflow.add_edge("crm_agent", END)
    return workflow.compile()


def run_crm_agent(message: str, store: CRMStore | None = None) -> str:
    """Execute a CRM request against the provided store or default sample store."""
    if not message or not message.strip():
        raise ValueError("Message cannot be empty.")

    graph = build_crm_graph()
    initial_state: CRMAgentState = {
        "message": message.strip(),
        "tool_name": "",
        "tool_args": {},
        "tool_result": "",
        "response": "",
    }

    if store is not None:
        with use_crm_store(store):
            result = graph.invoke(initial_state)
    else:
        result = graph.invoke(initial_state)

    return result["response"]


def main() -> None:
    print("FinSight AI Basic CRM Agent (type 'exit' to quit)")
    print("Type 'help' to see example commands.\n")
    while True:
        try:
            user_input = input("CRM> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue
        print()
        print(run_crm_agent(user_input))
        print()


if __name__ == "__main__":
    main()
