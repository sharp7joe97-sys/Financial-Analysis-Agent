"""In-memory CRM store and LangChain tools for FinSight AI."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
import json
import re
from typing import Any

from langchain_core.tools import tool


CONTACT_STAGES = ("lead", "prospect", "customer", "churned")
DEAL_STAGES = (
    "qualification",
    "proposal",
    "negotiation",
    "closed_won",
    "closed_lost",
)
INTERACTION_TYPES = ("call", "email", "meeting", "note")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_iso_date(value: str | None) -> str | None:
    if value is None or not str(value).strip():
        return None
    cleaned = str(value).strip()
    date.fromisoformat(cleaned)
    return cleaned


@dataclass
class Contact:
    id: str
    name: str
    email: str
    company: str = ""
    stage: str = "lead"
    phone: str = ""
    notes: str = ""
    created_at: str = field(default_factory=_utc_now_iso)


@dataclass
class Deal:
    id: str
    contact_id: str
    title: str
    value: float
    stage: str = "qualification"
    expected_close_date: str | None = None
    notes: str = ""
    created_at: str = field(default_factory=_utc_now_iso)


@dataclass
class Interaction:
    id: str
    contact_id: str
    interaction_type: str
    summary: str
    follow_up_date: str | None = None
    created_at: str = field(default_factory=_utc_now_iso)


class CRMStore:
    """Lightweight, serializable CRM store for contacts, deals, and interactions."""

    def __init__(self) -> None:
        self.contacts: list[Contact] = []
        self.deals: list[Deal] = []
        self.interactions: list[Interaction] = []
        self._contact_seq = 0
        self._deal_seq = 0
        self._interaction_seq = 0

    def _next_id(self, prefix: str) -> str:
        if prefix == "C":
            self._contact_seq += 1
            return f"C-{self._contact_seq:04d}"
        if prefix == "D":
            self._deal_seq += 1
            return f"D-{self._deal_seq:04d}"
        self._interaction_seq += 1
        return f"I-{self._interaction_seq:04d}"

    def _sync_sequences(self) -> None:
        def max_num(items: list[Any]) -> int:
            best = 0
            for item in items:
                match = re.search(r"-(\d+)$", str(item.id))
                if match:
                    best = max(best, int(match.group(1)))
            return best

        self._contact_seq = max(self._contact_seq, max_num(self.contacts))
        self._deal_seq = max(self._deal_seq, max_num(self.deals))
        self._interaction_seq = max(self._interaction_seq, max_num(self.interactions))

    def find_contact(self, identifier: str) -> Contact | None:
        """Look up a contact by exact ID, email, or case-insensitive name match."""
        needle = identifier.strip().lower()
        if not needle:
            return None

        for contact in self.contacts:
            if contact.id.lower() == needle or contact.email.lower() == needle:
                return contact

        for contact in self.contacts:
            if contact.name.lower() == needle:
                return contact

        matches = [
            contact
            for contact in self.contacts
            if needle in contact.name.lower() or needle in contact.company.lower()
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def add_contact(
        self,
        name: str,
        email: str,
        company: str = "",
        stage: str = "lead",
        phone: str = "",
        notes: str = "",
    ) -> Contact:
        clean_name = name.strip()
        clean_email = email.strip().lower()
        clean_stage = stage.strip().lower()

        if not clean_name:
            raise ValueError("Contact name is required.")
        if not _EMAIL_RE.match(clean_email):
            raise ValueError(f"Invalid email address: {email}")
        if clean_stage not in CONTACT_STAGES:
            raise ValueError(
                f"Stage must be one of: {', '.join(CONTACT_STAGES)}."
            )
        if any(c.email.lower() == clean_email for c in self.contacts):
            raise ValueError(f"A contact with email '{clean_email}' already exists.")

        contact = Contact(
            id=self._next_id("C"),
            name=clean_name,
            email=clean_email,
            company=company.strip(),
            stage=clean_stage,
            phone=phone.strip(),
            notes=notes.strip(),
        )
        self.contacts.append(contact)
        return contact

    def list_contacts(
        self,
        stage: str | None = None,
        query: str | None = None,
    ) -> list[Contact]:
        results = list(self.contacts)
        if stage:
            clean_stage = stage.strip().lower()
            if clean_stage not in CONTACT_STAGES:
                raise ValueError(
                    f"Stage must be one of: {', '.join(CONTACT_STAGES)}."
                )
            results = [c for c in results if c.stage == clean_stage]
        if query:
            needle = query.strip().lower()
            results = [
                c
                for c in results
                if needle in c.name.lower()
                or needle in c.email.lower()
                or needle in c.company.lower()
                or needle in c.notes.lower()
            ]
        return results

    def update_contact_stage(self, identifier: str, stage: str) -> Contact:
        clean_stage = stage.strip().lower()
        if clean_stage not in CONTACT_STAGES:
            raise ValueError(
                f"Stage must be one of: {', '.join(CONTACT_STAGES)}."
            )
        contact = self.find_contact(identifier)
        if contact is None:
            raise ValueError(f"Contact not found: '{identifier}'.")
        contact.stage = clean_stage
        return contact

    def log_interaction(
        self,
        contact_identifier: str,
        interaction_type: str,
        summary: str,
        follow_up_date: str | None = None,
    ) -> Interaction:
        contact = self.find_contact(contact_identifier)
        if contact is None:
            raise ValueError(f"Contact not found: '{contact_identifier}'.")

        clean_type = interaction_type.strip().lower()
        if clean_type not in INTERACTION_TYPES:
            raise ValueError(
                f"Interaction type must be one of: {', '.join(INTERACTION_TYPES)}."
            )
        clean_summary = summary.strip()
        if not clean_summary:
            raise ValueError("Interaction summary is required.")

        parsed_follow_up = _validate_iso_date(follow_up_date)
        interaction = Interaction(
            id=self._next_id("I"),
            contact_id=contact.id,
            interaction_type=clean_type,
            summary=clean_summary,
            follow_up_date=parsed_follow_up,
        )
        self.interactions.append(interaction)
        return interaction

    def add_deal(
        self,
        contact_identifier: str,
        title: str,
        value: float,
        stage: str = "qualification",
        expected_close_date: str | None = None,
        notes: str = "",
    ) -> Deal:
        contact = self.find_contact(contact_identifier)
        if contact is None:
            raise ValueError(f"Contact not found: '{contact_identifier}'.")

        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Deal title is required.")
        numeric_value = float(value)
        if numeric_value <= 0:
            raise ValueError("Deal value must be greater than 0.")
        clean_stage = stage.strip().lower()
        if clean_stage not in DEAL_STAGES:
            raise ValueError(
                f"Deal stage must be one of: {', '.join(DEAL_STAGES)}."
            )

        parsed_close = _validate_iso_date(expected_close_date)
        deal = Deal(
            id=self._next_id("D"),
            contact_id=contact.id,
            title=clean_title,
            value=round(numeric_value, 2),
            stage=clean_stage,
            expected_close_date=parsed_close,
            notes=notes.strip(),
        )
        self.deals.append(deal)
        return deal

    def get_pipeline_summary(self) -> dict[str, Any]:
        by_stage: dict[str, dict[str, Any]] = {
            stage: {"count": 0, "value": 0.0} for stage in DEAL_STAGES
        }
        open_value = 0.0
        open_count = 0
        won_value = 0.0
        won_count = 0
        lost_count = 0

        for deal in self.deals:
            bucket = by_stage[deal.stage]
            bucket["count"] += 1
            bucket["value"] = round(bucket["value"] + deal.value, 2)
            if deal.stage == "closed_won":
                won_count += 1
                won_value = round(won_value + deal.value, 2)
            elif deal.stage == "closed_lost":
                lost_count += 1
            else:
                open_count += 1
                open_value = round(open_value + deal.value, 2)

        closed_total = won_count + lost_count
        win_rate = round((won_count / closed_total) * 100, 2) if closed_total > 0 else 0.0

        return {
            "total_deals": len(self.deals),
            "open_deals": open_count,
            "open_pipeline_value": open_value,
            "closed_won_deals": won_count,
            "closed_won_value": won_value,
            "closed_lost_deals": lost_count,
            "win_rate_pct": win_rate,
            "by_stage": by_stage,
        }

    def get_follow_ups(self) -> dict[str, Any]:
        contacts_by_id = {c.id: c for c in self.contacts}
        scheduled = []
        contacted_ids = set()

        for interaction in self.interactions:
            contacted_ids.add(interaction.contact_id)
            if interaction.follow_up_date:
                contact = contacts_by_id.get(interaction.contact_id)
                scheduled.append(
                    {
                        "interaction_id": interaction.id,
                        "contact_id": interaction.contact_id,
                        "contact_name": contact.name if contact else interaction.contact_id,
                        "company": contact.company if contact else "",
                        "follow_up_date": interaction.follow_up_date,
                        "interaction_type": interaction.interaction_type,
                        "summary": interaction.summary,
                    }
                )

        scheduled.sort(key=lambda item: item["follow_up_date"])

        uncontacted_leads = [
            asdict(c)
            for c in self.contacts
            if c.stage in ("lead", "prospect") and c.id not in contacted_ids
        ]

        return {
            "scheduled_follow_ups": scheduled,
            "uncontacted_leads": uncontacted_leads,
        }

    def search(self, query: str) -> dict[str, Any]:
        needle = query.strip().lower()
        if not needle:
            raise ValueError("Search query is required.")

        contacts = [
            asdict(c)
            for c in self.contacts
            if needle in c.name.lower()
            or needle in c.email.lower()
            or needle in c.company.lower()
            or needle in c.stage.lower()
            or needle in c.notes.lower()
        ]
        contact_ids = {c["id"] for c in contacts}
        deals = [
            asdict(d)
            for d in self.deals
            if needle in d.title.lower()
            or needle in d.stage.lower()
            or needle in d.notes.lower()
            or d.contact_id in contact_ids
        ]
        interactions = [
            asdict(i)
            for i in self.interactions
            if needle in i.summary.lower()
            or needle in i.interaction_type.lower()
            or i.contact_id in contact_ids
        ]
        return {
            "query": query.strip(),
            "contacts": contacts,
            "deals": deals,
            "interactions": interactions,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "contacts": [asdict(c) for c in self.contacts],
            "deals": [asdict(d) for d in self.deals],
            "interactions": [asdict(i) for i in self.interactions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CRMStore":
        store = cls()
        for raw_contact in data.get("contacts", []):
            store.contacts.append(Contact(**raw_contact))
        for raw_deal in data.get("deals", []):
            store.deals.append(Deal(**raw_deal))
        for raw_interaction in data.get("interactions", []):
            store.interactions.append(Interaction(**raw_interaction))
        store._sync_sequences()
        return store


def create_sample_crm_store() -> CRMStore:
    """Create a sample CRM dataset for local demos and exploration."""
    store = CRMStore()
    alice = store.add_contact(
        name="Alice Carter",
        email="alice@northwind.example",
        company="Northwind Logistics",
        stage="customer",
        phone="555-0101",
        notes="Quarterly analytics review customer.",
    )
    ben = store.add_contact(
        name="Ben Patel",
        email="ben@apexhealth.example",
        company="Apex Health",
        stage="prospect",
        phone="555-0102",
        notes="Interested in cash flow forecasting.",
    )
    claire = store.add_contact(
        name="Claire Lin",
        email="claire@brightretail.example",
        company="Bright Retail",
        stage="lead",
        phone="555-0103",
        notes="Inbound inquiry from website demo form.",
    )

    store.add_deal(
        contact_identifier=alice.id,
        title="Annual Platform Renewal",
        value=24000,
        stage="closed_won",
        expected_close_date="2026-11-15",
    )
    store.add_deal(
        contact_identifier=ben.id,
        title="Forecasting Suite Rollout",
        value=15000,
        stage="proposal",
        expected_close_date="2027-01-20",
    )
    store.add_deal(
        contact_identifier=claire.id,
        title="Starter Analytics Plan",
        value=6000,
        stage="qualification",
        expected_close_date="2027-02-10",
    )

    store.log_interaction(
        contact_identifier=alice.id,
        interaction_type="meeting",
        summary="Completed Q4 executive business review.",
        follow_up_date="2027-01-10",
    )
    store.log_interaction(
        contact_identifier=ben.id,
        interaction_type="email",
        summary="Sent pricing proposal and security overview.",
        follow_up_date="2026-12-29",
    )
    return store


_default_crm_store: CRMStore | None = None
_request_crm_store: ContextVar[CRMStore | None] = ContextVar(
    "request_crm_store", default=None
)


def get_crm_store() -> CRMStore:
    """Return the active request-scoped CRM store, or the default sample store."""
    global _default_crm_store
    scoped = _request_crm_store.get()
    if scoped is not None:
        return scoped
    if _default_crm_store is None:
        _default_crm_store = create_sample_crm_store()
    return _default_crm_store


@contextmanager
def use_crm_store(store: CRMStore):
    """Provide an isolated CRM store for a single agent execution or test."""
    token = _request_crm_store.set(store)
    try:
        yield store
    finally:
        _request_crm_store.reset(token)


@tool
def add_contact(
    name: str,
    email: str,
    company: str = "",
    stage: str = "lead",
    phone: str = "",
    notes: str = "",
) -> str:
    """Add a new contact to the CRM."""
    contact = get_crm_store().add_contact(
        name=name,
        email=email,
        company=company,
        stage=stage,
        phone=phone,
        notes=notes,
    )
    return json.dumps(asdict(contact), default=str)


@tool
def list_contacts(stage: str | None = None, query: str | None = None) -> str:
    """List CRM contacts, optionally filtered by stage or search text."""
    contacts = get_crm_store().list_contacts(stage=stage, query=query)
    return json.dumps([asdict(c) for c in contacts], default=str)


@tool
def update_contact_stage(identifier: str, stage: str) -> str:
    """Update a contact's lifecycle stage (lead, prospect, customer, churned)."""
    contact = get_crm_store().update_contact_stage(
        identifier=identifier,
        stage=stage,
    )
    return json.dumps(asdict(contact), default=str)


@tool
def log_interaction(
    contact_identifier: str,
    interaction_type: str,
    summary: str,
    follow_up_date: str | None = None,
) -> str:
    """Log a call, email, meeting, or note for a contact."""
    interaction = get_crm_store().log_interaction(
        contact_identifier=contact_identifier,
        interaction_type=interaction_type,
        summary=summary,
        follow_up_date=follow_up_date,
    )
    return json.dumps(asdict(interaction), default=str)


@tool
def add_deal(
    contact_identifier: str,
    title: str,
    value: float,
    stage: str = "qualification",
    expected_close_date: str | None = None,
) -> str:
    """Create a new sales deal associated with a contact."""
    deal = get_crm_store().add_deal(
        contact_identifier=contact_identifier,
        title=title,
        value=value,
        stage=stage,
        expected_close_date=expected_close_date,
    )
    return json.dumps(asdict(deal), default=str)


@tool
def get_pipeline_summary() -> str:
    """Summarize total open pipeline, stage breakdown, and win rate."""
    return json.dumps(get_crm_store().get_pipeline_summary(), default=str)


@tool
def get_follow_ups() -> str:
    """List scheduled follow-ups and uncontacted leads or prospects."""
    return json.dumps(get_crm_store().get_follow_ups(), default=str)


@tool
def search_crm(query: str) -> str:
    """Search across contacts, deals, and logged interactions."""
    return json.dumps(get_crm_store().search(query), default=str)


CRM_TOOLS = [
    add_contact,
    list_contacts,
    update_contact_stage,
    log_interaction,
    add_deal,
    get_pipeline_summary,
    get_follow_ups,
    search_crm,
]
