import json

import pytest
from fastapi.testclient import TestClient

from src.agents.crm_agent import run_crm_agent, select_crm_action
from src.agents.crm_tools import (
    CRMStore,
    add_contact,
    add_deal,
    create_sample_crm_store,
    get_follow_ups,
    get_pipeline_summary,
    list_contacts,
    log_interaction,
    search_crm,
    update_contact_stage,
    use_crm_store,
)
from src.api.main import app


def test_crm_store_validation_rules():
    store = CRMStore()

    with pytest.raises(ValueError, match="Invalid email"):
        store.add_contact(name="Bad Email", email="not-an-email")

    with pytest.raises(ValueError, match="Stage must be one of"):
        store.add_contact(name="Bad Stage", email="bad@example.com", stage="vip")

    contact = store.add_contact(name="Jane Doe", email="Jane@Acme.com", company="Acme")
    assert contact.email == "jane@acme.com"

    with pytest.raises(ValueError, match="already exists"):
        store.add_contact(name="Jane Two", email="jane@acme.com")

    with pytest.raises(ValueError, match="greater than 0"):
        store.add_deal(contact.id, "Zero Deal", 0)

    with pytest.raises(ValueError, match="Contact not found"):
        store.update_contact_stage("missing@example.com", "customer")


def test_crm_tools_end_to_end_with_isolated_store():
    store = CRMStore()
    with use_crm_store(store):
        added = json.loads(
            add_contact.invoke(
                {
                    "name": "Maya Reed",
                    "email": "maya@solaris.example",
                    "company": "Solaris Labs",
                    "stage": "lead",
                }
            )
        )
        assert added["id"] == "C-0001"

        listed = json.loads(list_contacts.invoke({"stage": "lead"}))
        assert len(listed) == 1

        updated = json.loads(
            update_contact_stage.invoke(
                {"identifier": "maya@solaris.example", "stage": "prospect"}
            )
        )
        assert updated["stage"] == "prospect"

        deal = json.loads(
            add_deal.invoke(
                {
                    "contact_identifier": "Maya Reed",
                    "title": "Annual Analytics License",
                    "value": 12000,
                    "stage": "proposal",
                    "expected_close_date": "2027-01-30",
                }
            )
        )
        assert deal["id"] == "D-0001"

        pipeline = json.loads(get_pipeline_summary.invoke({}))
        assert pipeline["open_deals"] == 1
        assert pipeline["open_pipeline_value"] == 12000.0

        follow_ups_before = json.loads(get_follow_ups.invoke({}))
        assert len(follow_ups_before["uncontacted_leads"]) == 1

        logged = json.loads(
            log_interaction.invoke(
                {
                    "contact_identifier": "Maya Reed",
                    "interaction_type": "call",
                    "summary": "Reviewed integration timeline.",
                    "follow_up_date": "2027-01-05",
                }
            )
        )
        assert logged["id"] == "I-0001"

        follow_ups_after = json.loads(get_follow_ups.invoke({}))
        assert len(follow_ups_after["uncontacted_leads"]) == 0
        assert len(follow_ups_after["scheduled_follow_ups"]) == 1

        search = json.loads(search_crm.invoke({"query": "Solaris"}))
        assert len(search["contacts"]) == 1
        assert len(search["deals"]) == 1
        assert len(search["interactions"]) == 1


def test_crm_agent_routing():
    assert select_crm_action("List contacts") == ("list_contacts", {})
    assert select_crm_action("Show leads") == ("list_contacts", {"stage": "lead"})
    assert select_crm_action("Show pipeline summary") == ("get_pipeline_summary", {})
    assert select_crm_action("Show follow-ups") == ("get_follow_ups", {})
    assert select_crm_action("Search Acme") == ("search_crm", {"query": "Acme"})

    name, args = select_crm_action("Add contact Jane Doe, jane@acme.com, Acme Corp")
    assert name == "add_contact"
    assert args["name"] == "Jane Doe"
    assert args["email"] == "jane@acme.com"
    assert args["company"] == "Acme Corp"

    name, args = select_crm_action("Move jane@acme.com to customer")
    assert name == "update_contact_stage"
    assert args == {"identifier": "jane@acme.com", "stage": "customer"}

    name, args = select_crm_action(
        "Log call with Jane Doe: Discussed pricing, follow up 2027-01-05"
    )
    assert name == "log_interaction"
    assert args["interaction_type"] == "call"
    assert args["contact_identifier"] == "Jane Doe"
    assert args["follow_up_date"] == "2027-01-05"

    name, args = select_crm_action("Add deal Annual Plan worth $12,000 for Jane Doe")
    assert name == "add_deal"
    assert args["title"] == "Annual Plan"
    assert args["value"] == 12000.0
    assert args["contact_identifier"] == "Jane Doe"

    assert select_crm_action("help") == ("help", {})


def test_run_crm_agent_full_workflow():
    store = CRMStore()

    res = run_crm_agent("Add contact Jane Doe, jane@acme.com, Acme Corp", store=store)
    assert "Contact Added" in res
    assert "Jane Doe" in res

    res = run_crm_agent("Move jane@acme.com to customer", store=store)
    assert "Customer" in res

    res = run_crm_agent(
        "Log call with Jane Doe: Kickoff scheduled, follow up 2027-01-05",
        store=store,
    )
    assert "Interaction Logged" in res
    assert "2027-01-05" in res

    res = run_crm_agent(
        "Add deal Enterprise Plan worth $15,000 for Jane Doe",
        store=store,
    )
    assert "$15,000.00" in res

    res = run_crm_agent("Show pipeline summary", store=store)
    assert "Open pipeline value:** **$15,000.00**" in res

    res = run_crm_agent("Show follow-ups", store=store)
    assert "2027-01-05" in res

    res = run_crm_agent("Search Acme", store=store)
    assert "Enterprise Plan" in res


def test_sample_store_serialization_roundtrip():
    sample = create_sample_crm_store()
    serialized = sample.to_dict()
    restored = CRMStore.from_dict(serialized)
    assert restored.to_dict() == serialized
    next_contact = restored.add_contact(name="New User", email="new@example.com")
    assert next_contact.id == "C-0004"


def test_crm_api_endpoint_auth_and_snapshot(monkeypatch):
    client = TestClient(app)
    monkeypatch.delenv("AGENT_SERVICE_TOKEN", raising=False)
    assert client.post("/crm/execute", json={"message": "List contacts"}).status_code == 503

    monkeypatch.setenv("AGENT_SERVICE_TOKEN", "crm-secret")
    assert (
        client.post(
            "/crm/execute",
            json={"message": "List contacts"},
            headers={"Authorization": "Bearer wrong"},
        ).status_code
        == 401
    )

    headers = {"Authorization": "Bearer crm-secret"}
    create_resp = client.post(
        "/crm/execute",
        json={"message": "Add contact Sam Lee, sam@beta.example, Beta Inc"},
        headers=headers,
    )
    assert create_resp.status_code == 200, create_resp.text
    payload = create_resp.json()
    assert "Sam Lee" in payload["response"]
    assert len(payload["crm_data"]["contacts"]) == 1

    list_resp = client.post(
        "/crm/execute",
        json={"message": "Show leads", "crm_data": payload["crm_data"]},
        headers=headers,
    )
    assert list_resp.status_code == 200, list_resp.text
    assert "sam@beta.example" in list_resp.json()["response"]
