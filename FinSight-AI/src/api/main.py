
import hmac
import logging
import os
from datetime import date
from decimal import Decimal
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src.agents.crm_agent import run_crm_agent
from src.agents.crm_tools import CRMStore
from src.agents.graph import run_agent
from src.agents.tools import use_financial_data

logger = logging.getLogger(__name__)


app = FastAPI(
    title="FinSight AI API",
    description="AI-powered personal and business financial analytics API.",
    version="1.0.0",
)


class FinancialQuestion(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=1000,
        description="The financial question to analyze."
    )

    profile_type: str = Field(
        default="personal",
        description="Financial profile: personal or business."
    )


class Transaction(BaseModel):
    profile_type: Literal["personal", "business"]
    transaction_date: date
    category: str = Field(min_length=1, max_length=100)
    direction: Literal["income", "expense"]
    amount: Decimal = Field(gt=0, max_digits=14, decimal_places=2)


class AgentExecution(FinancialQuestion):
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)


class CRMExecution(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=1000,
        description="The CRM command or question to execute.",
    )
    crm_data: dict[str, Any] | None = Field(
        default=None,
        description="Optional serialized CRM snapshot containing contacts, deals, and interactions.",
    )


def verify_service_token(authorization: str | None = Header(default=None)):
    token = os.getenv("AGENT_SERVICE_TOKEN")
    if not token:
        raise HTTPException(status_code=503, detail="Agent service authentication is not configured.")
    if not authorization or not hmac.compare_digest(authorization, f"Bearer {token}"):
        raise HTTPException(status_code=401, detail="Unauthorized.")


@app.get("/")
def root():
    return {
        "application": "FinSight AI",
        "status": "online",
        "version": "1.0.0",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "FinSight AI API",
    }


@app.post("/ask", dependencies=[Depends(verify_service_token)])
def ask_financial_question(request: FinancialQuestion):
    profile = request.profile_type.lower().strip()

    if profile not in ["personal", "business"]:
        raise HTTPException(
            status_code=400,
            detail="Profile must be personal or business."
        )

    try:
        response = run_agent(
            question=request.question,
            profile_type=profile,
        )

        return {
            "profile_type": profile,
            "question": request.question,
            "response": response,
            "status": "success",
        }

    except Exception:
        logger.exception("Legacy financial agent execution failed")
        raise HTTPException(
            status_code=500,
            detail="Financial agent execution failed.",
        )


@app.post("/agent/execute", dependencies=[Depends(verify_service_token)])
def execute_agent(request: AgentExecution):
    profile = request.profile_type.lower().strip()
    if profile not in ("personal", "business"):
        raise HTTPException(status_code=400, detail="Profile must be personal or business.")
    transactions = [item.model_dump(mode="json") for item in request.transactions]
    if any(item["profile_type"] != profile for item in transactions):
        raise HTTPException(status_code=400, detail="All transactions must match the requested profile.")
    try:
        with use_financial_data(transactions):
            response = run_agent(question=request.question, profile_type=profile)
    except ValueError as error:
        logger.info("Agent could not answer: %s", error)
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception:
        logger.exception("Financial agent execution failed")
        raise HTTPException(status_code=500, detail="Financial agent execution failed.")
    return {"profile_type": profile, "question": request.question, "response": response}


@app.post("/crm/execute", dependencies=[Depends(verify_service_token)])
def execute_crm_agent(request: CRMExecution):
    try:
        store = (
            CRMStore.from_dict(request.crm_data)
            if request.crm_data is not None
            else CRMStore()
        )
        response = run_crm_agent(message=request.message, store=store)
    except (TypeError, ValueError) as error:
        logger.info("CRM agent could not execute: %s", error)
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception:
        logger.exception("CRM agent execution failed")
        raise HTTPException(status_code=500, detail="CRM agent execution failed.")
    return {
        "message": request.message,
        "response": response,
        "crm_data": store.to_dict(),
    }
