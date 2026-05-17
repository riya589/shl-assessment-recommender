"""
main.py — FastAPI service exposing /health and /chat endpoints.
"""

from __future__ import annotations

import logging
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel, Field

from agent import run_agent

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational API that recommends SHL assessments for a given role.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class Message(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., description="Message text")


class ChatRequest(BaseModel):
    messages: List[Message] = Field(..., description="Full conversation history")


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation]
    end_of_conversation: bool


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Multi-turn conversational endpoint.
    Accepts the full conversation history and returns the next agent reply
    along with (optionally) a shortlist of SHL assessments.
    """
    # Convert pydantic messages to plain dicts for the agent
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    # Enforce turn cap: max 8 user turns
    user_turns = sum(1 for m in messages if m["role"] == "user")
    if user_turns > 8:
        return ChatResponse(
            reply="We've reached the maximum conversation length. Please start a new session.",
            recommendations=[],
            end_of_conversation=True,
        )

    result = run_agent(messages)

    return ChatResponse(
        reply=result["reply"],
        recommendations=[Recommendation(**r) for r in result["recommendations"]],
        end_of_conversation=result["end_of_conversation"],
    )
