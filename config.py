"""
Крок 1 (продовження). Імпорти, логування та налаштування OpenRouter API.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from operator import add as op_add
from typing import Annotated, Literal, Optional, TypedDict

import numexpr as ne
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langchain_openrouter import ChatOpenRouter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field, field_validator

# Налаштування логування
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("data_analyst_agent")

# Завантаження API-ключа з .env
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

assert OPENROUTER_API_KEY, "Встановіть OPENROUTER_API_KEY у .env або змінних середовища"

# Ініціалізація моделі через OpenRouter
llm = ChatOpenRouter(
    model=OPENROUTER_MODEL,
    api_key=OPENROUTER_API_KEY,
    temperature=0.1,
    max_tokens=4096,
)

if __name__ == "__main__":
    print("✅ Середовище підготовлено. Модель:", OPENROUTER_MODEL)