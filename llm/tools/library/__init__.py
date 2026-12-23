"""
Tool Library Registry: Master collection of 79 production domain tool contracts across 18 domains.
"""

from typing import Dict, List
from ..contract import ToolContract
from .payments import PAYMENTS_TOOLS
from .database import DATABASE_TOOLS
from .commerce import COMMERCE_TOOLS
from .crm import CRM_TOOLS
from .communication import COMMUNICATION_TOOLS
from .storage import STORAGE_TOOLS
from .devops import DEVOPS_TOOLS
from .web import WEB_TOOLS
from .calendar import CALENDAR_TOOLS
from .analytics import ANALYTICS_TOOLS
from .nigeria_ops import NIGERIA_OPS_TOOLS
from .industry_packs import INDUSTRY_DOMAIN_MAP, INDUSTRY_PACK_TOOLS

ALL_TOOLS: List[ToolContract] = (
    PAYMENTS_TOOLS
    + DATABASE_TOOLS
    + COMMERCE_TOOLS
    + CRM_TOOLS
    + COMMUNICATION_TOOLS
    + STORAGE_TOOLS
    + DEVOPS_TOOLS
    + WEB_TOOLS
    + CALENDAR_TOOLS
    + ANALYTICS_TOOLS
    + NIGERIA_OPS_TOOLS
    + INDUSTRY_PACK_TOOLS
)

TOOL_REGISTRY: Dict[str, ToolContract] = {t.name: t for t in ALL_TOOLS}

DOMAIN_TOOLS: Dict[str, List[ToolContract]] = {
    "payments": PAYMENTS_TOOLS,
    "database": DATABASE_TOOLS,
    "commerce": COMMERCE_TOOLS,
    "crm": CRM_TOOLS,
    "communication": COMMUNICATION_TOOLS,
    "storage": STORAGE_TOOLS,
    "devops": DEVOPS_TOOLS,
    "web": WEB_TOOLS,
    "calendar": CALENDAR_TOOLS,
    "analytics": ANALYTICS_TOOLS,
    "nigeria_ops": NIGERIA_OPS_TOOLS,
    **INDUSTRY_DOMAIN_MAP,
}

__all__ = [
    "ALL_TOOLS",
    "TOOL_REGISTRY",
    "DOMAIN_TOOLS",
    "PAYMENTS_TOOLS",
    "DATABASE_TOOLS",
    "COMMERCE_TOOLS",
    "CRM_TOOLS",
    "COMMUNICATION_TOOLS",
    "STORAGE_TOOLS",
    "DEVOPS_TOOLS",
    "WEB_TOOLS",
    "CALENDAR_TOOLS",
    "ANALYTICS_TOOLS",
    "NIGERIA_OPS_TOOLS",
    "INDUSTRY_PACK_TOOLS",
]
