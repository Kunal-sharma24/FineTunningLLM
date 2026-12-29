from typing import Literal, Optional
from pydantic import BaseModel

class TicketDecision(BaseModel) :
    #why -> literalls restrict to exact this JSON
    category: Literal["refund", "delivery", "payment", "account", "other"]
    priority: Literal["low", "medium", "high"]
    order_id : Optional[str]
    reply : str
    policy_source : Optional[str]
    needs_human : bool

