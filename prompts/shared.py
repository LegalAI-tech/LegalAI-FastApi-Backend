"""
Text and values shared by several prompts: the ground rules, the criminal-law
changeover guidance, who the reader is, and today's date.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

from prompts.loader import load

GUARDRAILS = load("shared/guardrails")
CRIMINAL_CODE_GUIDANCE = load("shared/legal_guidance")

# Roles that get the lawyer-facing tone; everyone else is treated as the public
LAWYER_ROLES = {"LAWYER", "FIRM_ADMIN", "FIRM_MEMBER"}

# India has a single time zone and no daylight saving
IST = timezone(timedelta(hours=5, minutes=30))


def audience_guidance(user_role: Optional[str]) -> str:
    is_lawyer = (user_role or "").upper() in LAWYER_ROLES
    return load("shared/audience_lawyer" if is_lawyer else "shared/audience_public")


def today() -> str:
    """Today's date in India, e.g. "6 November 2026", for deadline and code-changeover reasoning."""
    now = datetime.now(IST)
    return f"{now.day} {now:%B %Y}"
