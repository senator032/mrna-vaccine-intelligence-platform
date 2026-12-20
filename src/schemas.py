from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

NOTICE = 'Student engineering project output — not real clinical guidance.'


class ClinicalSafetyReport(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', allow_inf_nan=False)
    Eligible_For_Vaccine: bool
    Recommended_Dose_mg: float = Field(ge=0)
    Reasoning_Steps: list[str] = Field(min_length=1)
    FDA_Safety_Warnings_Cited: list[str]
    Disclaimer: Literal[NOTICE]
