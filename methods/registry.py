"""Name -> class registry (evaluator side and tests construct methods through this)."""
from .ehvi import EHVIMethod
from .ei_uu import EIUUMethod
from .oracle import OracleMethod
from .parego import ParEGOMethod
from .random_search import RandomMethod

METHODS = {"random": RandomMethod, "ehvi": EHVIMethod, "parego": ParEGOMethod,
           "eiuu": EIUUMethod, "oracle": OracleMethod}
