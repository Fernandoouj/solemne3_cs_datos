"""Funciones de ingeniería de características y listas de columnas compartidas (Grupo 11)."""

import pandas as pd

NUM_ORIG = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CAT_COLS = [
    "Month",
    "VisitorType",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

BOOL_COLS = ["Weekend"]

FE_COLS = [
    "Total_Pages",
    "Avg_Product_Time",
    "Product_Page_Ratio",
    "Has_PageValue",
]

NUM_WITH_FE = NUM_ORIG + ["Total_Pages", "Avg_Product_Time", "Product_Page_Ratio"]
BIN_WITH_FE = BOOL_COLS + ["Has_PageValue"]


def add_engineered_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Agrega las 4 variables diseñadas con IA (Requisito 3.4) de forma determinista fila a fila."""
    d = df_in.copy()
    total_pages = d["Administrative"] + d["Informational"] + d["ProductRelated"]
    d["Total_Pages"] = total_pages
    d["Avg_Product_Time"] = d["ProductRelated_Duration"] / (d["ProductRelated"] + 1.0)
    d["Product_Page_Ratio"] = d["ProductRelated"] / (total_pages + 1.0)
    d["Has_PageValue"] = (d["PageValues"] > 0).astype(int)
    return d
