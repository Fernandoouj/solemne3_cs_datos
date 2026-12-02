"""Validación robusta de registros individuales y archivos CSV para el dashboard (Requisitos 9.3 y 9.4)."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

REQUIRED_COLUMNS: List[str] = [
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
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

INT_COUNT_COLS = ["Administrative", "Informational", "ProductRelated"]
FLOAT_NONNEG_COLS = [
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration",
    "PageValues",
]
RATE_COLS = ["BounceRates", "ExitRates"]

VALID_MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VALID_VISITOR_TYPES = ["Returning_Visitor", "New_Visitor", "Other"]
CODE_RANGES = {
    "OperatingSystems": (1, 8),
    "Browser": (1, 13),
    "Region": (1, 9),
    "TrafficType": (1, 20),
}


def _parse_float(value: Any, field: str) -> Tuple[Optional[float], Optional[str]]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None, f"**{field}** está vacío. Ingresa un número válido."
    if isinstance(value, str):
        s = value.strip().replace(",", ".")
        if s == "":
            return None, f"**{field}** está vacío. Ingresa un número válido."
        try:
            num = float(s)
        except ValueError:
            return None, f"**{field}** contiene '{value}', que no es un número. Corrige ingresando solo dígitos (ej. 0 o 12.5)."
    else:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return None, f"**{field}** no es un valor numérico válido."
    if not np.isfinite(num):
        return None, f"**{field}** debe ser un número finito."
    return num, None


def _parse_bool(value: Any, field: str) -> Tuple[Optional[bool], Optional[str]]:
    if isinstance(value, (bool, np.bool_)):
        return bool(value), None
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None, f"**{field}** está vacío. Usa True o False."
    s = str(value).strip().lower()
    if s in {"true", "1", "1.0", "si", "sí", "yes", "verdadero"}:
        return True, None
    if s in {"false", "0", "0.0", "no", "falso"}:
        return False, None
    return None, f"**{field}** tiene valor '{value}'. Corrige usando `True` o `False`."


def validate_single_record(raw: Dict[str, Any]) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """Valida un registro individual devolviendo (DataFrame limpio o None, lista de errores, lista de advertencias)."""
    errors: List[str] = []
    warnings: List[str] = []
    parsed: Dict[str, Any] = {}

    for col in INT_COUNT_COLS:
        val, err = _parse_float(raw.get(col), col)
        if err:
            errors.append(err)
            continue
        if val < 0:
            errors.append(f"**{col}** no puede ser negativo (recibido: {val:g}). Ingresa un entero mayor o igual a 0.")
        elif abs(val - round(val)) > 1e-6:
            errors.append(f"**{col}** debe ser un número entero de páginas (recibido: {val:g}). Redondea al entero más cercano.")
        else:
            parsed[col] = int(round(val))

    for col in FLOAT_NONNEG_COLS:
        val, err = _parse_float(raw.get(col), col)
        if err:
            errors.append(err)
            continue
        if val < 0:
            errors.append(f"**{col}** no puede ser negativo (recibido: {val:g}). Ingresa un valor mayor o igual a 0.")
        else:
            parsed[col] = float(val)

    for col in RATE_COLS:
        val, err = _parse_float(raw.get(col), col)
        if err:
            errors.append(err)
            continue
        if val < 0.0 or val > 0.20:
            errors.append(
                f"**{col}** debe estar entre `0.00` y `0.20` (escala de Google Analytics del dataset UCI; recibido: {val:g})."
            )
        else:
            parsed[col] = float(val)

    if "BounceRates" in parsed and "ExitRates" in parsed:
        if parsed["BounceRates"] > parsed["ExitRates"] + 1e-6:
            errors.append(
                f"Inconsistencia lógica: **BounceRates** ({parsed['BounceRates']:.4f}) no puede superar a **ExitRates** "
                f"({parsed['ExitRates']:.4f}) porque todo rebote implica una salida. Ajusta ambos valores."
            )

    val_sd, err_sd = _parse_float(raw.get("SpecialDay"), "SpecialDay")
    if err_sd:
        errors.append(err_sd)
    elif val_sd < 0.0 or val_sd > 1.0:
        errors.append(f"**SpecialDay** debe estar entre `0.0` y `1.0` (recibido: {val_sd:g}).")
    else:
        parsed["SpecialDay"] = float(val_sd)

    # Categóricas nominales
    month_val = raw.get("Month")
    if month_val is None or str(month_val).strip() == "":
        errors.append(f"**Month** está vacío. Selecciona uno de: {', '.join(VALID_MONTHS)}.")
    else:
        m_str = str(month_val).strip()
        if m_str not in VALID_MONTHS:
            extra = " (Enero y Abril no existen en el dataset UCI original)." if m_str.lower() in {"jan", "apr", "enero", "abril"} else ""
            errors.append(
                f"**Month** inválido ('{m_str}'){extra} Usa uno de: {', '.join(VALID_MONTHS)}."
            )
        else:
            parsed["Month"] = m_str

    vis_val = raw.get("VisitorType")
    if vis_val is None or str(vis_val).strip() == "":
        errors.append(f"**VisitorType** está vacío. Usa uno de: {', '.join(VALID_VISITOR_TYPES)}.")
    else:
        v_str = str(vis_val).strip()
        if v_str not in VALID_VISITOR_TYPES:
            errors.append(f"**VisitorType** inválido ('{v_str}'). Usa uno de: {', '.join(VALID_VISITOR_TYPES)}.")
        else:
            parsed["VisitorType"] = v_str

    for col, (lo, hi) in CODE_RANGES.items():
        val, err = _parse_float(raw.get(col), col)
        if err:
            errors.append(err)
            continue
        if abs(val - round(val)) > 1e-6 or int(round(val)) < lo or int(round(val)) > hi:
            errors.append(f"**{col}** debe ser un código entero entre `{lo}` y `{hi}` (recibido: {val:g}).")
        else:
            parsed[col] = int(round(val))

    wk_val, err_wk = _parse_bool(raw.get("Weekend"), "Weekend")
    if err_wk:
        errors.append(err_wk)
    else:
        parsed["Weekend"] = wk_val

    # Advertencias no bloqueantes pero útiles para coherencia de negocio
    if not errors:
        if parsed["ProductRelated"] == 0 and parsed["ProductRelated_Duration"] > 0:
            warnings.append(
                "Indicaste `ProductRelated = 0` pero `ProductRelated_Duration > 0`. Verifica si faltó ingresar páginas de producto."
            )
        if parsed["Administrative"] == 0 and parsed["Administrative_Duration"] > 0:
            warnings.append(
                "Indicaste `Administrative = 0` pero `Administrative_Duration > 0`."
            )
        if parsed["PageValues"] == 0:
            warnings.append(
                "Alerta de punto ciego (Etapa 8): en sesiones con `PageValues = 0`, el Recall del modelo en prueba cae a 15,4 % "
                "(72 % de los falsos negativos). Interpreta el resultado con cautela operativa."
            )
        if parsed["Month"] in {"Jul", "Sep"}:
            warnings.append(
                f"Alerta estacional (Etapa 8): en el mes `{parsed['Month']}` el Recall en prueba estuvo bajo el umbral 0,70 "
                "(45 % en Jul; 56 % en Sep) por menor volumen histórico."
            )
        return pd.DataFrame([parsed], columns=REQUIRED_COLUMNS), errors, warnings

    return None, errors, warnings


def validate_csv_dataframe(df_raw: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """Valida un archivo CSV completo fila a fila devolviendo (DataFrame limpio o None, errores, advertencias)."""
    if df_raw is None or df_raw.empty:
        return None, ["El archivo CSV no contiene registros. Incluye al menos una fila con las 17 variables requeridas."], []

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df_raw.columns]
    if missing_cols:
        return (
            None,
            [
                f"Faltan {len(missing_cols)} columna(s) obligatoria(s) en el CSV: `{', '.join(missing_cols)}`. "
                "Descarga la plantilla CSV válida para ver los nombres exactos."
            ],
            [],
        )

    all_errors: List[str] = []
    all_warnings: List[str] = []
    valid_rows: List[pd.DataFrame] = []

    if len(df_raw) > 500:
        all_warnings.append(f"El archivo tiene {len(df_raw)} filas; se procesarán todas las filas válidas (límite recomendado ≤ 500 para agilidad).")

    for idx, row in df_raw[REQUIRED_COLUMNS].iterrows():
        clean_row, errs, _ = validate_single_record(row.to_dict())
        if errs:
            fila_num = int(idx) + 2  # +2 considerando encabezado en fila 1 del CSV
            all_errors.append(f"**Fila {fila_num} del CSV:** " + " | ".join(errs))
            if len(all_errors) >= 15:
                all_errors.append("Se detuvo el listado en 15 filas con errores. Corrige el archivo CSV y vuelve a cargarlo.")
                break
        else:
            valid_rows.append(clean_row)

    if all_errors:
        return None, all_errors, all_warnings

    clean_df = pd.concat(valid_rows, ignore_index=True)
    n_pv0 = int((clean_df["PageValues"] == 0).sum())
    if n_pv0 > 0:
        all_warnings.append(
            f"{n_pv0} de {len(clean_df)} sesión(es) tienen `PageValues = 0` (segmento con menor sensibilidad según auditoría Etapa 8)."
        )
    return clean_df, [], all_warnings
