"""Dashboard Interactivo - Solemne III: Predicción de Intención de Compra en E-commerce (Grupo 11)."""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features import FE_COLS, add_engineered_features
from src.validation import (
    REQUIRED_COLUMNS,
    VALID_MONTHS,
    VALID_VISITOR_TYPES,
    validate_csv_dataframe,
    validate_single_record,
)

# --- Configuración de página ---
st.set_page_config(
    page_title="CRO E-commerce | Dashboard Grupo 11",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = ROOT_DIR / "models"


@st.cache_resource(show_spinner="Cargando modelo y calibrador...")
def load_models():
    rf_model = joblib.load(MODELS_DIR / "modelo_ganador_rf.joblib")
    cal_model = joblib.load(MODELS_DIR / "calibrador_isotonic.joblib")
    return rf_model, cal_model


@st.cache_data(show_spinner="Cargando resultados de evaluación...")
def load_data():
    with open(MODELS_DIR / "resultados_evaluacion.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    df_test = pd.read_csv(MODELS_DIR / "test_set_dashboard.csv")
    return meta, df_test


try:
    rf_model, cal_model = load_models()
    meta, df_test = load_data()
except Exception as exc:
    st.error(
        f"No se pudieron cargar los artefactos del modelo desde `{MODELS_DIR}`. "
        f"Verifica que los archivos `.joblib`, `.json` y `.csv` estén presentes. Detalle: {exc}"
    )
    st.stop()


# --- Inicialización de estado para filtros y presets del formulario ---
def init_filter_state():
    defaults = {
        "flt_threshold": 0.50,
        "flt_months": list(VALID_MONTHS),
        "flt_visitors": list(VALID_VISITOR_TYPES),
        "flt_pv": "Todas las sesiones",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_filters():
    st.session_state["flt_threshold"] = 0.50
    st.session_state["flt_months"] = list(VALID_MONTHS)
    st.session_state["flt_visitors"] = list(VALID_VISITOR_TYPES)
    st.session_state["flt_pv"] = "Todas las sesiones"


FORM_PRESETS = {
    "alta_intencion": {
        "Administrative": "4",
        "Administrative_Duration": "110.5",
        "Informational": "1",
        "Informational_Duration": "45.0",
        "ProductRelated": "34",
        "ProductRelated_Duration": "1320.0",
        "BounceRates": "0.004",
        "ExitRates": "0.015",
        "PageValues": "28.5",
        "SpecialDay": "0.0",
        "Month": "Nov",
        "OperatingSystems": "2",
        "Browser": "2",
        "Region": "1",
        "TrafficType": "2",
        "VisitorType": "New_Visitor",
        "Weekend": False,
    },
    "exploratoria_pv0": {
        "Administrative": "0",
        "Administrative_Duration": "0.0",
        "Informational": "0",
        "Informational_Duration": "0.0",
        "ProductRelated": "12",
        "ProductRelated_Duration": "310.0",
        "BounceRates": "0.025",
        "ExitRates": "0.055",
        "PageValues": "0.0",
        "SpecialDay": "0.0",
        "Month": "May",
        "OperatingSystems": "2",
        "Browser": "2",
        "Region": "3",
        "TrafficType": "1",
        "VisitorType": "Returning_Visitor",
        "Weekend": True,
    },
    "invalida": {
        "Administrative": "-3",
        "Administrative_Duration": "abc",
        "Informational": "1.5",
        "Informational_Duration": "0",
        "ProductRelated": "10",
        "ProductRelated_Duration": "-50",
        "BounceRates": "0.18",
        "ExitRates": "0.10",
        "PageValues": "",
        "SpecialDay": "1.5",
        "Month": "Nov",
        "OperatingSystems": "2",
        "Browser": "2",
        "Region": "1",
        "TrafficType": "2",
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    },
}


def apply_form_preset(preset_key: str):
    for k, v in FORM_PRESETS[preset_key].items():
        st.session_state[f"in_{k}"] = v


init_filter_state()
if "in_Administrative" not in st.session_state:
    apply_form_preset("alta_intencion")


# --- Barra lateral: Controles de exploración coordinados (Requisito 9.6) ---
with st.sidebar:
    st.header("🎛️ Controles de Exploración")
    st.caption(
        "Modifica el umbral operativo o filtra segmentos del conjunto de prueba (`X_test`, "
        "`n = 2.935`) para actualizar todos los indicadores y gráficos."
    )

    threshold = st.slider(
        "1. Umbral de decisión (puntaje balanceado RF)",
        min_value=0.10,
        max_value=0.90,
        step=0.05,
        key="flt_threshold",
        help="Valor oficial del Cuaderno 1 = 0,50. Bajar el umbral aumenta Recall (más compras detectadas) pero incrementa falsas alarmas.",
    )

    months_sel = st.multiselect(
        "2. Filtrar por Mes (Month)",
        options=VALID_MONTHS,
        key="flt_months",
        help="Meses disponibles en UCI ID 468 (Enero y Abril no existen en los datos originales).",
    )

    visitors_sel = st.multiselect(
        "3. Filtrar por Tipo de Visitante",
        options=VALID_VISITOR_TYPES,
        key="flt_visitors",
    )

    pv_filter = st.radio(
        "4. Segmento por PageValues (Auditoría Etapa 8)",
        options=["Todas las sesiones", "Solo PageValues > 0", "Solo PageValues == 0"],
        key="flt_pv",
    )

    st.button("Restablecer vista oficial (Cuaderno 1)", on_click=reset_filters, use_container_width=True)

    st.divider()
    st.markdown(
        "**Trazabilidad del Proyecto**\n"
        "- **Grupo:** 11 | **Semilla (`SEED`):** `11`\n"
        "- **Fuente:** UCI Repository (`ID 468`, DOI `10.24432/C5F88Q`)\n"
        "- **Modelo ganador:** `Random Forest (balanced)`\n"
        "- **Criterio de éxito (1.5):** `Recall (True) ≥ 0,70`"
    )


# --- Encabezado, contexto, fuente y hallazgo principal (Requisito 9.6) ---
st.title("🛒 Predicción de Intención de Compra en E-commerce (CRO)")
st.markdown(
    "**Usuario objetivo:** Jefe de E-commerce / Optimización de Conversión (CRO) &nbsp;|&nbsp; "
    "**Decisión apoyada:** Priorizar asistencia en vivo o recordatorios de cierre sobre sesiones con alta propensión a compra sin saturar recursos en tráfico exploratorio.  \n"
    "**Fuente de datos:** *Online Shoppers Purchasing Intention Dataset* (UCI ML Repository, ID `468`, Sakar et al., 2019 — `12.330` sesiones reales, sin datos sintéticos; muestra estratificada `80 %` con `SEED = 11` → `X_test = 2.935` sesiones)."
)

st.info(
    "**Hallazgo principal e implicación para la decisión (`Cuaderno 1, celda 19`):** "
    "En la evaluación sobre prueba reservada (`umbral = 0,50`), al priorizar únicamente el **20,03 % del tráfico** "
    "(`588` de `2.935` sesiones), el modelo **Random Forest (`balanced`)** captura el **76,64 % de las compras reales** "
    "(`351 / 458`, cumpliendo el criterio `Recall ≥ 0,70`) con una conversión efectiva de **59,69 %** (`3,8×` la tasa base de `15,60 %`), "
    "mientras que el **79,97 % restante** convierte apenas al **4,56 %**. "
    "**Implicación:** permite focalizar soporte comercial en 1 de cada 5 sesiones, recomendando validar *uplift* incremental mediante un piloto A/B previo a producción."
)

# --- Aplicar filtros activos sobre X_test ---
mask = df_test["Month"].isin(months_sel) & df_test["VisitorType"].isin(visitors_sel)
if pv_filter == "Solo PageValues > 0":
    mask &= df_test["PageValues"] > 0
elif pv_filter == "Solo PageValues == 0":
    mask &= df_test["PageValues"] == 0

df_filt = df_test.loc[mask].copy()

is_official_view = (
    abs(threshold - 0.50) < 1e-9
    and set(months_sel) == set(VALID_MONTHS)
    and set(visitors_sel) == set(VALID_VISITOR_TYPES)
    and pv_filter == "Todas las sesiones"
)

if is_official_view:
    st.success(
        f"**Vista activa:** Evaluación oficial completa en `X_test` (`n = {len(df_filt):,}` sesiones, `458` compras reales, `umbral = 0,50`) — cifras 100 % coincidentes con `Cuaderno 1, celdas 17–21`."
    )
else:
    st.warning(
        f"**Vista filtrada / simulada:** `{len(df_filt):,}` de `{len(df_test):,}` sesiones de `X_test` | "
        f"`umbral = {threshold:.2f}` | Meses: `{len(months_sel)}/10` | Visitantes: `{len(visitors_sel)}/3` | Segmento: `{pv_filter}`."
    )


# --- Pestañas principales ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Resultados y Exploración (9.2 y 9.6)",
    "🔍 Interpretabilidad y Auditoría IA (6.2 y 8.3)",
    "🧪 Evaluar Nuevo Registro / CSV (9.3 y 9.4)",
    "📋 Ficha Metodológica y Límites",
])


# ==============================================================================
# TAB 1: RESULTADOS DEL MODELO Y EXPLORACIÓN INTERACTIVA
# ==============================================================================
with tab1:
    if df_filt.empty:
        st.warning(
            "La combinación actual de filtros no contiene sesiones en el conjunto de prueba (`0` registros). "
            "Selecciona al menos un mes y un tipo de visitante en la barra lateral, o presiona **Restablecer vista oficial**."
        )
    else:
        y_true_f = df_filt["Revenue_Real"].values.astype(int)
        y_score_f = df_filt["Prob_Compra_RF"].values
        y_pred_f = (y_score_f >= threshold).astype(int)

        n_seg = len(df_filt)
        n_pos_real = int(y_true_f.sum())
        n_pred_pos = int(y_pred_f.sum())
        pct_priorizado = (n_pred_pos / n_seg) * 100.0
        conv_priorizado = (y_true_f[y_pred_f == 1].mean() * 100.0) if n_pred_pos > 0 else 0.0
        conv_base_seg = (y_true_f.mean()) * 100.0

        rec_val = recall_score(y_true_f, y_pred_f, zero_division=0) if n_pos_real > 0 else None
        prec_val = precision_score(y_true_f, y_pred_f, zero_division=0) if n_pred_pos > 0 else 0.0
        f1_val = f1_score(y_true_f, y_pred_f, zero_division=0) if n_pos_real > 0 else None
        acc_val = accuracy_score(y_true_f, y_pred_f)
        pr_auc_val = average_precision_score(y_true_f, y_score_f) if (0 < n_pos_real < n_seg) else None
        roc_auc_val = roc_auc_score(y_true_f, y_score_f) if (0 < n_pos_real < n_seg) else None

        # Fila de KPIs dinámicos
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            if rec_val is not None:
                delta_rec = f"{(rec_val - 0.70)*100:+.2f} pp vs meta"
                st.metric("Recall (Compra)", f"{rec_val*100:.2f} %", delta=delta_rec)
            else:
                st.metric("Recall (Compra)", "N/A", delta="0 compras reales", delta_color="off")
        with c2:
            st.metric("Precisión (Compra)", f"{prec_val*100:.2f} %", help="Fracción de sesiones priorizadas que compraron realmente.")
        with c3:
            st.metric("F1-score (Compra)", f"{f1_val:.4f}" if f1_val is not None else "N/A")
        with c4:
            st.metric("PR-AUC", f"{pr_auc_val:.4f}" if pr_auc_val is not None else "N/A",
                      help=f"ROC-AUC en vista activa: {roc_auc_val:.4f}" if roc_auc_val is not None else "Requiere ambas clases.")
        with c5:
            st.metric("Tráfico Priorizado", f"{pct_priorizado:.2f} %", delta=f"{n_pred_pos:,} de {n_seg:,} ses.", delta_color="off")
        with c6:
            lift_txt = f"{conv_priorizado / conv_base_seg:.1f}× base ({conv_base_seg:.1f}%)" if conv_base_seg > 0 else "Sin base"
            st.metric("Conv. en Priorizadas", f"{conv_priorizado:.2f} %", delta=lift_txt, delta_color="off")

        if n_pos_real == 0:
            st.info(
                "El subconjunto filtrado no contiene compras reales (`Revenue = True = 0`, por ejemplo al aislar únicamente `Feb`). "
                "Las métricas de sensibilidad (`Recall`, `F1`, `PR-AUC`) requieren al menos una compra real."
            )

        # Gráficos principales lado a lado
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            cm = confusion_matrix(y_true_f, y_pred_f, labels=[0, 1])
            vn_c, fp_c, fn_c, vp_c = cm.ravel()
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_pct = np.divide(cm * 100.0, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

            text_matrix = [
                [f"<b>VN = {vn_c:,}</b><br>({cm_pct[0,0]:.1f} % de False)", f"<b>FP = {fp_c:,}</b><br>({cm_pct[0,1]:.1f} % de False)"],
                [f"<b>FN = {fn_c:,}</b><br>({cm_pct[1,0]:.1f} % de True)", f"<b>VP = {vp_c:,}</b><br>({cm_pct[1,1]:.1f} % de True)"],
            ]

            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Pred: Sin compra (0)", "Pred: Con compra (1)"],
                    y=["Real: Sin compra (0)", "Real: Con compra (1)"],
                    colorscale="Blues",
                    showscale=False,
                    text=text_matrix,
                    texttemplate="%{text}",
                    textfont={"size": 13},
                    hovertemplate="Real: %{y}<br>Predicho: %{x}<br>Sesiones: %{z:,}<extra></extra>",
                )
            )
            fig_cm.update_layout(
                title=f"Matriz de Confusión Interactiva (n={n_seg:,}, umbral={threshold:.2f})",
                xaxis_title="Clase predicha por Random Forest",
                yaxis_title="Clase real observada",
                yaxis_autorange="reversed",
                height=390,
                margin=dict(l=20, r=20, t=55, b=40),
            )
            st.plotly_chart(fig_cm, use_container_width=True)
            st.caption(
                f"Exactitud en vista activa: `{acc_val*100:.2f} %`. "
                f"Los `{fp_c:,}` falsos positivos representan sesiones intervenidas sin compra final; "
                f"los `{fn_c:,}` falsos negativos son compras no detectadas."
            )

        with col_g2:
            if 0 < n_pos_real < n_seg:
                p_curve, r_curve, _ = precision_recall_curve(y_true_f, y_score_f)
                fig_pr = go.Figure()
                fig_pr.add_trace(
                    go.Scatter(
                        x=r_curve,
                        y=p_curve,
                        mode="lines",
                        name=f"Random Forest (PR-AUC = {pr_auc_val:.4f})",
                        line=dict(color="#C44E52", width=3),
                        hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
                    )
                )
                fig_pr.add_hline(
                    y=y_true_f.mean(),
                    line_dash="dot",
                    line_color="gray",
                    annotation_text=f"Azar ({y_true_f.mean():.3f})",
                    annotation_position="bottom right",
                )
                fig_pr.add_vline(
                    x=0.70,
                    line_dash="dash",
                    line_color="#2E7D32",
                    annotation_text="Meta Recall = 0,70",
                    annotation_position="top left",
                )
                fig_pr.add_trace(
                    go.Scatter(
                        x=[rec_val],
                        y=[prec_val],
                        mode="markers+text",
                        name=f"Umbral activo ({threshold:.2f})",
                        marker=dict(color="#111111", size=12, symbol="diamond"),
                        text=[f"Umbral {threshold:.2f}"],
                        textposition="top right",
                        hovertemplate=f"Umbral: {threshold:.2f}<br>Recall: {rec_val:.4f}<br>Precision: {prec_val:.4f}<extra></extra>",
                    )
                )
                fig_pr.update_layout(
                    title="Curva Precision-Recall y Punto Operativo Activo",
                    xaxis_title="Recall (Sensibilidad clase Compra)",
                    yaxis_title="Precisión (Clase Compra)",
                    xaxis=dict(range=[0, 1.03]),
                    yaxis=dict(range=[0, 1.03]),
                    height=390,
                    legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
                    margin=dict(l=20, r=20, t=55, b=65),
                )
                st.plotly_chart(fig_pr, use_container_width=True)
                st.caption(
                    "Mover el deslizador de umbral en la barra lateral desplaza el diamante negro sobre la curva para simular "
                    "el compromiso entre capturar más ventas (Recall) y reducir falsas alarmas (Precisión)."
                )
            else:
                st.info("La curva Precision-Recall requiere sesiones de ambas clases (`Compra` y `Sin compra`) en el filtro activo.")

        # Gráfico 3: Exploración dinámica por Mes o Tipo de Visitante
        st.subheader("Desempeño por Segmento en la Vista Activa")
        dim_explore = st.radio(
            "Agrupar análisis por:",
            options=["Month", "VisitorType"],
            horizontal=True,
            format_func=lambda x: "Mes (Estacionalidad)" if x == "Month" else "Tipo de Visitante",
        )

        seg_rows = []
        for grp, d_g in df_filt.groupby(dim_explore):
            yt = d_g["Revenue_Real"].values.astype(int)
            yp = (d_g["Prob_Compra_RF"].values >= threshold).astype(int)
            pos_g = int(yt.sum())
            seg_rows.append({
                "Segmento": grp,
                "Sesiones": len(d_g),
                "Compras_Reales": pos_g,
                "Conversion_Real_Pct": round(yt.mean() * 100, 2),
                "Recall_Pct": round(recall_score(yt, yp, zero_division=0) * 100, 2) if pos_g > 0 else np.nan,
                "Precision_Pct": round(precision_score(yt, yp, zero_division=0) * 100, 2) if yp.sum() > 0 else 0.0,
            })
        df_seg = pd.DataFrame(seg_rows)
        if dim_explore == "Month":
            order_m = [m for m in VALID_MONTHS if m in df_seg["Segmento"].values]
            df_seg["Segmento"] = pd.Categorical(df_seg["Segmento"], categories=order_m, ordered=True)
            df_seg = df_seg.sort_values("Segmento")

        fig_seg = go.Figure()
        fig_seg.add_trace(
            go.Bar(
                x=df_seg["Segmento"].astype(str),
                y=df_seg["Recall_Pct"],
                name="Recall (%)",
                marker_color=[
                    "#C44E52" if (pd.notna(v) and v < 70.0) else "#4C72B0"
                    for v in df_seg["Recall_Pct"]
                ],
                text=[f"{v:.1f}%" if pd.notna(v) else "N/A" for v in df_seg["Recall_Pct"]],
                textposition="outside",
                hovertemplate="Segmento: %{x}<br>Recall: %{y:.2f}%<extra></extra>",
            )
        )
        fig_seg.add_trace(
            go.Scatter(
                x=df_seg["Segmento"].astype(str),
                y=df_seg["Precision_Pct"],
                name="Precisión (%)",
                mode="lines+markers",
                line=dict(color="#DD8452", width=2.5),
                marker=dict(size=8),
                hovertemplate="Segmento: %{x}<br>Precisión: %{y:.2f}%<extra></extra>",
            )
        )
        fig_seg.add_hline(y=70.0, line_dash="dash", line_color="#2E7D32", annotation_text="Meta Recall = 70 %")
        fig_seg.update_layout(
            title=f"Recall y Precisión por {'Mes' if dim_explore == 'Month' else 'Tipo de Visitante'} (umbral = {threshold:.2f}; rojo = bajo 70 %)",
            xaxis_title="Mes" if dim_explore == "Month" else "Tipo de Visitante",
            yaxis_title="Porcentaje (%)",
            yaxis=dict(range=[0, 112]),
            height=380,
            margin=dict(l=20, r=20, t=55, b=40),
        )
        st.plotly_chart(fig_seg, use_container_width=True)

        # Tabla comparativa oficial del cuaderno (Requisito 9.2)
        with st.expander("📌 Tabla comparativa oficial de todos los modelos en X_test (Cuaderno 1, celda 17)", expanded=False):
            df_comp_of = pd.DataFrame(meta["test_comparison"])
            st.dataframe(df_comp_of, use_container_width=True, hide_index=True)
            st.caption(
                "Línea base y modelos alternativos evaluados bajo condiciones equivalentes sobre el conjunto de prueba reservado (`n = 2.935`, `SEED = 11`). "
                "Random Forest (`balanced`) fue elegido en validación cruzada y logra el mayor `PR-AUC` (`0,7369`), `ROC-AUC` (`0,9257`) y `Precisión` (`0,5969`)."
            )

        st.warning(
            "**Limitaciones clave para interpretar estos resultados (`Cuaderno 1, celdas 5, 16 y 21`):** "
            "(1) Los registros UCI corresponden a `2018` y **no incluyen enero ni abril**; "
            "(2) El modelo depende fuertemente de `PageValues` (`Recall` cae a `15,4 %` cuando `PageValues = 0`, explicando el `72 %` de los falsos negativos); "
            "(3) Los atributos resumen la sesión cerrada, por lo que antes de intervenir en vivo se requiere un piloto A/B con eventos truncados previos al *checkout*."
        )


# ==============================================================================
# TAB 2: INTERPRETABILIDAD Y AUDITORÍA IA (ETAPAS 6 Y 8)
# ==============================================================================
with tab2:
    st.subheader("¿Qué variables explican el modelo y qué corrigió la auditoría con IA?")
    col_i1, col_i2 = st.columns(2)

    with col_i1:
        df_perm = pd.DataFrame(meta["permutation_importance_top10"]).sort_values("Caída media en F1", ascending=True)
        fig_perm = go.Figure(
            go.Bar(
                x=df_perm["Caída media en F1"],
                y=df_perm["Variable de entrada"],
                orientation="h",
                marker_color="#4C72B0",
                error_x=dict(type="data", array=df_perm["Desv. Estándar"]),
                hovertemplate="Variable: %{y}<br>Caída media F1: %{x:.4f}<extra></extra>",
            )
        )
        fig_perm.update_layout(
            title="Top 10 Importancia por Permutación en X_test (Caída en F1)",
            xaxis_title="Disminución media en F1-score al permutar la variable",
            yaxis_title="Variable original de entrada",
            height=410,
            margin=dict(l=20, r=20, t=55, b=40),
        )
        st.plotly_chart(fig_perm, use_container_width=True)
        st.caption(
            "Fuente: `Cuaderno 1, celda 19`. `PageValues` (`-0,4417`) y `Month` (`-0,0251`) dominan la capacidad discriminante. "
            "Las 4 variables derivadas (`Total_Pages`, `Avg_Product_Time`, `Product_Page_Ratio`, `Has_PageValue`) se recalculan dentro del `Pipeline`."
        )

    with col_i2:
        cal_info = meta["calibration_audit"]
        df_cal = pd.DataFrame(cal_info["by_bin"])
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=df_cal["Tramo_Score_RF"],
                y=df_cal["Conversion_Real"] * 100,
                mode="lines+markers",
                name="Conversión real observada (%)",
                line=dict(color="#2E7D32", width=3),
                marker=dict(size=9),
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=df_cal["Tramo_Score_RF"],
                y=df_cal["Score_Balanceado_Medio"] * 100,
                mode="lines+markers",
                name=f"Score RF balanced (Brier={cal_info['brier_balanced']:.4f})",
                line=dict(color="#C44E52", width=2.3, dash="dash"),
                marker=dict(size=8, symbol="square"),
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=df_cal["Tramo_Score_RF"],
                y=df_cal["Prob_Calibrada_Media"] * 100,
                mode="lines+markers",
                name=f"Prob. calibrada isotónica (Brier={cal_info['brier_isotonic']:.4f})",
                line=dict(color="#4C72B0", width=2.5),
                marker=dict(size=8, symbol="triangle-up"),
            )
        )
        fig_cal.update_layout(
            title="Corrección de Calibración (Etapa 8): Score Balanceado vs. Real",
            xaxis_title="Tramo de puntaje RF en X_test",
            yaxis_title="Probabilidad / Conversión (%)",
            yaxis=dict(range=[0, 100]),
            height=410,
            legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
            margin=dict(l=20, r=20, t=55, b=70),
        )
        st.plotly_chart(fig_cal, use_container_width=True)
        st.caption(
            f"Fuente: `Cuaderno 1, celda 21`. Al entrenar con `class_weight='balanced'`, el puntaje medio (`{cal_info['mean_score_balanced']*100:.2f} %`) "
            f"sobreestima la tasa real (`{cal_info['mean_real_rate']*100:.2f} %`). La calibración isotónica en `X_train` corrige la media a `{cal_info['mean_prob_isotonic']*100:.2f} %` "
            f"y reduce el Brier Score en `-15,2 %`."
        )

    st.markdown("#### Auditoría de Puntos Ciegos por Subgrupo en `X_test` (`Cuaderno 1, celda 21`)")
    df_sub_tab = pd.DataFrame(meta["subgroup_audit"])
    st.dataframe(df_sub_tab, use_container_width=True, hide_index=True)


# ==============================================================================
# TAB 3: INGRESO DE NUEVO REGISTRO (FORMULARIO + CSV) Y MANEJO DE ERRORES
# ==============================================================================
with tab3:
    st.subheader("Predicción para Nuevas Sesiones (Formulario Individual o Archivo CSV)")
    st.markdown(
        f"El registro pasa exactamente por el mismo `Pipeline` entrenado (`add_engineered_features` → `log1p + StandardScaler` → `OneHotEncoder` → `Random Forest`), "
        f"aplicando el umbral activo de la barra lateral (**`{threshold:.2f}`**) y entregando además la **probabilidad calibrada isotónica**."
    )

    modo_ingreso = st.radio(
        "Selecciona el método de ingreso:",
        options=["Formulario individual", "Carga de archivo CSV"],
        horizontal=True,
    )

    if modo_ingreso == "Formulario individual":
        st.markdown("**Cargar casos de prueba rápida (incluye caso inválido para verificar manejo de errores 9.4):**")
        b1, b2, b3 = st.columns(3)
        b1.button("✅ Sesión alta intención", on_click=apply_form_preset, args=("alta_intencion",), use_container_width=True)
        b2.button("🔎 Sesión exploratoria (PageValues=0)", on_click=apply_form_preset, args=("exploratoria_pv0",), use_container_width=True)
        b3.button("⚠️ Caso con datos inválidos (Prueba 9.4)", on_click=apply_form_preset, args=("invalida",), use_container_width=True)

        with st.form("form_nuevo_registro"):
            st.markdown("##### 1. Actividad de navegación en la sesión")
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                v_admin = st.text_input("Administrative (páginas, entero ≥ 0)", key="in_Administrative")
                v_admin_d = st.text_input("Administrative_Duration (segundos ≥ 0)", key="in_Administrative_Duration")
            with fc2:
                v_info = st.text_input("Informational (páginas, entero ≥ 0)", key="in_Informational")
                v_info_d = st.text_input("Informational_Duration (segundos ≥ 0)", key="in_Informational_Duration")
            with fc3:
                v_prod = st.text_input("ProductRelated (páginas, entero ≥ 0)", key="in_ProductRelated")
                v_prod_d = st.text_input("ProductRelated_Duration (segundos ≥ 0)", key="in_ProductRelated_Duration")

            st.markdown("##### 2. Métricas Google Analytics y calendario")
            gc1, gc2, gc3, gc4 = st.columns(4)
            with gc1:
                v_bounce = st.text_input("BounceRates (0.00 a 0.20)", key="in_BounceRates")
            with gc2:
                v_exit = st.text_input("ExitRates (0.00 a 0.20)", key="in_ExitRates")
            with gc3:
                v_pv = st.text_input("PageValues (valor ≥ 0)", key="in_PageValues")
            with gc4:
                v_sd = st.text_input("SpecialDay (0.0 a 1.0)", key="in_SpecialDay")

            st.markdown("##### 3. Contexto técnico y perfil del visitante")
            hc1, hc2, hc3, hc4 = st.columns(4)
            with hc1:
                v_month = st.selectbox("Month (mes)", options=VALID_MONTHS, key="in_Month")
                v_vis = st.selectbox("VisitorType", options=VALID_VISITOR_TYPES, key="in_VisitorType")
            with hc2:
                v_os = st.text_input("OperatingSystems (código 1–8)", key="in_OperatingSystems")
                v_br = st.text_input("Browser (código 1–13)", key="in_Browser")
            with hc3:
                v_reg = st.text_input("Region (código 1–9)", key="in_Region")
                v_traf = st.text_input("TrafficType (código 1–20)", key="in_TrafficType")
            with hc4:
                v_wk = st.checkbox("Weekend (¿Fin de semana?)", key="in_Weekend")

            submitted = st.form_submit_button("🔮 Evaluar sesión", type="primary", use_container_width=True)

        if submitted:
            raw_record = {
                "Administrative": v_admin,
                "Administrative_Duration": v_admin_d,
                "Informational": v_info,
                "Informational_Duration": v_info_d,
                "ProductRelated": v_prod,
                "ProductRelated_Duration": v_prod_d,
                "BounceRates": v_bounce,
                "ExitRates": v_exit,
                "PageValues": v_pv,
                "SpecialDay": v_sd,
                "Month": v_month,
                "OperatingSystems": v_os,
                "Browser": v_br,
                "Region": v_reg,
                "TrafficType": v_traf,
                "VisitorType": v_vis,
                "Weekend": v_wk,
            }
            clean_df, errors, warnings_list = validate_single_record(raw_record)

            if errors:
                st.error(
                    f"Se detectaron **{len(errors)} error(es)** en el registro ingresado. "
                    "Corrige los campos señalados abajo y vuelve a presionar **Evaluar sesión** (la aplicación sigue operativa):"
                )
                for err in errors:
                    st.markdown(f"- ❌ {err}")
            else:
                score_bal = float(rf_model.predict_proba(clean_df)[0, 1])
                prob_cal = float(cal_model.predict_proba(clean_df)[0, 1])
                pred_cls = int(score_bal >= threshold)

                r1, r2, r3 = st.columns(3)
                with r1:
                    if pred_cls == 1:
                        st.success("### ✅ Predicción: COMPRA (`Revenue = True`)")
                    else:
                        st.info("### ⏸️ Predicción: SIN COMPRA (`Revenue = False`)")
                with r2:
                    st.metric(
                        "Puntaje balanceado RF (decisión)",
                        f"{score_bal*100:.2f} %",
                        delta=f"Umbral activo: {threshold*100:.0f} %",
                        delta_color="off",
                    )
                with r3:
                    st.metric(
                        "Probabilidad calibrada real (isotónica)",
                        f"{prob_cal*100:.2f} %",
                        help=f"Probabilidad calibrada ajustada en X_train (Etapa 8, Brier={meta['calibration_audit']['brier_isotonic']:.4f}).",
                    )

                if pred_cls == 1:
                    st.markdown(
                        "**Acción sugerida para el Jefe de E-commerce / CRO:** Priorizar acompañamiento de cierre "
                        "(chat proactivo o recordatorio de beneficios de envío). Evitar descuentos agresivos si la probabilidad "
                        "calibrada ya es muy alta (> 70 %) para no canibalizar margen orgánico."
                    )
                else:
                    st.markdown(
                        "**Acción sugerida para el Jefe de E-commerce / CRO:** No asignar soporte en vivo ni incentivos "
                        "de alto costo; mantener experiencia estándar de navegación."
                    )

                for w_msg in warnings_list:
                    st.warning(f"⚠️ {w_msg}")

                # Mostrar las 4 variables derivadas calculadas automáticamente (3.4 + 9.3)
                fe_preview = add_engineered_features(clean_df)[FE_COLS].round(4)
                st.markdown("**Variables derivadas calculadas automáticamente por el `Pipeline` (`Requisito 3.4`):**")
                st.dataframe(fe_preview, use_container_width=True, hide_index=True)

    else:
        # Modo B: Carga masiva de CSV
        sample_valid_csv = df_test[REQUIRED_COLUMNS].head(5).to_csv(index=False).encode("utf-8")
        df_bad = df_test[REQUIRED_COLUMNS].head(3).copy()
        df_bad.loc[0, "BounceRates"] = 0.45
        df_bad.loc[1, "Month"] = "Jan"
        df_bad.loc[2, "PageValues"] = np.nan
        sample_invalid_csv = df_bad.to_csv(index=False).encode("utf-8")

        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ Descargar plantilla CSV válida (5 sesiones)",
            data=sample_valid_csv,
            file_name="plantilla_valida_sesiones.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d2.download_button(
            "⬇️ Descargar CSV con errores (para probar 9.4)",
            data=sample_invalid_csv,
            file_name="plantilla_con_errores.csv",
            mime="text/csv",
            use_container_width=True,
        )

        uploaded = st.file_uploader(
            "Sube un archivo `.csv` con las 17 columnas de entrada (sin columna `Revenue`):",
            type=["csv"],
        )

        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(
                    f"No fue posible leer el archivo CSV (verifica codificación UTF-8 y separador coma `,`). Detalle: {exc}"
                )
                df_up = None

            if df_up is not None:
                clean_batch, batch_errors, batch_warnings = validate_csv_dataframe(df_up)
                if batch_errors:
                    st.error(
                        "El archivo CSV contiene datos inválidos o incompletos. Corrige las observaciones indicadas y vuelve a subirlo:"
                    )
                    for err in batch_errors:
                        st.markdown(f"- ❌ {err}")
                else:
                    scores_b = rf_model.predict_proba(clean_batch)[:, 1]
                    probs_b = cal_model.predict_proba(clean_batch)[:, 1]
                    preds_b = (scores_b >= threshold).astype(int)

                    df_out = clean_batch.copy()
                    df_out["Clase_Predicha"] = np.where(preds_b == 1, "Compra (True)", "Sin compra (False)")
                    df_out["Score_Balanceado_RF"] = np.round(scores_b, 4)
                    df_out["Prob_Calibrada_Real"] = np.round(probs_b, 4)

                    n_buy = int(preds_b.sum())
                    st.success(
                        f"Se procesaron **{len(df_out):,} sesiones válidas** con umbral `{threshold:.2f}`: "
                        f"**{n_buy:,}** priorizadas como `Compra` (`{n_buy/len(df_out)*100:.1f} %`) y "
                        f"**{len(df_out)-n_buy:,}** como `Sin compra`."
                    )
                    for w_msg in batch_warnings:
                        st.warning(f"⚠️ {w_msg}")

                    fig_b = px.histogram(
                        df_out,
                        x="Prob_Calibrada_Real",
                        color="Clase_Predicha",
                        nbins=15,
                        title="Distribución de Probabilidad Calibrada en el Lote CSV Cargado",
                        labels={"Prob_Calibrada_Real": "Probabilidad calibrada real", "count": "Sesiones"},
                        color_discrete_map={"Compra (True)": "#DD8452", "Sin compra (False)": "#4C72B0"},
                    )
                    fig_b.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=35))
                    st.plotly_chart(fig_b, use_container_width=True)

                    st.dataframe(
                        df_out[["Month", "VisitorType", "PageValues", "ProductRelated", "Clase_Predicha", "Score_Balanceado_RF", "Prob_Calibrada_Real"]],
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.download_button(
                        "⬇️ Descargar resultados en CSV",
                        data=df_out.to_csv(index=False).encode("utf-8"),
                        file_name="predicciones_sesiones_grupo11.csv",
                        mime="text/csv",
                    )


# ==============================================================================
# TAB 4: FICHA METODOLÓGICA, TRAZABILIDAD Y LÍMITES
# ==============================================================================
with tab4:
    st.subheader("Trazabilidad CRISP-DM y Alcance Operativo")
    st.markdown(
        """
| Etapa CRISP-DM | Evidencia principal en `Cuaderno_1_Proyecto_Grupo11.ipynb` | Resumen verificable |
| :--- | :--- | :--- |
| **1. Problema** | Definido antes de modelar (`report/etapa1_comprension_problema.md`) | Usuario: Jefe de E-commerce / CRO. Criterio: `Recall (True) ≥ 0,70`. |
| **2. Datos** | `Celdas 1 a 8` | UCI ID `468` (`12.330` sesiones reales, no sintéticas, `0 %` faltantes). Muestra `80 %` estratificada (`SEED = 11`, `n = 9.864`). |
| **3. Preparación** | `Celdas 9 a 12` | `-83` duplicados exactos → split `70/30` (`6.846` / `2.935`, `0` compartidos). PCA `4` comp. (`82,09 %`) descartado (`-15,98 pp` F1). `4` variables IA en `Pipeline`. |
| **4. Modelado** | `Celdas 13 a 16` | CV `k = 5` solo en `X_train`. Líneas base + `3` familias (`GridSearchCV` en F1). Auditoría explícita de fuga (`4.6`). |
| **5–7. Evaluación y Uso** | `Celdas 17 a 20` | Random Forest elegido: `Recall = 0,7664`, `Precisión = 0,5969`, `F1 = 0,6711`, `PR-AUC = 0,7369`. Prioriza `20,03 %` tráfico capturando `76,64 %` compras. |
| **8. Revisión con IA** | `Celda 21` | Calibración isotónica (`Brier 0,0830 → 0,0704`), detección de punto ciego (`PageValues = 0`, `Recall = 15,4 %`) y sensibilidad sin `161` casi-duplicados. |

#### Próximo paso antes de producción (`Requisito 7.2`)
1. Recolectar **12 meses recientes completos** (incorporando **enero y abril** más costos de soporte y margen por orden).
2. Ejecutar un **experimento piloto A/B controlado** evaluando atributos truncados *antes del checkout* para medir la **conversión incremental neta (*uplift*)** y evitar subsidiar compras orgánicas.
"""
    )
