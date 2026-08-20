"""Results panel: summary table, bar chart, radar chart, CSV and PDF export."""
import io
from datetime import datetime

import pandas as pd
import streamlit as st

from ui.charts import build_comparison_chart, build_radar_chart


def _build_pdf(df_avg: pd.DataFrame, group_col: str, eval_method: str) -> bytes:
    """Generate a PDF evaluation report and return it as raw bytes."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "RAG Evaluation Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align="C")
    pdf.ln(6)

    # Configuration summary
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Configuration", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(50, 6, "Comparison dimension:", border=0)
    pdf.cell(0, 6, group_col, ln=True)
    pdf.cell(50, 6, "Evaluation method:", border=0)
    pdf.cell(0, 6, eval_method, ln=True)
    pdf.ln(4)

    # Results table
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Average Scores (0 - 10)", ln=True)

    groups = df_avg[group_col].unique().tolist()
    col_w = min(40, int(150 / (len(groups) + 1)))
    header_h = 7

    # Header row
    pdf.set_fill_color(60, 120, 200)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(50, header_h, "Criterion", border=1, fill=True)
    for g in groups:
        pdf.cell(col_w, header_h, str(g)[:18], border=1, fill=True)
    pdf.ln()

    # Data rows
    pdf.set_text_color(0, 0, 0)
    criteria = df_avg["Criterion"].astype(str).unique().tolist()
    for i, criterion in enumerate(criteria):
        fill = i % 2 == 0
        pdf.set_fill_color(240, 245, 255) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(50, 6, criterion, border=1, fill=fill)
        for g in groups:
            row = df_avg[(df_avg["Criterion"].astype(str) == criterion) & (df_avg[group_col] == g)]
            score = f"{row['Average Score'].values[0]:.2f}" if not row.empty else "N/A"
            pdf.cell(col_w, 6, score, border=1, fill=fill, align="C")
        pdf.ln()

    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0, 5,
        "Note: RAGAS scores are natively 0-1, scaled to 0-10 here. "
        "See the interactive bar chart and radar chart in the dashboard for a visual breakdown.",
    )

    return bytes(pdf.output())


def render_results(
    final_evaluations: list[dict],
    group_col: str,
    criterion_order: list[str],
    eval_method: str,
) -> None:
    """Render the complete results section: table, charts, and download buttons."""
    df_avg = pd.DataFrame(final_evaluations)
    df_avg["Criterion"] = pd.Categorical(df_avg["Criterion"], categories=criterion_order, ordered=True)
    df_avg = df_avg.sort_values(["Criterion", group_col]).reset_index(drop=True)

    # ---------- Summary table ----------
    st.subheader("Average Scores Summary")
    df_display = df_avg.copy()
    df_display["Criterion"] = df_display["Criterion"].astype(str)
    df_display.loc[df_display.duplicated("Criterion"), "Criterion"] = ""
    st.dataframe(df_display.set_index("Criterion"), use_container_width=True)

    # ---------- Charts ----------
    tab_bar, tab_radar = st.tabs(["Bar Chart", "Radar Chart"])
    with tab_bar:
        st.plotly_chart(build_comparison_chart(df_avg, group_col), use_container_width=True)
    with tab_radar:
        if df_avg["Criterion"].nunique() >= 3:
            st.plotly_chart(build_radar_chart(df_avg, group_col), use_container_width=True)
        else:
            st.info("Radar chart needs at least 3 criteria — run with more evaluation metrics.")

    # ---------- Downloads ----------
    st.subheader("Export")
    col_csv, col_pdf = st.columns(2)

    with col_csv:
        csv_bytes = df_avg.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download CSV",
            csv_bytes,
            "evaluation_results.csv",
            "text/csv",
            use_container_width=True,
        )

    with col_pdf:
        pdf_bytes = _build_pdf(df_avg, group_col, eval_method)
        st.download_button(
            "⬇ Download PDF Report",
            pdf_bytes,
            "evaluation_report.pdf",
            "application/pdf",
            use_container_width=True,
        )
