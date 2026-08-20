"""Chart builders: grouped bar chart and radar/spider chart."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_comparison_chart(df_avg: pd.DataFrame, group_col: str) -> go.Figure:
    """Grouped bar chart — one bar group per criterion, one bar per config value."""
    fig = go.Figure()
    palette = px.colors.qualitative.Set2
    groups = df_avg[group_col].unique()

    for idx, group in enumerate(groups):
        gdf = df_avg[df_avg[group_col] == group]
        fig.add_trace(go.Bar(
            name=str(group),
            x=gdf["Criterion"],
            y=gdf["Average Score"],
            marker_color=palette[idx % len(palette)],
            text=gdf["Average Score"].round(2),
            textposition="outside",
        ))

    fig.update_layout(
        title=f"Average Scores by Criterion and {group_col}",
        xaxis_title="Criterion",
        yaxis_title="Average Score (0 - 10)",
        yaxis_range=[0, 11],
        barmode="group",
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
        height=480,
        margin=dict(t=60, b=80),
    )
    fig.update_xaxes(tickangle=35)
    return fig


def build_radar_chart(df_avg: pd.DataFrame, group_col: str) -> go.Figure:
    """Radar / spider chart — one polygon per config value, axes = criteria."""
    fig = go.Figure()
    palette = px.colors.qualitative.Set2
    groups = df_avg[group_col].unique()
    criteria = df_avg["Criterion"].astype(str).unique().tolist()

    for idx, group in enumerate(groups):
        gdf = df_avg[df_avg[group_col] == group].copy()
        gdf["Criterion"] = gdf["Criterion"].astype(str)
        gdf = gdf.set_index("Criterion").reindex(criteria).reset_index()

        r = gdf["Average Score"].fillna(0).tolist()
        theta = gdf["Criterion"].tolist()
        # Close the polygon
        r     = r + [r[0]]
        theta = theta + [theta[0]]

        fig.add_trace(go.Scatterpolar(
            r=r,
            theta=theta,
            fill="toself",
            name=str(group),
            line_color=palette[idx % len(palette)],
            opacity=0.75,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        title=f"Score Profile by {group_col}",
        height=480,
        legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.02),
    )
    return fig
