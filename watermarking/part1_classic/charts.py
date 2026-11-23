"""Plotly charts for Part 1 (bar charts and the scorecard heatmap), saved as static PNGs.

Style: light surface, recessive grid, thin bars with rounded tops, text in ink colours (never the
series colour), blue as the first series and orange as the second (validated categorical order).
"""
from pathlib import Path

import plotly.graph_objects as go

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834"]                       # categorical slots 1 and 2
SEQUENTIAL = ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95"]   # one hue, light -> dark
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"


def _layout(fig, title, subtitle, width, height):
    fig.update_layout(
        title=dict(text=f"{title}<br><span style='font-size:13px;color:{INK2}'>{subtitle}</span>",
                   x=0, xanchor="left", xref="paper", font=dict(size=18, color=INK)),
        font=dict(family=FONT, size=13, color=INK2),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        width=width, height=height, margin=dict(l=70, r=30, t=95, b=60),
    )


def _save(fig, path: Path):
    fig.write_image(path, scale=2)
    print("wrote", path.name)


def survival_chart(results: dict, edits: list, guess_range: tuple, path: Path, title: str):
    """Bars: bit accuracy after each edit. One series per method (max two)."""
    lo, hi = guess_range
    fig = go.Figure()
    fig.add_hrect(y0=lo, y1=hi, fillcolor=GRID, opacity=0.55, line_width=0, layer="below")
    fig.add_annotation(x=1.01, xref="paper", y=(lo + hi) / 2, xanchor="left", align="left", showarrow=False,
                       text=f"random<br>guessing<br>{lo:.0f}–{hi:.0f}%:<br>message<br>lost",
                       font=dict(size=12, color=INK2))
    for i, (label, r) in enumerate(results.items()):
        values = [100 * r["accuracy"][e] for e in edits]
        text = [f"{v:.0f}%" for v in values]     # every bar labelled; there are no y-axis numbers
        fig.add_bar(x=edits, y=values, name=label, marker=dict(color=SERIES[i], cornerradius=4),
                    width=0.32 if len(results) == 1 else None,
                    text=text, textposition="outside", cliponaxis=False,
                    textfont=dict(size=12, color=INK2))
    grouped = len(results) > 1
    fig.update_layout(barmode="group", bargap=0.25 if grouped else 0.4, bargroupgap=0.2 if grouped else 0.08,
                      uniformtext=dict(minsize=12, mode="show"),
                      showlegend=len(results) > 1,
                      legend=dict(orientation="h", x=0, y=-0.22, xanchor="left", font=dict(color=INK)))
    fig.update_yaxes(range=[0, 110], showticklabels=False, showgrid=False,
                     zeroline=True, zerolinecolor=MUTED, title=None)
    fig.update_xaxes(showgrid=False, tickfont=dict(color=INK2))
    # Grouped charts get more width so the two labels over each pair of bars don't touch.
    _layout(fig, title, "Share of the 32 bits that came back right after each edit", 1200 if grouped else 960, 430)
    fig.update_layout(margin=dict(r=110))
    _save(fig, path)


def scorecard_heatmap(results: dict, edits: list, guess_range: tuple, path: Path):
    """Methods x edits grid of bit accuracy; the PSNR sits next to each method's name."""
    names = list(results)
    z = [[100 * results[n]["accuracy"][e] for e in edits] for n in names]
    text = [[f"{v:.0f}%" for v in row] for row in z]
    rows = [f"{n}  <span style='color:{MUTED}'>{results[n]['psnr']:.0f} dB</span>" for n in names]
    fig = go.Figure(go.Heatmap(
        z=z, x=edits, y=rows, colorscale=[[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)],
        zmin=0, zmax=100, xgap=2, ygap=2, showscale=True,
        colorbar=dict(orientation="h", x=0.5, xanchor="center", y=-0.2, yanchor="top", len=0.6, thickness=12,
                      tickvals=[0, 25, 50, 75, 100], ticktext=["0%", "25%", "50%", "75%", "100%"],
                      outlinewidth=0, tickfont=dict(color=INK2),
                      title=dict(text="bit accuracy", side="top", font=dict(color=INK2))),
    ))
    # Value in every cell (a heatmap reads as a table); white on dark cells, ink on light ones.
    for i, row in enumerate(z):
        for j, v in enumerate(row):
            fig.add_annotation(x=edits[j], y=rows[i], text=text[i][j], showarrow=False,
                               font=dict(size=13, color="white" if v >= 60 else INK))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=13, color=INK), ticksuffix="  ")
    fig.update_xaxes(side="bottom", tickfont=dict(color=INK2))
    _layout(fig, "Scorecard: which methods survive which edits",
            f"Bit accuracy per edit; {guess_range[0]:.0f}–{guess_range[1]:.0f}% is no better than random guessing. dB = PSNR: higher is harder to see",
            1000, 110 + 62 * len(names) + 170)
    fig.update_layout(margin=dict(l=20, r=20, t=95, b=140))
    _save(fig, path)
