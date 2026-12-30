"""HTML/CSS visualizers for mechanism pipelines, pathway chips, and badges."""

from __future__ import annotations

import html

from dtd.evidence.paths import Path_


def _truncate(text: str, limit: int = 28) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def confidence_label(top_percent_for_drug: float, score: float) -> tuple[str, str]:
    """Return (label, hex_color) summarising rank strength within the chosen drug."""
    if top_percent_for_drug <= 1.0 or score >= 0.85:
        return "High Confidence", "#22C55E"
    if top_percent_for_drug <= 5.0 or score >= 0.65:
        return "Moderate Confidence", "#F59E0B"
    return "Lower Confidence", "#94A3B8"


def _step_box(num: str, kind: str, label: str, border: str, bg: str, tag_color: str) -> str:
    full = html.escape(label, quote=True)
    short = html.escape(_truncate(label, 28))
    return (
        f'<div title="{full}" style="flex:1 1 0;min-width:0;background:{bg};'
        f'border:1.5px solid {border};border-radius:10px;padding:10px 8px;'
        f'display:flex;flex-direction:column;justify-content:center;gap:5px;">'
        f'<div style="font-size:9.5px;font-weight:700;letter-spacing:0.06em;'
        f'color:{tag_color};text-transform:uppercase;white-space:nowrap;">{num} &nbsp; {kind}</div>'
        f'<div style="font-size:11.5px;font-weight:600;color:#F8FAFC;line-height:1.25;'
        f'overflow-wrap:anywhere;">{short}</div>'
        f'</div>'
    )


def _arrow(label: str) -> str:
    lbl = html.escape(label)
    return (
        '<div style="display:flex;flex-direction:column;align-items:center;'
        'justify-content:center;min-width:44px;padding:0 2px;flex-shrink:0;">'
        f'<div style="font-size:9px;color:#94A3B8;margin-bottom:3px;white-space:nowrap;">{lbl}</div>'
        '<div style="display:flex;align-items:center;width:100%;">'
        '<div style="height:2px;flex:1;background:#475569;"></div>'
        '<div style="width:0;height:0;border-top:4px solid transparent;'
        'border-bottom:4px solid transparent;border-left:6px solid #64748B;"></div>'
        '</div>'
        '</div>'
    )


def mechanism_pipeline_html(
    path: Path_ | None,
    drug_name: str,
    disease_name: str,
) -> str:
    """Render the dark GRAPH-SUPPORTED MECHANISM pipeline card."""
    if path is None:
        d_esc = html.escape(drug_name)
        x_esc = html.escape(disease_name)
        return (
            '<div style="background:#0B101B;border:1px solid #1E293B;border-radius:12px;'
            'padding:16px 18px;font-family:system-ui,-apple-system,sans-serif;">'
            '<div style="font-size:10.5px;font-weight:700;letter-spacing:0.1em;'
            'color:#94A3B8;text-transform:uppercase;margin-bottom:10px;">'
            'GRAPH-SUPPORTED MECHANISM</div>'
            '<div style="color:#CBD5E1;font-size:13px;padding:14px 12px;'
            'background:#111827;border:1px dashed #334155;border-radius:8px;">'
            f'No direct gene or gene–pathway link connects <b>{d_esc}</b> and '
            f'<b>{x_esc}</b> in the local CTD graph.'
            '</div>'
            '</div>'
        )

    if path.kind == "direct":
        steps = [
            _step_box("01", "DRUG", path.names[0], "#2563EB", "rgba(37, 99, 235, 0.14)", "#60A5FA"),
            _arrow("interacts with"),
            _step_box("02", "GENE", path.names[1], "#16A34A", "rgba(22, 163, 74, 0.14)", "#4ADE80"),
            _arrow("associated with"),
            _step_box("03", "DISEASE", path.names[2], "#DC2626", "rgba(220, 38, 38, 0.14)", "#F87171"),
        ]
    else:
        steps = [
            _step_box("01", "DRUG", path.names[0], "#2563EB", "rgba(37, 99, 235, 0.14)", "#60A5FA"),
            _arrow("interacts with"),
            _step_box("02", "GENE", path.names[1], "#16A34A", "rgba(22, 163, 74, 0.14)", "#4ADE80"),
            _arrow("participates in"),
            _step_box("03", "PATHWAY", path.names[2], "#D97706", "rgba(217, 119, 6, 0.14)", "#FBBF24"),
            _arrow("associated with"),
            _step_box("04", "DISEASE", path.names[3], "#DC2626", "rgba(220, 38, 38, 0.14)", "#F87171"),
        ]

    return (
        '<div style="background:#0B101B;border:1px solid #1E293B;border-radius:12px;'
        'padding:14px 16px;font-family:system-ui,-apple-system,sans-serif;">'
        '<div style="font-size:10.5px;font-weight:700;letter-spacing:0.1em;'
        'color:#94A3B8;text-transform:uppercase;margin-bottom:12px;">'
        'GRAPH-SUPPORTED MECHANISM</div>'
        '<div style="display:flex;align-items:stretch;gap:4px;overflow-x:auto;padding-bottom:4px;">'
        + "".join(steps)
        + '</div>'
        '<div style="font-size:11px;color:#64748B;margin-top:10px;">'
        'Directional links show the selected graph path; they indicate association, not causality.'
        '</div>'
        '</div>'
    )


def supporting_pathways_html(pathways: list[str]) -> str:
    """Render green-tinted pill chips for supporting biological pathways."""
    if not pathways:
        return (
            '<div style="font-size:12.5px;color:#94A3B8;font-style:italic;">'
            'No shared gene–pathway routes in this graph snapshot.</div>'
        )
    chips = []
    for pw in pathways:
        esc = html.escape(pw)
        chips.append(
            '<span style="display:inline-block;background:rgba(16, 185, 129, 0.13);'
            'border:1px solid rgba(52, 211, 153, 0.25);color:#6EE7B7;'
            'font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;'
            f'padding:4px 10px;border-radius:6px;margin:0 6px 6px 0;">{esc}</span>'
        )
    return '<div style="display:flex;flex-wrap:wrap;align-items:center;">' + "".join(chips) + "</div>"
