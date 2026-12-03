"""Report rendering and export evidence helpers, extracted from pipeline.py.

These functions are responsible for producing the human-facing artifacts of a
pipeline run: the Markdown dataset card, the HTML report, and the example
galleries (kept / review / removed / duplicate pairs). They have no write
access to FiftyOne state, so they can be imported without triggering the
pipeline's FiftyOne imports.

The only pipeline-internal dependencies are ``slugify`` and
``format_report_value`` (re-exported below for backwards compatibility with
code that imported them from ``pipeline``).
"""

from __future__ import annotations

import base64
import html
import json
import shutil
from pathlib import Path
from typing import Any

from agrivision_khaos.canonical import format_report_value, slugify

__all__ = [
    "render_example_card",
    "render_reason_sections",
    "render_duplicate_sections",
    "render_count_table",
    "render_contamination_matrix",
    "render_ontology_harmonization_section",
    "write_reports",
    "write_dataset_card",
    "get_base64_image",
    "write_json",
    "copy_example_gallery",
    "copy_examples_by_reason",
    "copy_duplicate_pair_gallery",
    "format_report_value",
    "slugify",
]

def render_example_card(example: dict[str, object], caption: str | None = None) -> str:
    import os
    b64 = get_base64_image(str(example["filepath"]))
    if not b64:
        return ""

    source = str(example.get('source_dataset', ''))
    if len(source) > 15:
        source = source[:15] + "..."

    filename = os.path.basename(str(example["filepath"]))
    if len(filename) > 15:
        filename = filename[:15] + "..."

    label = str(example.get('label', ''))
    base_file = os.path.basename(str(example.get('filepath', '')))

    subtitle = f"<strong>{html.escape(source)}</strong> | {html.escape(label)}<br><small title='{html.escape(base_file)}'>File: {html.escape(filename)}</small>"

    details = [
        f"fase {format_report_value(example.get('phase'))}",
        f"conf {format_report_value(example.get('confidence'))}",
    ]
    metrics = (
        f"blur {format_report_value(example.get('blur_variance'))}",
        f"res {format_report_value(example.get('width'))}x{format_report_value(example.get('height'))}",
        f"low_res {format_report_value(example.get('low_resolution'))}",
        f"wm {format_report_value(example.get('has_watermark'))}",
        f"smear {format_report_value(example.get('has_smearing'))}",
    )
    metric_badges = "".join(f'<span class="badge">{html.escape(m)}</span> ' for m in metrics if m and not m.endswith('None'))

    return (
        '<article class="example">'
        f'<img src="data:image/jpeg;base64,{b64}" alt="">'
        f"<span>{subtitle}</span>"
        f"<small>{html.escape(' | '.join(details))}</small>"
        f"<div style='margin-top: 6px;'>{metric_badges}</div>"
        "</article>"
    )

def render_reason_sections(title: str, sections: list[dict[str, object]], empty_message: str) -> str:
    if not sections:
        return f"<h2>{html.escape(title)}</h2><p>{html.escape(empty_message)}</p>"
    cards = []
    for section in sections:
        reason = str(section.get("reason", "unknown"))
        examples = section.get("examples", [])
        rendered_examples = "".join(render_example_card(example, caption=reason) for example in examples)
        cards.append(
            "<details open class=\"reason-group\">"
            f"<summary><strong>{html.escape(reason)}</strong> · {section.get('count', 0)} muestras</summary>"
            f"<div class=\"grid\">{rendered_examples}</div>"
            "</details>"
        )
    return f"<h2>{html.escape(title)}</h2>{''.join(cards)}"

def render_duplicate_sections(title: str, sections: list[dict[str, object]]) -> str:
    if not sections:
        return f"<h2>{html.escape(title)}</h2><p>No hay pares de ejemplo.</p>"
    blocks = []
    for section in sections:
        pair_cards = []
        for pair in section.get("pairs", []):
            kept = pair.get("kept", {})
            removed = pair.get("removed", {})
            evidence = pair.get("evidence", {})
            kept_b64 = get_base64_image(str(kept.get("filepath", "")))
            removed_b64 = get_base64_image(str(removed.get("filepath", "")),
                                          transform=str(evidence.get("transform", "r0")),
                                          affine=evidence.get("affine"),
                                          reference=str(kept.get("filepath", "")))
            if not kept_b64 or not removed_b64:
                continue
            import os
            kept_filename = os.path.basename(str(kept.get("filepath", "")))
            removed_filename = os.path.basename(str(removed.get("filepath", "")))

            kept_metrics = f"<span class='badge'>blur {format_report_value(kept.get('blur_variance'))}</span> <span class='badge'>res {format_report_value(kept.get('width'))}x{format_report_value(kept.get('height'))}</span>"
            status_names = {"kept": "Conservada", "removed": "Descartada", "review": "En revisión"}
            kept_state = status_names.get(str(kept.get("status", "")), "Representante")
            removed_state = status_names.get(str(removed.get("status", "")), "Candidata")
            full_candidate = ""
            if evidence.get("affine"):
                raw_b64 = get_base64_image(str(removed.get("filepath", "")))
                full_candidate = (
                    '<details><summary>Ver candidata completa sin alinear</summary>'
                    f'<img src="data:image/jpeg;base64,{raw_b64}" alt="Candidata completa" style="width:100%;object-fit:contain"></details>'
                )
            comparison_note = html.escape(
                f"Alineación: {'afín estimada' if evidence.get('affine') else evidence.get('transform', 'sin verificar')} · "
                f"Evidencia: {evidence.get('level', 'candidate')} · "
                f"Cobertura: {format_report_value(evidence.get('coverage'))}"
            )
            removed_metrics = f"<span class='badge'>blur {format_report_value(removed.get('blur_variance'))}</span> <span class='badge'>res {format_report_value(removed.get('width'))}x{format_report_value(removed.get('height'))}</span>"
            pair_cards.append(
                '<div class="example-pair" style="display:flex;gap:12px;border:1px solid #e2e8f0;border-radius:12px;padding:12px;background:#ffffff;box-shadow: 0 1px 2px 0 rgb(0 0 0 / 0.05);">'
                f'<div style="flex:1;overflow:hidden;"><img src="data:image/jpeg;base64,{kept_b64}" alt="" style="width:100%;aspect-ratio:1/1;object-fit:contain;border-radius:8px;">'
                f'<span class="status-kept" style="display:block;margin-top:8px;font-size:14px;">{kept_state}</span>'
                f'<small style="display:block;color:#64748b;margin-top:2px;">{html.escape(str(kept.get("source_dataset", "")))} | {html.escape(str(kept.get("label", "")))}</small>'
                f'<code style="display:block;margin-top:6px;font-size:11px;word-break:break-all;line-height:1.3;background:#f1f5f9;color:#334155;border:1px solid #e2e8f0;padding:4px 6px;border-radius:6px;" title="{html.escape(kept_filename)}">{html.escape(kept_filename)}</code>'
                f'<div style="margin-top:6px;">{kept_metrics}</div></div>'
                f'<div style="flex:1;overflow:hidden;"><img src="data:image/jpeg;base64,{removed_b64}" alt="" style="width:100%;aspect-ratio:1/1;object-fit:contain;border-radius:8px;">'
                f'<span class="status-removed" style="display:block;margin-top:8px;font-size:14px;">{removed_state}</span>'
                f'<small style="display:block;color:#64748b;margin-top:2px;">{html.escape(str(removed.get("source_dataset", "")))} | {html.escape(str(removed.get("label", "")))}</small>'
                f'<code style="display:block;margin-top:6px;font-size:11px;word-break:break-all;line-height:1.3;background:#f1f5f9;color:#334155;border:1px solid #e2e8f0;padding:4px 6px;border-radius:6px;" title="{html.escape(removed_filename)}">{html.escape(removed_filename)}</code>'
                f'<div style="margin-top:6px;">{removed_metrics}</div><small>{comparison_note}</small>{full_candidate}</div>'
                "</div>"
            )
        blocks.append(
            "<details open class=\"reason-group\">"
            f"<summary><strong>{html.escape(str(section.get('phase', 'duplicates')))}</strong> · {section.get('removed', 0)} descartadas, {section.get('review', 0)} en revisión</summary>"
            f"<div class=\"grid-pairs\" style=\"display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:14px;\">{''.join(pair_cards)}</div>"
            "</details>"
        )
    return f"<h2>{html.escape(title)}</h2>{''.join(blocks)}"

def render_count_table(title: str, rows: dict[str, dict[str, int]], show_drop_rates: bool = False) -> str:
    body = []
    for name, counts in rows.items():
        total = sum(counts.values())
        kept = counts.get('kept', 0)
        review = counts.get('review', 0)
        removed_q = counts.get('removed_quality', counts.get('removed', 0))
        removed_d = counts.get('removed_duplicates', 0)
        total_removed = removed_q + removed_d

        row_html = (
            "<tr>"
            f"<td>{html.escape(name)}</td>"
            f"<td class='number-cell'>{total}</td>"
            f"<td class='number-cell'>{kept}</td>"
            f"<td class='number-cell'>{review}</td>"
            f"<td class='number-cell removed-col'>{total_removed}</td>"
        )

        if show_drop_rates:
            pct_q = (removed_q / total * 100) if total > 0 else 0.0
            pct_d = (removed_d / total * 100) if total > 0 else 0.0
            q_color = "#991b1b" if pct_q > 30 else "#475569"
            q_weight = "bold" if pct_q > 30 else "normal"

            row_html += (
                f"<td class='number-cell' style='color:{q_color}; font-weight:{q_weight};'>{pct_q:.1f}%</td>"
                f"<td class='number-cell' style='color:#64748b;'>{pct_d:.1f}%</td>"
            )

        row_html += "</tr>"
        body.append(row_html)

    header = (
        "<table><thead><tr><th>Grupo</th><th class='number-cell'>Total</th><th class='number-cell'>Kept</th>"
        "<th class='number-cell'>Review</th><th class='number-cell removed-col'>Removed</th>"
    )
    if show_drop_rates:
        header += "<th class='number-cell'>% Descarte (Calidad)</th><th class='number-cell'>% Descarte (Duplicados)</th>"
    header += "</tr></thead><tbody>"

    return (
        f"<h2>{html.escape(title)}</h2>"
        + header
        + "".join(body)
        + "</tbody></table>"
    )

def render_contamination_matrix(cross_contamination: list[dict[str, object]]) -> str:
    if not cross_contamination:
        return ""

    items = []
    for entry in cross_contamination:
        ds = entry.get("datasets", [])
        if len(ds) == 2:
            items.append(
                f"<li style='margin-bottom: 8px;'>"
                f"<strong>{html.escape(ds[0])}</strong> &harr; <strong>{html.escape(ds[1])}</strong> : "
                f"<span style='color: #ef4444; font-weight: bold;'>{entry.get('count')}</span> imágenes idénticas compartidas"
                f"</li>"
            )

    if not items:
        return ""

    return (
        "<div style='max-width: 1280px; margin: 0 auto 32px; background: #ffffff; padding: 24px; border-radius: 12px; border: 1px solid #e2e8f0; box-shadow: 0 1px 3px 0 rgb(0 0 0 / 0.1);'>"
        "<h3 style='margin-top: 0; color: #0f172a;'>Fuga de Datos / Contaminación Cruzada</h3>"
        "<p style='color: #64748b; font-size: 0.9em; margin-bottom: 16px;'>"
        "Esta lista muestra pares de datasets que contienen imágenes idénticas. "
        "<strong>Atención:</strong> Si vas a particionar la red neuronal por dataset, evita cruzar estos datasets entre *train* y *test* para no inflar las métricas de evaluación."
        "</p>"
        "<ul style='list-style-type: none; padding-left: 0; margin: 0; font-size: 0.95em; color: #334155;'>"
        + "".join(items) +
        "</ul>"
        "</div>"
    )

def render_ontology_harmonization_section(label_mapping: dict[str, Any]) -> str:
    if not label_mapping:
        return ""

    typos = label_mapping.get("typos_and_similar", [])
    matrix = label_mapping.get("dataset_matrix", [])
    yaml_text = label_mapping.get("proposed_yaml", "")
    applied = label_mapping.get("applied", {})

    total_raw = sum(len(m.get("original_labels", [])) for m in matrix) if matrix else len(applied)
    total_canonical = len(matrix) if matrix else len(set(applied.values()))
    cross_dataset_typos = [t for t in typos if t.get("cross_dataset") or t.get("recommended_merge")]

    alerts_html = ""
    if cross_dataset_typos:
        rows = []
        for t in cross_dataset_typos[:25]:
            left_ds = ", ".join(t.get("left_datasets", [])) or "desconocido"
            right_ds = ", ".join(t.get("right_datasets", [])) or "desconocido"
            sim = int(t.get("similarity", 0) * 100)
            badge_color = "#dc2626" if sim >= 85 else "#d97706"
            badge_bg = "#fef2f2" if sim >= 85 else "#fffbeb"
            canon = t.get("suggested_canonical") or "-"

            rows.append(
                "<tr>"
                f"<td><strong>{html.escape(str(t['left']))}</strong><br><small style='color:#64748b;'>{html.escape(str(left_ds))} ({t.get('left_count', 0)} imgs)</small></td>"
                f"<td><strong>{html.escape(str(t['right']))}</strong><br><small style='color:#64748b;'>{html.escape(str(right_ds))} ({t.get('right_count', 0)} imgs)</small></td>"
                f"<td><span class='badge' style='background:{badge_bg};color:{badge_color};border-color:{badge_color};font-weight:700;'>{sim}% Similitud</span><br><small style='color:#475569;'>{html.escape(str(t.get('diagnosis', '')))}</small></td>"
                f"<td><code style='font-weight:700;color:#0369a1;background:#e0f2fe;'>{html.escape(str(canon))}</code></td>"
                "</tr>"
            )
        alerts_html = (
            "<div style='margin-top: 24px;'>"
            "<h4 style='margin: 0 0 10px; color: #0f172a; display: flex; align-items: center; gap: 8px;'>"
            "Posible unificación de etiquetas"
            "</h4>"
            "<p style='color: #64748b; font-size: 0.9em; margin-bottom: 12px;'>"
            "Los datasets combinados utilizan nombres ligeramente distintos para la misma afección o fruto. "
            "Revisa las sugerencias de unificación a continuación:</p>"
            "<table><thead><tr>"
            "<th>Etiqueta A (Dataset)</th><th>Etiqueta B (Dataset)</th><th>Diagnóstico</th><th>Fusión Recomendada</th>"
            "</tr></thead><tbody>"
            + "".join(rows) +
            "</tbody></table></div>"
        )

    matrix_html = ""
    if matrix:
        matrix_rows = []
        for m in matrix:
            ds_badges = " ".join(
                f"<span class='badge' style='background:#f8fafc;border:1px solid #cbd5e1;color:#334155;'><strong>{html.escape(str(ds))}:</strong> {cnt}</span>"
                for ds, cnt in m.get("datasets", {}).items()
            )
            orig_labels = ", ".join(
                f"<code>{html.escape(str(label))}</code>"
                for label in m.get("original_labels", [])
            )
            matrix_rows.append(
                "<tr>"
                f"<td><strong style='color:#0f172a;'>{html.escape(str(m['canonical']))}</strong></td>"
                f"<td class='number-cell' style='font-weight:700;'>{m['total']:,}</td>"
                f"<td>{ds_badges}</td>"
                f"<td>{orig_labels}</td>"
                "</tr>"
            )

        matrix_html = (
            "<div style='margin-top: 28px;'>"
            "<h4 style='margin: 0 0 10px; color: #0f172a;'>Distribución de Clases Canónicas por Dataset de Origen</h4>"
            "<p style='color: #64748b; font-size: 0.9em; margin-bottom: 12px;'>"
            "Muestra qué datasets crudos aportan imágenes a cada categoría unificada:</p>"
            "<table><thead><tr>"
            "<th>Clase Canónica</th><th class='number-cell'>Total Imágenes</th><th>Datasets de Origen (Muestras)</th><th>Etiquetas Crudas Incluidas</th>"
            "</tr></thead><tbody>"
            + "".join(matrix_rows) +
            "</tbody></table></div>"
        )

    yaml_html = ""
    if yaml_text:
        yaml_html = (
            "<details style='margin-top: 24px; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; background: #ffffff;'>"
            "<summary style='cursor: pointer; font-weight: 600; color: #0369a1;'>Ver / Copiar archivo de ontología sugerido (<code>proposed_ontology.yaml</code>)</summary>"
            "<p style='color: #64748b; font-size: 0.9em; margin: 12px 0 8px;'>"
            "Puedes guardar este contenido en un archivo (ej. <code>configs/ontology.yaml</code>) y pasarlo al pipeline con <code>ONTOLOGY=configs/ontology.yaml</code> para forzar la estandarización exacta de clases."
            "</p>"
            f"<pre style='background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; overflow-x: auto; font-size: 0.85em; color: #1e293b; max-height: 400px;'><code>{html.escape(yaml_text)}</code></pre>"
            "</details>"
        )

    return (
        "<div style='max-width: 1280px; margin: 0 auto 32px; background: #ffffff; padding: 24px; border-radius: 12px; border: 1px solid #e2e8f0; box-shadow: 0 1px 3px 0 rgb(0 0 0 / 0.05);'>"
        "<h3 style='margin-top: 0; color: #0f172a; display: flex; align-items: center; gap: 8px;'>"
        "Armonización de Etiquetas y Ontología Multi-Dataset"
        "</h3>"
        "<p style='color: #64748b; font-size: 0.95em; margin-bottom: 20px; line-height: 1.5;'>"
        "Al integrar múltiples datasets agronómicos (YOLO, COCO, Classification), cada autor introduce sus propias convenciones o erratas tipográficas (como <em>Anthracnose</em> vs <em>Athracnose</em>). "
        "AgriVision Khaos analiza la coherencia inter-dataset para unificar clases y proponer una taxonomía limpia."
        "</p>"
        "<div class='stats' style='margin-top: 0; margin-bottom: 20px;'>"
        f"<div class='stat'><strong>{total_raw}</strong><span>Etiquetas Originales</span></div>"
        f"<div class='stat'><strong style='color: #0369a1;'>{total_canonical}</strong><span>Clases Canónicas</span></div>"
        f"<div class='stat'><strong style='color: #d97706;'>{len(cross_dataset_typos)}</strong><span>Alertas Inter-Dataset</span></div>"
        f"<div class='stat'><strong style='color: #10b981;'>{len(label_mapping.get('automatic', {}))}</strong><span>Agrupadas Automát.</span></div>"
        "</div>"
        + alerts_html
        + matrix_html
        + yaml_html +
        "</div>"
    )

def write_reports(
    report_dir: Path,
    dataset_name: str,
    run_id: str,
    summary: dict[str, Any],
    evidence: dict[str, object],
) -> None:
    write_json(report_dir / "summary.json", summary)
    write_dataset_card(report_dir / "DATASET_CARD.md", summary)
    copy_examples_by_reason(list(evidence.get("removed_by_reason", [])), report_dir / "discarded_examples")
    copy_examples_by_reason(list(evidence.get("review_by_reason", [])), report_dir / "review_examples")
    copy_duplicate_pair_gallery(list(evidence.get("duplicate_phases", [])), report_dir / "duplicate_examples")

    html_doc = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>Pipeline report - {html.escape(dataset_name)}</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    body {{ margin: 0; font-family: 'Inter', system-ui, sans-serif; color: #1e293b; background: #f8fafc; }}
    main {{ max-width: 1280px; margin: 40px auto; padding: 0 24px; }}
    .hero {{ background: #ffffff; color: #0f172a; padding: 36px; border-radius: 16px; margin-bottom: 32px; border: 1px solid #e2e8f0; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.05); }}
    .hero h1 {{ margin: 0 0 8px; font-size: 2.2em; letter-spacing: -0.02em; color: #0f172a; }}
    .hero p {{ margin: 0; color: #64748b; font-size: 1.05em; }}
    h2 {{ margin-top: 40px; padding-bottom: 12px; border-bottom: 1px solid #e2e8f0; color: #0f172a; font-weight: 600; letter-spacing: -0.01em; }}
    details.reason-group {{ margin: 16px 0; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; background: #ffffff; box-shadow: 0 1px 3px 0 rgb(0 0 0 / 0.05); transition: all 0.2s; }}
    details.reason-group:hover {{ box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.08); }}
    details.reason-group > summary {{ cursor: pointer; list-style: none; font-weight: 600; color: #334155; }}

    .stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-top: 24px; }}
    .stat {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px; }}
    .stat strong {{ display: block; font-size: 30px; font-weight: 700; color: #0f172a; }}
    .stat span {{ color: #64748b; font-size: 0.85em; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 4px; display: block; font-weight: 600; }}

    .progress-bar {{ display: flex; height: 10px; border-radius: 6px; overflow: hidden; margin-top: 24px; background: #e2e8f0; }}
    .progress-kept {{ background: #10b981; }}
    .progress-review {{ background: #f59e0b; }}
    .progress-removed {{ background: #ef4444; }}

    table {{ width: 100%; border-collapse: separate; border-spacing: 0; margin-top: 16px; background: white; border-radius: 12px; overflow: hidden; box-shadow: 0 1px 3px 0 rgb(0 0 0 / 0.05); border: 1px solid #e2e8f0; }}
    th, td {{ border-bottom: 1px solid #e2e8f0; padding: 12px 16px; text-align: left; }}
    th {{ background: #f8fafc; font-weight: 600; color: #475569; font-size: 0.85em; text-transform: uppercase; letter-spacing: 0.05em; }}
    tr:last-child td {{ border-bottom: none; }}

    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 16px; margin-top: 16px; }}
    .grid-pairs {{ display: flex; flex-wrap: wrap; gap: 16px; margin-top: 16px; }}
    .example {{ border: 1px solid #e2e8f0; border-radius: 12px; padding: 12px; background: #ffffff; box-shadow: 0 1px 2px 0 rgb(0 0 0 / 0.05); }}
    .example img {{ width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 8px; margin-bottom: 8px; }}
    .example span, .example small {{ display: block; color: #64748b; margin-top: 4px; }}
    .example strong {{ color: #0f172a; }}

    code {{ background: #f1f5f9; padding: 3px 6px; border-radius: 4px; font-family: monospace; color: #1e293b; font-size: 0.85em; border: 1px solid #e2e8f0; }}
    .status-kept {{ color: #10b981; font-weight: 600; }}
    .status-removed {{ color: #ef4444; font-weight: 600; }}
    .badge {{ background: #f1f5f9; color: #475569; padding: 2px 8px; border-radius: 12px; font-size: 0.75em; display: inline-block; margin-top: 4px; border: 1px solid #e2e8f0; font-weight: 600; }}
    .number-cell {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .removed-col {{ background-color: #fef2f2; color: #991b1b; font-weight: 600; }}
  </style>
</head>
<body>
<main>
  <div class="hero">
    <h1>AgriVision Khaos &middot; Reporte de Curación</h1>
    <p><strong>Dataset:</strong> {html.escape(dataset_name)} &nbsp;|&nbsp; <strong>Run:</strong> <code>{html.escape(run_id)}</code></p>

    <div class="progress-bar">
      <div class="progress-kept" style="width: {max(0, summary['counts']['kept'] / max(1, summary['counts']['initial']) * 100)}%" title="Conservadas"></div>
      <div class="progress-review" style="width: {max(0, summary['counts']['review'] / max(1, summary['counts']['initial']) * 100)}%" title="En Revisión"></div>
      <div class="progress-removed" style="width: {max(0, summary['counts']['removed'] / max(1, summary['counts']['initial']) * 100)}%" title="Eliminadas"></div>
    </div>

    <section class="stats">
      <div class="stat"><strong>{summary['counts']['initial']:,}</strong><span>Iniciales</span></div>
      <div class="stat"><strong style="color: #059669;">{summary['counts']['kept']:,}</strong><span>Exportadas</span></div>
      <div class="stat"><strong style="color: #d97706;">{summary['counts']['review']:,}</strong><span>En Revisión</span></div>
      <div class="stat"><strong style="color: #dc2626;">{summary['counts']['removed']:,}</strong><span>Descartadas</span></div>
    </section>

    <div style="margin-top: 24px; padding: 18px; background: #f8fafc; border-radius: 12px; border: 1px solid #e2e8f0;">
      <h3 style="margin: 0 0 12px; font-size: 1em; color: #0f172a;">Resumen de Fases</h3>
      <ul style="margin: 0; padding-left: 20px; color: #334155; font-size: 0.9em; line-height: 1.6;">
        {''.join(
            f"<li><strong>{html.escape(p['name'])}</strong>"
            f"{': ' + str(p['removed']) + ' descartadas | ' + str(p['review']) + ' en revisión | ' + str(p['kept']) + ' conservadas' if (p['removed'] > 0 or p['review'] > 0 or p['kept'] > 0) else ''}"
            f"<br><span style='color:#64748b;'>{'<br>'.join(html.escape(n) for n in p['notes'])}</span></li>"
            for p in summary["phases"]
        )}
      </ul>
    </div>
  </div>


  <div style="max-width: 1280px; margin: 0 auto 32px; background: #ffffff; padding: 24px; border-radius: 12px; border: 1px solid #e2e8f0; box-shadow: 0 1px 3px 0 rgb(0 0 0 / 0.05);">
    <h3 style="margin-top: 0; color: #0f172a;">Sugerencia de Balanceo (Class Weights)</h3>
    <p style="color: #64748b; font-size: 0.9em; margin-bottom: 16px;">Copia y pega este fragmento en tu código de entrenamiento para penalizar matemáticamente las clases mayoritarias y ayudar a la red a converger de forma equitativa.</p>
    <div style="background: #f8fafc; border: 1px solid #e2e8f0; padding: 16px; border-radius: 8px; overflow-x: auto;">
      <code style="color: #0f172a; background: transparent; border: none; font-size: 0.95em; padding: 0;">
class_weights = {{<br>
{''.join(f"    '{html.escape(cls)}': {weight},<br>" for cls, weight in summary.get('class_weights', {}).items())}
}}<br><br>
# PyTorch:<br>
# weights_tensor = torch.tensor([class_weights[c] for c in classes], dtype=torch.float32)<br>
# criterion = nn.CrossEntropyLoss(weight=weights_tensor)
      </code>
    </div>
  </div>

  {render_contamination_matrix(list(evidence.get('cross_contamination', [])))}

  {render_ontology_harmonization_section(summary.get('label_mapping', {}))}

  {render_count_table("Evolucion por dataset origen", summary["groups"]["by_source"], show_drop_rates=True)}
  {render_count_table("Evolucion por etiqueta", summary["groups"]["by_label"])}
  {render_reason_sections("Ejemplos descartados por razon", list(evidence.get('removed_by_reason', [])), "No hay ejemplos descartados.")}
  {render_duplicate_sections("Duplicados y mantenimiento del original", list(evidence.get('duplicate_phases', [])))}
  {render_reason_sections("Ejemplos en revision", list(evidence.get('review_by_reason', [])), "No hay ejemplos en revision.")}
</main>
</body>
</html>
"""
    (report_dir / "report.html").write_text(html_doc, encoding="utf-8")

def write_dataset_card(path: Path, summary: dict[str, Any]) -> None:
    """Writes a portable dataset card with provenance and known limitations."""
    counts = summary.get("counts", {})
    sources = summary.get("sources", [])
    unknown_licenses = [
        str(source.get("name", "unknown"))
        for source in sources
        if str(source.get("license", "unknown")).lower() == "unknown"
    ]
    source_rows = [
        "| Fuente | Versión | Licencia | Formato |",
        "|---|---:|---|---|",
    ]
    source_rows.extend(
        f"| {source.get('name', 'unknown')} | {source.get('version', 'unknown')} | "
        f"{source.get('license', 'unknown')} | {source.get('format', 'unknown')} |"
        for source in sources
    )
    limitations = [
        "Los umbrales de calidad son heurísticos y deben calibrarse para cada dominio de captura.",
        "Los casos en estado `review` no se incluyen en los exports de entrenamiento.",
        "La similitud visual no demuestra identidad biológica de plantas o lesiones.",
    ]
    if unknown_licenses:
        limitations.append(
            "No publicar hasta resolver licencias desconocidas: " + ", ".join(unknown_licenses) + "."
        )
    card = "\n".join(
        [
            f"# Dataset Card: {summary.get('dataset', 'unknown')}",
            "",
            f"- Run: `{summary.get('run_id', 'unknown')}`",
            f"- Generado: `{summary.get('created_at', 'unknown')}`",
            f"- Muestras iniciales: {counts.get('initial', 0)}",
            f"- Conservadas: {counts.get('kept', 0)}",
            f"- Revisión pendiente: {counts.get('review', 0)}",
            f"- Eliminadas: {counts.get('removed', 0)}",
            "",
            "## Fuentes",
            "",
            *source_rows,
            "",
            "## Limitaciones y uso responsable",
            "",
            *(f"- {limitation}" for limitation in limitations),
            "",
            "La configuración exacta está incluida en `curation_summary.json`.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(card, encoding="utf-8")

def get_base64_image(filepath: str, max_size: int = 220, transform: str = "r0",
                     affine=None, reference: str = "") -> str:
    try:
        import cv2
        import numpy as np

        from agrivision_khaos.augmentation import DescriptorCache, transforms
        if affine is not None and reference:
            cache = DescriptorCache()
            image = cache.describe(filepath).image()
            target = cache.describe(reference).image()
            matrix = np.asarray(affine, dtype=np.float64)
            if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
                return ""
            image = cv2.warpAffine(image, matrix, (target.shape[1], target.shape[0]))
        else:
            image = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
            if image is None:
                return ""
            image = next((variant for name, variant in transforms(image) if name == transform), image)
        if image.ndim == 3 and image.shape[2] == 4:
            alpha = image[:, :, 3:4].astype(np.float32) / 255
            yy, xx = np.indices(image.shape[:2])
            checker = (180 + ((xx // 8 + yy // 8) % 2) * 50)[:, :, None]
            image = (image[:, :, :3] * alpha + checker * (1-alpha)).astype(np.uint8)
        height, width = image.shape[:2]
        if max(height, width) > max_size:
            scale = max_size / max(height, width)
            image = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))))
        _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return base64.b64encode(buffer).decode("utf-8")
    except Exception:
        return ""

def copy_example_gallery(examples: list[dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, example in enumerate(examples, start=1):
        source = Path(str(example["filepath"]))
        if not source.exists():
            continue
        target = output_dir / f"{index:03d}_{slugify(str(example.get('reason', 'sample')))}{source.suffix.lower()}"
        shutil.copy2(source, target)

def copy_examples_by_reason(sections: list[dict[str, object]], output_dir: Path) -> None:
    for section in sections:
        reason_dir = output_dir / slugify(str(section.get("reason", "unknown")))
        copy_example_gallery(list(section.get("examples", [])), reason_dir)

def copy_duplicate_pair_gallery(sections: list[dict[str, object]], output_dir: Path) -> None:
    for section in sections:
        phase_dir = output_dir / slugify(str(section.get("phase", "duplicates")))
        phase_dir.mkdir(parents=True, exist_ok=True)
        for index, pair in enumerate(section.get("pairs", []), start=1):
            pair_dir = phase_dir / f"{index:03d}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            for role in ("kept", "removed"):
                example = pair.get(role, {})
                source = Path(str(example.get("filepath", "")))
                if not source.exists():
                    continue
                suffix = source.suffix.lower() or ".jpg"
                target = pair_dir / f"{role}_{slugify(str(example.get('reason', role)))}{suffix}"
                shutil.copy2(source, target)

def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
