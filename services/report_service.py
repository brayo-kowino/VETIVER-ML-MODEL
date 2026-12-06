from datetime import datetime
import pandas as pd

from services.biomechanics import calculate_biomechanical_metrics
from services.remediation import get_two_tier_remediations

PLATFORM_NAME = "Vetiver AI"

UNIVERSAL_STEWARDSHIP_LINES = [
    "- **Solar Exposure:** Strictly obligate C4 heliophyte requiring >= 6 hours direct daily sunlight (zero canopy shading).",
    "- **Livestock Exclusion:** Enforce 12-month perimeter fencing to prevent browsing of tender juvenile tillers.",
    "- **Termite Protection:** Dip roots in neem oil solution or Metarhizium anisopliae biopesticide prior to planting in vulnerable soils.",
    "- **Certified Quality:** Use 3-tiller slips with trimmed roots (10 cm) and pruned leaves (15–20 cm).",
]

ENGINEERING_DISCLAIMER_LINES = [
    "This report is generated automatically for preliminary screening and decision support only; it does not constitute a stamped geotechnical engineering design, construction specification, or site-safety certification.",
    "Suitability scores, root reinforcement estimates (including Wu–Waldron cohesion and Factor of Safety adjustments), and remediation protocols rely on user-supplied or modeled site parameters, empirical correlations, and simplified slope stability assumptions that may not capture localized subsurface variability, perched water tables, seismic loading, or progressive failure mechanisms.",
    "Final slope stabilization designs and field implementations must be reviewed, verified through appropriate site investigation and laboratory or field testing, and approved by a licensed geotechnical or civil engineer.",
]


def export_chat_markdown (chat_history: list[dict]) -> str:
    """Export a chat history to Markdown format."""
    lines = ["# Chat History", ""]
    for entry in chat_history:
        role = entry.get("role", "unknown").capitalize()
        content = entry.get("content", "")
        lines.append(f"## {role}")
        lines.append("")
        lines.append(content)
        lines.append("")
    return "\n".join(lines)



def generate_suitability_report(
    inputs: dict,
    prediction: int,
    probability: float,
    exp_df: pd.DataFrame,
    is_exclusion: bool = False,
    excl_title: str = "",
    excl_details: str = "",
    biomechanics: dict = None,
    *,
    site: dict | None = None,
    input_sources: dict | None = None,
) -> str:
    """Generate a structured Markdown engineering report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    verdict = "SUITABLE" if prediction == 1 else "UNSUITABLE"
    site = site or {}
    input_sources = input_sources or {}

    lines = [
        "# VETIVER GEOTECHNICAL SITE SUITABILITY REPORT",
        f"**Generated** · {timestamp}",
        f"**Site** · {site.get('name', 'Manually configured site')}",
    ]
    if "latitude" in site and "longitude" in site:
        lines.append(f"**Coordinates** · {site['latitude']:.5f}, {site['longitude']:.5f}")
    if site.get("citation"):
        lines.append(f"**Benchmark reference** · {site['citation']}")

    verdict_basis = (
        "Screening rule override"
        if is_exclusion
        else f"{PLATFORM_NAME} suitability assessment"
    )

    lines.extend([
        "",
        "---",
        "",
        "## 1. Summary of Assessment",
        f"- **Verdict** · **{verdict}**",
        f"- **Suitability Score / Confidence** · {probability:.1f}%",
        f"- **Verdict basis** · {verdict_basis}",
    ])

    if prediction == 1:
        bio = biomechanics if biomechanics else calculate_biomechanical_metrics(inputs)
        slip_depth = f"{bio['slip_depth_m']:.2f} m" if "slip_depth_m" in bio else "N/A"
        lines.extend([
            f"- **Estimated Vertical Root Depth:** `{bio.get('root_depth', 'N/A')}`",
            f"- **Mean Root Tensile Strength:** `{bio.get('tensile_strength', 'N/A')}`",
            f"- **Wu-Waldron Additional Shear Cohesion:** `{bio.get('root_cohesion', 'N/A')}`",
            f"- **Factor of Safety (ΔFoS) Boost:** `{bio.get('fos_boost', 'N/A')}` (at design slip depth z = {slip_depth})",
            f"- **Domain Technical Specification:** {bio.get('summary_desc', 'N/A')}",
            f"- **Technical Metric 1 ({bio.get('kpi1_label', 'Metric 1')}):** `{bio.get('kpi1_val', 'N/A')}`",
            f"- **Technical Metric 2 ({bio.get('kpi2_label', 'Metric 2')}):** `{bio.get('kpi2_val', 'N/A')}`",
            f"- **Technical Metric 3 ({bio.get('kpi3_label', 'Metric 3')}):** `{bio.get('kpi3_val', 'N/A')}`",
        ])
    elif is_exclusion:
        lines.extend([
            f"- **Diagnosed Critical Failure Limit:** `{excl_title}`",
            f"- **Biomechanical Failure Mechanism:** {excl_details}",
        ])

    lines.extend([
        "",
        "## 2. Configured Site Parameters",
        "",
        "| Parameter | Value | Source |",
        "| --- | --- | --- |",
    ])

    parameters = {
        "soil_mechanical_class": "Soil mechanical class",
        "climate_rainfall_zone": "Precipitation regime",
        "establishment_moisture": "Establishment moisture",
        "hydrological_stress": "Hydrological stress",
        "salinity_tier": "Salinity tier",
        "est_salinity_ec_ds_m": "Estimated ECe (dS/m)",
        "geotechnical_hazard": "Geotechnical objective",
        "elevation_m": "Elevation (m)",
    }
    for field, label in parameters.items():
        value = inputs.get(field, site.get(field))
        if value is not None:
            lines.append(f"| {label} | {value} | {input_sources.get(field, 'Unspecified')} |")

    lines.extend([
        "",
        "## 3. What Drove This Result",
        f"Each row shows how a parameter shifts the {PLATFORM_NAME} suitability score (via the underlying CatBoost model).",
        "",
        "| Site Parameter | Input Value | Effect on Score | What It Means |",
        "| :--- | :--- | :--- | :--- |",
    ])

    if exp_df is not None and not exp_df.empty:
        for _, row in exp_df.iterrows():
            lines.append(
                f"| {row['Feature']} | {row['Input Value']} | {row['SHAP Impact']:+.4f} | {row['Effect']} |"
            )

    rec_lines = [
        "",
        "## 4. Engineering Recommendations & Field Protocols",
    ]

    if prediction == 1:
        rec_lines.extend([
            "",
            "### 4.1 Optimal Establishment Protocol",
            "- **Initial Moisture:** Provide adequate irrigation or in-season rain during the first 30–60 days until the taproot column anchors past 1.0 m.",
            "- **Contour Spacing:** Spacing between slips in a row should be 10–15 cm to form a tight, closed sediment-trapping hedge within 6 months.",
            "",
            "### 4.2 Universal Field Stewardship Standards",
            *UNIVERSAL_STEWARDSHIP_LINES,
        ])
    else:
        remed = get_two_tier_remediations({
            "is_exclusion": is_exclusion,
            "excl_title": excl_title,
            "inputs": inputs,
        })
        rec_lines.extend([
            "",
            f"### 4.1 Tier 1: {remed['primary_title']}",
            f"- **Biomechanical Failure Mechanism:** {remed['primary_mech']}",
            "- **Prescribed Action Protocols:**",
        ])
        for proto_text, _ in remed["protocols"]:
            clean_proto = proto_text.replace("**", "")
            rec_lines.append(f"  * {clean_proto}")

        rec_lines.extend([
            "",
            "### 4.2 Tier 2: Universal Field Stewardship & Biological Prerequisites",
            *UNIVERSAL_STEWARDSHIP_LINES,
        ])

    rec_lines.extend([
        "",
        "### 4.3 Long-Term Monitoring & Maintenance",
        "- Inspect root development, contour hedge closure, and localized rill formation at 3, 6, and 12-month intervals.",
        "",
        "## 5. Engineering Disclaimer",
        "",
        *ENGINEERING_DISCLAIMER_LINES,
        "",
        "---",
        "",
        f"*Report compiled by {PLATFORM_NAME} Platform.*",
    ])

    lines.extend(rec_lines)
    return "\n".join(lines)