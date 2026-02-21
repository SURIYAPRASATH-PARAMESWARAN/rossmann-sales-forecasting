from pathlib import Path

def get_paths(project_root: Path):
    data_raw = project_root / "data" / "raw"
    data_processed = project_root / "data" / "processed"
    report_fig = project_root / "reports" / "figures"
    report_tab = project_root / "reports" / "tables"

    for p in [data_processed, report_fig, report_tab]:
        p.mkdir(parents=True, exist_ok=True)

    return {
        "root": project_root,
        "data_raw": data_raw,
        "data_processed": data_processed,
        "report_fig": report_fig,
        "report_tab": report_tab,
    }
