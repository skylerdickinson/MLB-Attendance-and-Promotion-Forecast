from pathlib import Path

import report


def write_all(result, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report.write_pdf(result, out / "attendance_report.pdf")
    report.write_accuracy_pdf(result, out / "accuracy_report.pdf")
    return sorted(p.name for p in out.iterdir() if p.suffix == ".pdf")
