"""Create a sample annual-report PDF with text, a table and a chart image (fictional data), so the project runs offline."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

os.makedirs("data/docs", exist_ok=True)
plt.figure(figsize=(5, 3)); plt.bar(["2023", "2024", "2025", "2026"], [12, 15, 21, 30], color="#2b5fd9")
plt.title("Active users (millions)"); plt.tight_layout(); plt.savefig("data/docs/users_chart.png", dpi=120)
json.dump({"users_chart.png": "Bar chart of active users in millions: 12 in 2023, 15 in 2024, 21 in 2025 and 30 in 2026, "
                              "showing user numbers more than doubled between 2023 and 2026."},
          open("data/docs/image_captions_mock.json", "w"), indent=1)
st = getSampleStyleSheet()
story = [Paragraph("NovaApp Annual Report 2026 (fictional)", st["Title"]),
         Paragraph("NovaApp is a study-planning app for university students. In 2026 the company opened an office in "
                   "Leicester and launched an AI tutor feature. The company employs 140 people.", st["Normal"]), Spacer(1, 12),
         Paragraph("Revenue by region (thousand pounds)", st["Heading2"]),
         Table([["Region", "2025", "2026"], ["UK", "820", "1100"], ["Europe", "430", "690"], ["India", "210", "520"],
                ["Australia", "90", "260"]], style=TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey)])), Spacer(1, 12),
         Paragraph("User growth", st["Heading2"]), Image("data/docs/users_chart.png", width=300, height=180),
         Paragraph("The AI tutor feature is used by 40 percent of paying users. Churn fell from 9 percent to 6 percent.", st["Normal"])]
SimpleDocTemplate("data/docs/novaapp_report.pdf", pagesize=A4).build(story)
print("created data/docs/novaapp_report.pdf")
