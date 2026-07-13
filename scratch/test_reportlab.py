import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

def create_test_pdf():
    os.makedirs('scratch', exist_ok=True)
    pdf_path = 'scratch/test.pdf'
    c = canvas.Canvas(pdf_path, pagesize=letter)
    c.drawString(100, 750, "Hello World from ReportLab!")
    c.save()
    print(f"PDF created at {pdf_path}, size: {os.path.getsize(pdf_path)} bytes")

if __name__ == '__main__':
    create_test_pdf()
