import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
from reportlab.pdfgen import canvas
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas to dynamically compute and print 'Page X of Y' in the footer,
    and draw a running header on all pages except the cover page.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        if self._pageNumber == 1:
            # Skip cover page decorations
            return
        
        self.saveState()
        
        # --- Running Header ---
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#0f172a")) # Slate Blue primary
        self.drawString(54, 752, "AI AGENT ROUTER: TECHNICAL SYSTEM SPECIFICATION")
        
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b")) # Muted grey
        self.drawRightString(558, 752, "Codebase Documentation")
        
        self.setStrokeColor(colors.HexColor("#cbd5e1")) # Light border grey
        self.setLineWidth(0.5)
        self.line(54, 744, 558, 744)
        
        # --- Running Footer ---
        self.setFont("Helvetica", 8)
        self.drawString(54, 36, "Confidential - AI Agent Router Engineering Team")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_str)
        self.line(54, 48, 558, 48)
        
        self.restoreState()

def make_h1(title_text, style):
    p = Paragraph(title_text, style)
    hr = Table([['']], colWidths=[504], rowHeights=[2.5])
    hr.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#0f172a")),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
    ]))
    return [p, Spacer(1, 2), hr, Spacer(1, 12)]

def make_h2(title_text, style):
    p = Paragraph(title_text, style)
    hr = Table([['']], colWidths=[120], rowHeights=[1.5])
    hr.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#0d9488")),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
    ]))
    return [Spacer(1, 10), p, Spacer(1, 2), hr, Spacer(1, 6)]

def make_callout(text, styles, type='info'):
    if type == 'important':
        border_color = colors.HexColor("#d97706") # Amber
        bg_color = colors.HexColor("#fffbeb") # Light Amber
        title = "IMPORTANT"
    elif type == 'warning':
        border_color = colors.HexColor("#dc2626") # Red
        bg_color = colors.HexColor("#fef2f2") # Light Red
        title = "WARNING"
    else:
        border_color = colors.HexColor("#0d9488") # Teal
        bg_color = colors.HexColor("#f0fdfa") # Light Teal
        title = "NOTE"
        
    p_title = Paragraph(f"<b>{title}</b>", ParagraphStyle(
        'CalloutTitle', parent=styles['Normal'], fontSize=9, leading=11, textColor=border_color
    ))
    p_body = Paragraph(text, ParagraphStyle(
        'CalloutBody', parent=styles['Normal'], fontSize=9, leading=13, textColor=colors.HexColor("#1e293b")
    ))
    
    t = Table([[p_title], [p_body]], colWidths=[504])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), bg_color),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LINELEFT', (0,0), (-1,-1), 3.5, border_color),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#e2e8f0")),
    ]))
    return t

def make_code_block(code_text, style):
    # Format spaces and tabs for basic monospaced layout in paragraph
    formatted = code_text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br/>').replace(' ', '&nbsp;').replace('\t', '&nbsp;&nbsp;&nbsp;&nbsp;')
    p = Paragraph(formatted, style)
    t = Table([[p]], colWidths=[504])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#f8fafc")),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
    ]))
    return t

def make_table_paragraphs(data, styles):
    header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=11,
        textColor=colors.white
    )
    cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#334155")
    )
    cell_code_style = ParagraphStyle(
        'TableCellCode',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#0f172a")
    )
    
    result = []
    for r_idx, row in enumerate(data):
        new_row = []
        for c_idx, val in enumerate(row):
            if r_idx == 0:
                new_row.append(Paragraph(val, header_style))
            else:
                if c_idx == 0 or (len(row) == 4 and c_idx == 2):
                    new_row.append(Paragraph(val, cell_code_style))
                else:
                    new_row.append(Paragraph(val, cell_style))
        result.append(new_row)
    return result

def get_architecture_diagram():
    # Width 504, Height 140
    d = Drawing(504, 140)
    
    # Background border
    d.add(Rect(0, 0, 504, 140, fillColor=colors.HexColor("#f8fafc"), strokeColor=colors.HexColor("#e2e8f0"), strokeWidth=1, rx=5, ry=5))
    
    # 1. Input Box
    d.add(Rect(10, 50, 65, 40, fillColor=colors.HexColor("#0f172a"), strokeColor=colors.HexColor("#0f172a"), rx=3, ry=3))
    d.add(String(42, 74, "Input Data", fontName="Helvetica-Bold", fontSize=8, fillColor=colors.white, textAnchor="middle"))
    d.add(String(42, 62, "tasks.json", fontName="Helvetica", fontSize=7, fillColor=colors.white, textAnchor="middle"))
    
    # Arrow 1 -> 2
    d.add(Line(75, 70, 95, 70, strokeColor=colors.HexColor("#64748b"), strokeWidth=1.5))
    d.add(Polygon([91, 73, 96, 70, 91, 67], fillColor=colors.HexColor("#64748b"), strokeColor=colors.HexColor("#64748b")))
    
    # 2. Classifier Box
    d.add(Rect(95, 50, 75, 40, fillColor=colors.HexColor("#0d9488"), strokeColor=colors.HexColor("#0d9488"), rx=3, ry=3))
    d.add(String(132, 74, "Classifier", fontName="Helvetica-Bold", fontSize=8, fillColor=colors.white, textAnchor="middle"))
    d.add(String(132, 62, "Regex Routing", fontName="Helvetica", fontSize=7, fillColor=colors.white, textAnchor="middle"))
    
    # Arrow 2 -> 3
    d.add(Line(170, 70, 190, 70, strokeColor=colors.HexColor("#64748b"), strokeWidth=1.5))
    d.add(Polygon([186, 73, 191, 70, 186, 67], fillColor=colors.HexColor("#64748b"), strokeColor=colors.HexColor("#64748b")))
    
    # 3. Local LLM Box
    d.add(Rect(190, 50, 85, 40, fillColor=colors.HexColor("#3b82f6"), strokeColor=colors.HexColor("#3b82f6"), rx=3, ry=3))
    d.add(String(232, 74, "Local LLM", fontName="Helvetica-Bold", fontSize=8, fillColor=colors.white, textAnchor="middle"))
    d.add(String(232, 62, "Gemma-4-e2b (GGUF)", fontName="Helvetica", fontSize=7, fillColor=colors.white, textAnchor="middle"))
    
    # Arrow 3 -> 4
    d.add(Line(275, 70, 295, 70, strokeColor=colors.HexColor("#64748b"), strokeWidth=1.5))
    d.add(Polygon([291, 73, 296, 70, 291, 67], fillColor=colors.HexColor("#64748b"), strokeColor=colors.HexColor("#64748b")))
    
    # 4. Evaluator Gate
    d.add(Rect(295, 50, 85, 40, fillColor=colors.HexColor("#d97706"), strokeColor=colors.HexColor("#d97706"), rx=3, ry=3))
    d.add(String(337, 74, "Evaluator Gate", fontName="Helvetica-Bold", fontSize=8, fillColor=colors.white, textAnchor="middle"))
    d.add(String(337, 62, "Format & Gibberish", fontName="Helvetica", fontSize=7, fillColor=colors.white, textAnchor="middle"))
    
    # Split Arrow 4 -> 5 (Pass)
    d.add(Line(380, 70, 425, 70, strokeColor=colors.HexColor("#10b981"), strokeWidth=1.5))
    d.add(Polygon([421, 73, 426, 70, 421, 67], fillColor=colors.HexColor("#10b981"), strokeColor=colors.HexColor("#10b981")))
    d.add(String(402, 75, "Pass", fontName="Helvetica-Bold", fontSize=7, fillColor=colors.HexColor("#10b981"), textAnchor="middle"))
    
    # Split Arrow 4 -> Fallback Box
    # Down then Left to Fallback Box
    d.add(Line(337, 50, 337, 28, strokeColor=colors.HexColor("#ef4444"), strokeWidth=1.5))
    d.add(Line(337, 28, 232, 28, strokeColor=colors.HexColor("#ef4444"), strokeWidth=1.5))
    d.add(Line(232, 28, 232, 18, strokeColor=colors.HexColor("#ef4444"), strokeWidth=1.5))
    d.add(Polygon([229, 22, 232, 17, 235, 22], fillColor=colors.HexColor("#ef4444"), strokeColor=colors.HexColor("#ef4444")))
    d.add(String(290, 32, "Fail (Format/Gibberish)", fontName="Helvetica", fontSize=6.5, fillColor=colors.HexColor("#ef4444"), textAnchor="middle"))
    
    # Fallback Box (at bottom)
    d.add(Rect(180, 2, 105, 16, fillColor=colors.HexColor("#dc2626"), strokeColor=colors.HexColor("#dc2626"), rx=2, ry=2))
    d.add(String(232, 6, "Fallback / Fireworks Escalation", fontName="Helvetica-Bold", fontSize=6.5, fillColor=colors.white, textAnchor="middle"))
    
    # Arrow Fallback -> Output
    d.add(Line(285, 10, 462, 10, strokeColor=colors.HexColor("#64748b"), strokeWidth=1.5))
    d.add(Line(462, 10, 462, 50, strokeColor=colors.HexColor("#64748b"), strokeWidth=1.5))
    d.add(Polygon([459, 46, 462, 51, 465, 46], fillColor=colors.HexColor("#64748b"), strokeColor=colors.HexColor("#64748b")))
    
    # 5. Output Box
    d.add(Rect(425, 50, 70, 40, fillColor=colors.HexColor("#0f172a"), strokeColor=colors.HexColor("#0f172a"), rx=3, ry=3))
    d.add(String(460, 74, "Output File", fontName="Helvetica-Bold", fontSize=8, fillColor=colors.white, textAnchor="middle"))
    d.add(String(460, 62, "results.json", fontName="Helvetica", fontSize=7, fillColor=colors.white, textAnchor="middle"))
    
    # Add title for diagram
    d.add(String(252, 122, "System Routing & Processing Pipeline Flow", fontName="Helvetica-Bold", fontSize=10, fillColor=colors.HexColor("#0f172a"), textAnchor="middle"))
    
    return d

def get_components_table(styles):
    raw_data = [
        ["Module File", "Layer / Purpose", "Core Class/Functions", "Key Details"],
        ["main.py", "Orchestrator", "main(), solve()", "Tracks 9m budget, deduplicates prompts, coordinates local & fallback runs, atomic output flush."],
        ["config.py", "Configuration", "Global variables", "Defines model paths, external API details, timeout variables, and fallback settings."],
        ["classifier.py", "Classification", "classify(prompt)", "Heuristics classify prompt into 8 domains (Code, Math, NER, Sentiment, Summarize, etc.)."],
        ["evaluator.py", "Validation Gate", "evaluate_and_correct()", "Sanitizes characters, verifies gibberish, runs helpers, and handles prefix corrections."],
        ["llm_client.py", "API request client", "chat_local(), chat_external()", "Handles GGUF & Fireworks queries, retries, and strict 120s network timeouts."],
        ["local_llm_server.py", "Background daemon", "start_server(), _cleanup()", "Manages local llama-server subprocess execution, health-checks, and exit hooks."],
        ["gemma_parser.py", "Prompt & response", "parse_gemma_4_output()", "Handles Chat Template formatting, thinking block regex parsing, and OpenAI schema mapping."],
        ["fallback/*", "Fallback package", "handle_fallback()", "Runs TextRank (summaries), TextBlob (sentiment), or escalates to Fireworks APIs with model mapping."]
    ]
    data = make_table_paragraphs(raw_data, styles)
    t = Table(data, colWidths=[70, 75, 115, 244])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#0f172a")),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
    ]))
    for i in range(1, len(raw_data)):
        bg = colors.HexColor("#f8fafc") if i % 2 == 1 else colors.white
        t.setStyle(TableStyle([('BACKGROUND', (0,i), (-1,i), bg)]))
    return t

def get_validation_table(styles):
    raw_data = [
        ["Category", "Validation / Heuristic Rule", "Target Output Format / Example"],
        ["Code Gen & Debug", "Extracts last fenced code block. Verifies Python code compiles without errors. Non-python parsed via Tree-sitter.", "```python\ndef solve():\n    return 42\n```"],
        ["Named Entity Recognition", "Extracts person, organization, location, date. Fuzzy matches to prompt. Normalizes spelling/casing.", "person: Tim Cook\norganization: Apple"],
        ["Sentiment Classification", "Checks that the output contains positive, negative, or neutral.", "positive"],
        ["Text Summarization", "Ensures summary is within specified word limit and exactly 1 sentence if requested.", "This is a concise single-sentence summary."],
        ["Mathematical Reasoning", "Verifies final sentence contains a number. Resolves multi-number strings via prefix / fallback.", "Answer: 42.5"],
        ["Logic & Factual Info", "Asserts existence of 'Answer:' prefix with non-whitespace response text.", "Answer: Rome is the capital of Italy."]
    ]
    data = make_table_paragraphs(raw_data, styles)
    t = Table(data, colWidths=[90, 210, 204])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#0f172a")),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e1")),
    ]))
    for i in range(1, len(raw_data)):
        bg = colors.HexColor("#f8fafc") if i % 2 == 1 else colors.white
        t.setStyle(TableStyle([('BACKGROUND', (0,i), (-1,i), bg)]))
    return t

def build_pdf():
    os.makedirs('scratch', exist_ok=True)
    pdf_path = 'scratch/codebase_overview.pdf'
    
    doc = SimpleDocTemplate(
        pdf_path, 
        pagesize=letter, 
        leftMargin=54, 
        rightMargin=54, 
        topMargin=54, 
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    # Modify baseline styles
    styles['Normal'].textColor = colors.HexColor("#334155")
    styles['Normal'].fontSize = 9.5
    styles['Normal'].leading = 14
    
    title_style = ParagraphStyle(
        'CoverTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=32,
        leading=38,
        textColor=colors.HexColor("#0f172a"),
        alignment=0
    )
    
    subtitle_style = ParagraphStyle(
        'CoverSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=15,
        leading=20,
        textColor=colors.HexColor("#0d9488"),
        alignment=0
    )
    
    meta_style = ParagraphStyle(
        'CoverMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#475569")
    )
    
    h1 = ParagraphStyle(
        'CustomH1',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#0f172a"),
        spaceBefore=14,
        spaceAfter=0,
        keepWithNext=True
    )
    
    h2 = ParagraphStyle(
        'CustomH2',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0d9488"),
        spaceBefore=10,
        spaceAfter=0,
        keepWithNext=True
    )
    
    body = ParagraphStyle(
        'CustomBody',
        parent=styles['Normal'],
        spaceBefore=3,
        spaceAfter=6
    )
    
    bullet_style = ParagraphStyle(
        'CustomBullet',
        parent=styles['Normal'],
        leftIndent=15,
        firstLineIndent=-10,
        spaceBefore=2,
        spaceAfter=4
    )
    
    code_style = ParagraphStyle(
        'CustomCode',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=8,
        leading=10.5,
        textColor=colors.HexColor("#0f172a")
    )
    
    story = []
    
    # ==================== COVER PAGE ====================
    story.append(Spacer(1, 100))
    story.append(Paragraph("AI AGENT ROUTER", title_style))
    story.append(Spacer(1, 8))
    story.append(Paragraph("TECHNICAL SPECIFICATION & CODEBASE OVERVIEW", subtitle_style))
    story.append(Spacer(1, 15))
    
    # Thick colorful cover divider line
    line_table = Table([['']], colWidths=[504], rowHeights=[4])
    line_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#0d9488")),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(line_table)
    story.append(Spacer(1, 20))
    
    story.append(Paragraph(
        "A detailed specification of the decoupled, modular routing pipeline balancing local GGUF models, "
        "deterministic local algorithmic fallbacks, and external high-performance APIs.", 
        styles['Normal']
    ))
    story.append(Spacer(1, 220))
    
    # Metadata Box at the bottom of Cover Page
    meta_text = """
    <b>Prepared By:</b> Antigravity Codebase Agent<br/>
    <b>Date:</b> July 2026<br/>
    <b>System Version:</b> 1.0.0 (Production Release)<br/>
    <b>Environment:</b> Containerized Dockerized Local + External Hybrid Execution
    """
    story.append(Paragraph(meta_text, meta_style))
    story.append(PageBreak())
    
    # ==================== CHAPTER 1 ====================
    story.extend(make_h1("1. System Overview & Core Pipeline", h1))
    
    intro_p = (
        "The <b>AI Agent Router</b> is an optimized, decoupled pipeline designed to balance performance, cost, and "
        "execution latency. It acts as a gateway and coordinator for incoming prompt tasks, attempting to resolve "
        "them locally using a quantized, containerized LLM, validating format correctness, and only escalating "
        "to deterministic heuristics or high-performance external APIs when validation fails."
    )
    story.append(Paragraph(intro_p, body))
    
    story.extend(make_h2("Operational Constraints & Core Logic", h2))
    
    story.append(Paragraph("The system is engineered around several core performance and stability features:", body))
    
    story.append(Paragraph(
        "&bull; <b>9-Minute Container Timeout:</b> The container execution has a hard limit of 9 minutes. The main processing "
        "loop in <code>main.py</code> tracks time and checks if it is within 30 seconds of the deadline. If so, it breaks the loop, "
        "triggers clean shutdowns of background servers, and performs a final flush of results to prevent timeout termination.",
        bullet_style
    ))
    
    story.append(Paragraph(
        "&bull; <b>Task Deduplication:</b> Input prompts are grouped. Tasks sharing the identical prompt contents are issued "
        "only once to local or external LLMs. The result is then copied back to all duplicate task IDs in the group, "
        "dramatically reducing token counts and HTTP latency.",
        bullet_style
    ))
    
    story.append(Paragraph(
        "&bull; <b>Atomic File Operations:</b> Output writing is protected against middle-of-run crashes. Results are written "
        "first to a temporary <code>results.json.tmp</code> file and then atomically renamed via <code>os.replace</code> to "
        "<code>results.json</code>, preventing partial file corruption.",
        bullet_style
    ))
    
    story.append(Paragraph(
        "&bull; <b>Output Pre-Seeding:</b> Immediately upon startup, the router seeds the output file with blank answers for "
        "all task IDs, ensuring that some output presence is guaranteed even if a catastrophic system crash occurs.",
        bullet_style
    ))
    
    story.append(Spacer(1, 10))
    story.append(make_callout(
        "The system prompt for <b>Sentiment Classification</b> is left completely blank by design. The actual user prompt "
        "contains all necessary context and classification rules, and bypassing a redundant system prompt saves context window space.",
        styles, 'info'
    ))
    
    story.append(Spacer(1, 15))
    story.append(PageBreak())
    
    # ==================== CHAPTER 2 ====================
    story.extend(make_h1("2. System Architecture & Component Map", h1))
    
    story.append(Paragraph(
        "The orchestrator (<code>main.py</code>) sits at the center, invoking local server initialization, prompt "
        "classification, local completion request formatting, validation rules, fallback execution, and external escalations.",
        body
    ))
    
    story.append(Spacer(1, 8))
    # Flowchart diagram
    story.append(get_architecture_diagram())
    story.append(Spacer(1, 15))
    
    story.extend(make_h2("Directory & Module Reference", h2))
    story.append(Paragraph(
        "The codebase is decoupled into specific files, isolating classification, parsing, requesting, and formatting.",
        body
    ))
    story.append(Spacer(1, 4))
    story.append(get_components_table(styles))
    
    story.append(Spacer(1, 15))
    story.append(PageBreak())
    
    # ==================== CHAPTER 3 ====================
    story.extend(make_h1("3. Output Format Validation Gateways", h1))
    
    story.append(Paragraph(
        "All completions generated by the local LLM pass through a double-gate validator in <code>evaluator.py</code> "
        "before being accepted. This architecture ensures high-fidelity results and protects downstream systems from "
        "parsing errors.",
        body
    ))
    
    story.extend(make_h2("Double-Gate Validation Flow", h2))
    
    story.append(Paragraph(
        "1. <b>Sanitization & Pre-Checks:</b> Non-printable control characters and unicode replacement tokens "
        "(<code>\\ufffd</code>) are stripped from the response. If the response is empty, it fails immediately.",
        bullet_style
    ))
    
    story.append(Paragraph(
        "2. <b>Gibberish Detection:</b> Implements four heuristic checks defined in <code>gibberish_detector.py</code>: "
        "consecutive identical character repetition (>8 chars), word loops (repeating words 5+ times or phrases 4+ times), "
        "vowel-less long words (excepting valid Base64-encoded strings), and alphanumeric density ratio (<8% ratio). If any check "
        "triggers, the output is discarded as LLM degradation.",
        bullet_style
    ))
    
    story.append(Paragraph(
        "3. <b>Category-Specific Validation:</b> The output is routed to specific evaluator files which verify structural syntax "
        "matching, regex patterns, or language compilation, as detailed in the reference table below.",
        bullet_style
    ))
    
    story.append(Spacer(1, 6))
    story.append(get_validation_table(styles))
    
    story.append(Spacer(1, 10))
    story.append(make_callout(
        "For <b>Logical Reasoning</b> and <b>Factual Information</b> tasks, if the answer contains a valid response "
        "but lacks the mandatory <code>'Answer:'</code> prefix, the orchestrator prepends it and re-runs validation "
        "before escalating, reducing false-positive failures.",
        styles, 'important'
    ))
    
    story.append(Spacer(1, 15))
    story.append(PageBreak())
    
    # ==================== CHAPTER 4 ====================
    story.extend(make_h1("4. Fallback & External Escalation Pathways", h1))
    
    story.append(Paragraph(
        "When the local LLM's response fails validation or is flagged as gibberish, the router triggers a two-tier "
        "degradation pathway managed by the <code>fallback</code> package. This balances local resources with external cost.",
        body
    ))
    
    story.extend(make_h2("Tier 1: Deterministic Local Fallbacks", h2))
    story.append(Paragraph(
        "For specific task types, the router runs local, lightweight algorithms that do not require neural model inference:",
        body
    ))
    
    story.append(Paragraph(
        "&bull; <b>Text Summarization Fallback:</b> Runs an extractive <b>TextRank</b> summarization algorithm via the "
        "<code>sumy</code> library. The system extracts the desired sentence/word limits from the prompt and retrieves "
        "matching summary sentences. The output is evaluated; if it fails validation, it escalates to Tier 2.",
        bullet_style
    ))
    
    story.append(Paragraph(
        "&bull; <b>Sentiment Classification Fallback:</b> Runs a <b>TextBlob</b> polarity classifier, mapping positive, "
        "negative, and neutral polarities. If TextBlob output does not conform to the expected format, it escalates to Tier 2.",
        bullet_style
    ))
    
    story.extend(make_h2("Tier 2: External API Escalation & Retries", h2))
    story.append(Paragraph(
        "For all other categories (Code, Math, Logic, NER, Factual) or failed Tier 1 attempts, the system escalates to "
        "high-performance models hosted on the Fireworks API using a 2-attempt retry loop in <code>local_llm_fallback.py</code>.",
        body
    ))
    
    story.append(Paragraph(
        "<b>Model Allocation Mapping:</b><br/>"
        "&bull; <i>Code Generation & Debugging:</i> Escalates to <code>accounts/fireworks/models/kimi-k2p7-code</code>.<br/>"
        "&bull; <i>Logic & Mathematical Reasoning:</i> Escalates to <code>accounts/fireworks/models/gemma-4-31b-it</code>.<br/>"
        "&bull; <i>All Other Domains:</i> Escalates to <code>accounts/fireworks/models/gemma-4-31b-it-nvfp4</code>.",
        bullet_style
    ))
    
    story.append(Spacer(1, 4))
    story.append(make_callout(
        "External calls features a strict 120-second network timeout. If a call fails or is empty, the client waits "
        "10 seconds before retrying. If a 400 or 422 HTTP code is returned, it indicates that the model (like Kimi) does not "
        "support the reasoning_effort parameter. The client automatically strips reasoning_effort and retries instantly.",
        styles, 'warning'
    ))
    
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "If both external attempts fail, the router catches all exceptions and returns an empty string (<code>\"\"</code>) "
        "as a last-resort safety response to ensure the container terminates cleanly rather than crashing.",
        body
    ))
    
    # Build Document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully built at {pdf_path}, size: {os.path.getsize(pdf_path)} bytes")

if __name__ == '__main__':
    build_pdf()
