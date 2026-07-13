import os
import sys
import subprocess
import shutil
from PIL import Image, ImageDraw, ImageFont

# Canvas Configuration
WIDTH, HEIGHT = 1280, 720
FPS = 10
TEMP_DIR = "scratch/frames"
OUTPUT_VIDEO = "scratch/codebase_flow.mp4"

# Color Palette (RGBA)
BG_COLOR = (9, 13, 22, 255)
PANEL_BG = (15, 23, 42, 220)
BORDER_NORMAL = (255, 255, 255, 25)
BORDER_ACTIVE = (59, 130, 246, 255)       # Blue
BORDER_SUCCESS = (16, 185, 129, 255)     # Green
BORDER_FAIL = (239, 68, 68, 255)         # Red
BORDER_WARNING = (245, 158, 11, 255)      # Amber

TEXT_MAIN = (241, 245, 249, 255)
TEXT_MUTED = (148, 163, 184, 255)
TEXT_CODE = (167, 243, 208, 255)

# Font Resolution
FONT_PATH_REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
FONT_PATH_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"

try:
    font_title = ImageFont.truetype(FONT_PATH_BOLD, 26)
    font_section = ImageFont.truetype(FONT_PATH_BOLD, 18)
    font_node_title = ImageFont.truetype(FONT_PATH_BOLD, 15)
    font_node_sub = ImageFont.truetype(FONT_PATH_REG, 11)
    font_body = ImageFont.truetype(FONT_PATH_REG, 13)
    font_code = ImageFont.truetype(FONT_PATH_REG, 11)
except IOError:
    font_title = font_section = font_node_title = font_node_sub = font_body = font_code = ImageFont.load_default()

# Node Positions & Details
NODES = {
    'input':      {'x': 80,   'y': 130, 'w': 120, 'h': 60, 'name': 'Input Loader', 'sub': 'tasks.json'},
    'classifier': {'x': 280,  'y': 130, 'w': 120, 'h': 60, 'name': 'Classifier',   'sub': 'Regex Router'},
    'localllm':   {'x': 480,  'y': 130, 'w': 120, 'h': 60, 'name': 'Local LLM',    'sub': 'Gemma-4-e2b'},
    'evaluator':  {'x': 680,  'y': 130, 'w': 120, 'h': 60, 'name': 'Evaluator Gate', 'sub': 'Double-Gate'},
    'output':     {'x': 1080, 'y': 130, 'w': 120, 'h': 60, 'name': 'Output Flush',  'sub': 'results.json'},
    'fallback':   {'x': 580,  'y': 260, 'w': 120, 'h': 60, 'name': 'Fallback & Esc','sub': 'TextRank/Fireworks'}
}

# Coordinate Helpers for Paths
def get_node_center(key):
    node = NODES[key]
    return (node['x'] + node['w']//2, node['y'] + node['h']//2)

# Flow Paths Definitions
PATH_HAPPY_1 = [ (200, 160), (280, 160) ]
PATH_HAPPY_2 = [ (400, 160), (480, 160) ]
PATH_HAPPY_3 = [ (600, 160), (680, 160) ]
PATH_HAPPY_4 = [ (800, 160), (1080, 160) ]

PATH_ESC_4 = [ (740, 190), (740, 290), (700, 290) ]
PATH_ESC_5 = [ (580, 290), (520, 290), (520, 350), (1140, 350), (1140, 190) ]

# Linear Interpolator for paths
def interpolate_path(points, t):
    if not points:
        return (0, 0)
    if len(points) == 1:
        return points[0]
    
    dists = []
    total_dist = 0
    for i in range(len(points) - 1):
        d = ((points[i+1][0] - points[i][0])**2 + (points[i+1][1] - points[i][1])**2)**0.5
        dists.append(d)
        total_dist += d
        
    if total_dist == 0:
        return points[0]
        
    target = t * total_dist
    accum = 0
    for i in range(len(points) - 1):
        if accum + dists[i] >= target:
            seg_t = (target - accum) / dists[i]
            x = points[i][0] + seg_t * (points[i+1][0] - points[i][0])
            y = points[i][1] + seg_t * (points[i+1][1] - points[i][1])
            return (int(x), int(y))
        accum += dists[i]
    return points[-1]

# Step Metadata Definitions
STEPS = {
    'input': {
        'title': "Input Loader",
        'files': "main.py, config.py",
        'desc': "Parses CLI args and resolves mounting folders. Loads tasks.json and seeds output file results.json with empty answers.",
        'code': "# main.py\npaths = get_input_output_paths()\ntasks = load_tasks(paths[0])\nseed_results(tasks, paths[1])"
    },
    'classifier': {
        'title': "Regex-Based Classifier",
        'files': "classifier.py",
        'desc': "Categorizes the prompt into one of 8 target domains (Code Gen, Math, NER, Sentiment, etc.) using compiled regex heuristics.",
        'code': "# classifier.py\ndef classify(prompt):\n    if re.search(r'def |class ', prompt):\n        return 'code generation'\n    return 'factual information'"
    },
    'localllm': {
        'title': "Local LLM Execution",
        'files': "local_llm_server.py, llm_client.py, gemma_parser.py",
        'desc': "Queries local GGUF Gemma-4-e2b server using a direct completion logprobs endpoint with formatting templates and active reasoning.",
        'code': "# llm_client.py\ndef chat_local(model, messages):\n    raw_prompt = format_gemma_4_prompt(messages)\n    resp = post(LOCAL_URL, json=raw_prompt)\n    return parse_gemma_4_output(resp)"
    },
    'evaluator': {
        'title': "Evaluator Format Gate",
        'files': "evaluator.py, evaluator_helpers/*",
        'desc': "Validates local completion. Checks for repetitions/gibberish, compiles Python code, fuzzy-aligns NER labels, and runs math syntax checks.",
        'code': "# evaluator.py\ndef evaluate_and_correct(cat, prompt, ans):\n    ans = sanitize_unprintable(ans)\n    if is_gibberish(ans): return False, ans\n    return check_format(cat, prompt, ans)"
    },
    'fallback': {
        'title': "Fallback & Escalation",
        'files': "fallback/*, llm_client.py",
        'desc': "Local model failed checks! Runs local algorithms (TextRank/TextBlob). If they fail, escalates to Fireworks API (Kimi-code or Gemma-31b-it).",
        'code': "# fallback/local_llm_fallback.py\ndef handle_fallback(cat, prompt):\n    if cat == 'text summarization':\n        return run_textrank(prompt)\n    return call_external_with_retry(cat, prompt)"
    },
    'output': {
        'title': "Atomic Output Flush",
        'files': "main.py",
        'desc': "Maps the completed responses back to all duplicate prompt task IDs, writing result dictionary atomically using temp renaming.",
        'code': "# main.py\ndef write_results(results, path):\n    tmp = path + '.tmp'\n    with open(tmp, 'w') as f:\n        json.dump(results, f)\n    os.replace(tmp, path)"
    }
}

def draw_frame(frame_num, active_node, packet_pos, node_statuses, scene_title, step_key, path_highlights):
    # Create RGBA Image
    img = Image.new("RGBA", (WIDTH, HEIGHT), BG_COLOR)
    draw = ImageDraw.Draw(img)
    
    # 1. Draw Grid Background
    grid_color = (255, 255, 255, 5)
    for x in range(0, WIDTH, 40):
        draw.line([(x, 0), (x, HEIGHT)], fill=grid_color, width=1)
    for y in range(0, HEIGHT, 40):
        draw.line([(0, y), (WIDTH, y)], fill=grid_color, width=1)
        
    # 2. Draw Title Header Panel
    draw.rectangle([0, 0, WIDTH, 80], fill=(15, 23, 42, 255))
    draw.line([(0, 80), (WIDTH, 80)], fill=BORDER_NORMAL, width=1)
    draw.text((40, 25), "AI AGENT ROUTER - SYSTEM EXECUTION FLOW", fill=TEXT_MAIN, font=font_title)
    
    # Scene/Mode indicator
    draw.rectangle([WIDTH - 520, 20, WIDTH - 40, 60], fill=(30, 41, 59, 255), outline=BORDER_NORMAL, width=1)
    draw.text((WIDTH - 500, 32), f"MODE: {scene_title}", fill=(20, 184, 166, 255) if "HAPPY" in scene_title else (245, 158, 11, 255), font=font_section)

    # 3. Draw Static/Highlighted Connectors
    def draw_arrow_line(p_list, color, width, highlight):
        for i in range(len(p_list) - 1):
            draw.line([p_list[i], p_list[i+1]], fill=color, width=width)
        # Draw arrow at the end
        end_p = p_list[-1]
        pre_p = p_list[-2]
        dx = end_p[0] - pre_p[0]
        dy = end_p[1] - pre_p[1]
        length = (dx**2 + dy**2)**0.5
        if length > 0:
            ux, uy = dx/length, dy/length
            arrow_p1 = (end_p[0] - ux*10 + uy*5, end_p[1] - uy*10 - ux*5)
            arrow_p2 = (end_p[0] - ux*10 - uy*5, end_p[1] - uy*10 + ux*5)
            draw.polygon([end_p, arrow_p1, arrow_p2], fill=color)

    # Draw all connectors
    happy_color = (20, 184, 166, 120) if path_highlights['happy'] else (255, 255, 255, 20)
    esc_color = (239, 68, 68, 120) if path_highlights['esc'] else (255, 255, 255, 20)
    
    draw_arrow_line(PATH_HAPPY_1, (20, 184, 166, 255) if path_highlights['s1'] else happy_color, 3 if path_highlights['s1'] else 2, path_highlights['s1'])
    draw_arrow_line(PATH_HAPPY_2, (20, 184, 166, 255) if path_highlights['s2'] else happy_color, 3 if path_highlights['s2'] else 2, path_highlights['s2'])
    draw_arrow_line(PATH_HAPPY_3, (20, 184, 166, 255) if path_highlights['s3'] else happy_color, 3 if path_highlights['s3'] else 2, path_highlights['s3'])
    
    # Happy Path final segment
    draw_arrow_line(PATH_HAPPY_4, (20, 184, 166, 255) if path_highlights['s4_happy'] else happy_color, 3 if path_highlights['s4_happy'] else 2, path_highlights['s4_happy'])
    
    # Escalation paths
    draw_arrow_line(PATH_ESC_4, (239, 68, 68, 255) if path_highlights['s4_esc'] else esc_color, 3 if path_highlights['s4_esc'] else 2, path_highlights['s4_esc'])
    draw_arrow_line(PATH_ESC_5, (239, 68, 68, 255) if path_highlights['s5_esc'] else esc_color, 3 if path_highlights['s5_esc'] else 2, path_highlights['s5_esc'])

    # 4. Draw Node Cards
    for k, node in NODES.items():
        # Determine Border Color based on node status
        status = node_statuses.get(k, 'normal')
        if k == active_node:
            border = BORDER_ACTIVE
            width = 3
            fill = (30, 41, 59, 255)
        elif status == 'success':
            border = BORDER_SUCCESS
            width = 2
            fill = (15, 30, 25, 230)
        elif status == 'failed':
            border = BORDER_FAIL
            width = 2
            fill = (40, 15, 15, 230)
        elif status == 'warning':
            border = BORDER_WARNING
            width = 2
            fill = (35, 25, 15, 230)
        else:
            border = BORDER_NORMAL
            width = 1
            fill = PANEL_BG
            
        # Draw rounded card
        x, y, w, h = node['x'], node['y'], node['w'], node['h']
        draw.rounded_rectangle([x, y, x+w, y+h], radius=8, fill=fill, outline=border, width=width)
        
        # Center Text inside node
        # Draw Name
        n_width = draw.textlength(node['name'], font=font_node_title)
        draw.text((x + (w - n_width)//2, y + 12), node['name'], fill=TEXT_MAIN, font=font_node_title)
        
        # Draw Subtitle
        sub_width = draw.textlength(node['sub'], font=font_node_sub)
        draw.text((x + (w - sub_width)//2, y + 36), node['sub'], fill=TEXT_MUTED, font=font_node_sub)

    # 5. Draw Packet (Moving dot)
    if packet_pos:
        px, py = packet_pos
        # Outer glow ring
        glow_color = (59, 130, 246, 60)
        if path_highlights['happy']:
            glow_color = (20, 184, 166, 60)
        elif path_highlights['esc']:
            glow_color = (245, 158, 11, 60)
            
        draw.ellipse([px - 14, py - 14, px + 14, py + 14], fill=glow_color)
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=TEXT_MAIN)

    # 6. Draw Code Details Sidebar (Lower Left Card)
    meta = STEPS.get(step_key, STEPS['input'])
    card_x, card_y, card_w, card_h = 100, 385, 510, 240
    draw.rounded_rectangle([card_x, card_y, card_x+card_w, card_y+card_h], radius=10, fill=PANEL_BG, outline=BORDER_ACTIVE if active_node else BORDER_NORMAL, width=2 if active_node else 1)
    
    draw.text((card_x + 20, card_y + 18), meta['title'], fill=TEXT_MAIN, font=font_section)
    
    # Active Files tag
    file_tag = f"Files: {meta['files']}"
    draw.text((card_x + 20, card_y + 44), file_tag, fill=(96, 165, 250, 255), font=font_node_sub)
    
    # Description
    desc_words = meta['desc'].split(' ')
    desc_lines = []
    curr_line = ""
    for w in desc_words:
        test_line = curr_line + (" " if curr_line else "") + w
        if draw.textlength(test_line, font=font_body) < (card_w - 40):
            curr_line = test_line
        else:
            desc_lines.append(curr_line)
            curr_line = w
    if curr_line:
        desc_lines.append(curr_line)
        
    dy = 68
    for line in desc_lines[:3]:
        draw.text((card_x + 20, card_y + dy), line, fill=TEXT_MUTED, font=font_body)
        dy += 16
        
    # Code snippet panel
    draw.rectangle([card_x + 20, card_y + 120, card_x + card_w - 20, card_y + card_h - 20], fill=(4, 6, 11, 255), outline=BORDER_NORMAL, width=1)
    code_lines = meta['code'].split('\n')
    cdy = 128
    for cline in code_lines:
        draw.text((card_x + 30, card_y + cdy), cline, fill=TEXT_CODE, font=font_code)
        cdy += 14

    # 7. Draw Pipeline Stats Panel (Lower Right Card)
    stats_x, stats_y, stats_w, stats_h = 670, 385, 510, 240
    draw.rounded_rectangle([stats_x, stats_y, stats_x+stats_w, stats_y+stats_h], radius=10, fill=PANEL_BG, outline=BORDER_NORMAL, width=1)
    draw.text((stats_x + 20, stats_y + 18), "Operational Performance Statistics", fill=TEXT_MAIN, font=font_section)
    
    # Draw stats details
    stats_lines = [
        "Time Constraints: Max 9 minutes Docker runtime budget",
        "Optimizations: Grouping & deduplication of identical prompts",
        "Robustness: Atomic writing to prevent results file corruption",
        "Local Engine: quantized Gemma-4-e2b GGUF running inside container",
        "External Escapes: Fireworks API (Kimi / Gemma-31b) with 120s timeout",
        "Fallback Algorithms: TextRank (summaries) / TextBlob (sentiment)"
    ]
    sdy = 50
    for sline in stats_lines:
        draw.text((stats_x + 20, stats_y + sdy), f"• {sline}", fill=TEXT_MUTED, font=font_body)
        sdy += 24

    # 8. Draw Status Bar at the bottom
    draw.rectangle([0, HEIGHT - 50, WIDTH, HEIGHT], fill=(15, 23, 42, 255))
    draw.line([(0, HEIGHT - 50), (WIDTH, HEIGHT - 50)], fill=BORDER_NORMAL, width=1)
    
    # Status green/amber indicator dot
    dot_color = (20, 184, 166, 255) if path_highlights['happy'] else (245, 158, 11, 255)
    draw.ellipse([40, HEIGHT - 30, 50, HEIGHT - 20], fill=dot_color)
    
    # Build a nice descriptive status string
    status_str = f"Status: Packet processing at {active_node.upper()} node."
    if active_node == 'output':
        status_str = "Status: Simulation complete. Results saved and background processes shutdown."
    draw.text((65, HEIGHT - 32), status_str, fill=TEXT_MAIN, font=font_body)

    # Save Frame
    os.makedirs(TEMP_DIR, exist_ok=True)
    img.save(os.path.join(TEMP_DIR, f"frame_{frame_num:03d}.png"))

def build_animation():
    print("Generating frame images...")
    
    # Scene 1: HAPPY PATH (0 to 59 frames)
    # Segments durations: 12 frames each (1.2 seconds)
    # Total frames: 60
    for f in range(60):
        node_statuses = {
            'input': 'normal', 'classifier': 'normal', 'localllm': 'normal', 
            'evaluator': 'normal', 'fallback': 'normal', 'output': 'normal'
        }
        path_highlights = {
            'happy': True, 'esc': False, 
            's1': False, 's2': False, 's3': False, 's4_happy': False, 
            's4_esc': False, 's5_esc': False
        }
        
        if f < 12:
            # Segment 1: input -> classifier
            active_node = 'input'
            step_key = 'input'
            t = f / 12.0
            packet_pos = interpolate_path(PATH_HAPPY_1, t)
            path_highlights['s1'] = True
            node_statuses['input'] = 'success'
        elif f < 24:
            # Segment 2: classifier -> localllm
            active_node = 'classifier'
            step_key = 'classifier'
            t = (f - 12) / 12.0
            packet_pos = interpolate_path(PATH_HAPPY_2, t)
            path_highlights['s2'] = True
            node_statuses['input'] = 'success'
            node_statuses['classifier'] = 'success'
        elif f < 36:
            # Segment 3: localllm -> evaluator
            active_node = 'localllm'
            step_key = 'localllm'
            t = (f - 24) / 12.0
            packet_pos = interpolate_path(PATH_HAPPY_3, t)
            path_highlights['s3'] = True
            node_statuses['input'] = 'success'
            node_statuses['classifier'] = 'success'
            node_statuses['localllm'] = 'success'
        elif f < 48:
            # Segment 4: evaluator -> output
            active_node = 'evaluator'
            step_key = 'evaluator'
            t = (f - 36) / 12.0
            packet_pos = interpolate_path(PATH_HAPPY_4, t)
            path_highlights['s4_happy'] = True
            node_statuses['input'] = 'success'
            node_statuses['classifier'] = 'success'
            node_statuses['localllm'] = 'success'
            node_statuses['evaluator'] = 'success'
        else:
            # Segment 5: Finished, packet at output
            active_node = 'output'
            step_key = 'output'
            packet_pos = PATH_HAPPY_4[-1]
            node_statuses['input'] = 'success'
            node_statuses['classifier'] = 'success'
            node_statuses['localllm'] = 'success'
            node_statuses['evaluator'] = 'success'
            node_statuses['output'] = 'success'

        draw_frame(f, active_node, packet_pos, node_statuses, "HAPPY PATH (LOCAL LLM PASS)", step_key, path_highlights)

    # Scene 2: ESCALATION PATH (60 to 139 frames)
    # Total frames: 80
    for f in range(60, 140):
        f_rel = f - 60
        node_statuses = {
            'input': 'normal', 'classifier': 'normal', 'localllm': 'normal', 
            'evaluator': 'normal', 'fallback': 'normal', 'output': 'normal'
        }
        path_highlights = {
            'happy': False, 'esc': True, 
            's1': False, 's2': False, 's3': False, 's4_happy': False, 
            's4_esc': False, 's5_esc': False
        }

        if f_rel < 12:
            # Segment 1: input -> classifier
            active_node = 'input'
            step_key = 'input'
            t = f_rel / 12.0
            packet_pos = interpolate_path(PATH_HAPPY_1, t)
            path_highlights['s1'] = True
            node_statuses['input'] = 'success'
        elif f_rel < 24:
            # Segment 2: classifier -> localllm
            active_node = 'classifier'
            step_key = 'classifier'
            t = (f_rel - 12) / 12.0
            packet_pos = interpolate_path(PATH_HAPPY_2, t)
            path_highlights['s2'] = True
            node_statuses['input'] = 'success'
            node_statuses['classifier'] = 'success'
        elif f_rel < 36:
            # Segment 3: localllm -> evaluator
            active_node = 'localllm'
            step_key = 'localllm'
            t = (f_rel - 24) / 12.0
            packet_pos = interpolate_path(PATH_HAPPY_3, t)
            path_highlights['s3'] = True
            node_statuses['input'] = 'success'
            node_statuses['classifier'] = 'success'
            # LLM starts to evaluate, but will fail
            node_statuses['localllm'] = 'warning'
        elif f_rel < 48:
            # Segment 4: evaluator -> fallback (failures highlighted)
            active_node = 'evaluator'
            step_key = 'evaluator'
            t = (f_rel - 36) / 12.0
            packet_pos = interpolate_path(PATH_ESC_4, t)
            path_highlights['s4_esc'] = True
            node_statuses['input'] = 'success'
            node_statuses['classifier'] = 'success'
            node_statuses['localllm'] = 'failed'
            node_statuses['evaluator'] = 'failed'
        elif f_rel < 64:
            # Segment 5: fallback -> output
            active_node = 'fallback'
            step_key = 'fallback'
            t = (f_rel - 48) / 16.0
            packet_pos = interpolate_path(PATH_ESC_5, t)
            path_highlights['s5_esc'] = True
            node_statuses['input'] = 'success'
            node_statuses['classifier'] = 'success'
            node_statuses['localllm'] = 'failed'
            node_statuses['evaluator'] = 'failed'
            node_statuses['fallback'] = 'success'
        else:
            # Segment 6: Finished, packet at output
            active_node = 'output'
            step_key = 'output'
            packet_pos = PATH_ESC_5[-1]
            node_statuses['input'] = 'success'
            node_statuses['classifier'] = 'success'
            node_statuses['localllm'] = 'failed'
            node_statuses['evaluator'] = 'failed'
            node_statuses['fallback'] = 'success'
            node_statuses['output'] = 'success'

        draw_frame(f, active_node, packet_pos, node_statuses, "ESCALATION PATH (LOCAL FAIL -> ESCALATE)", step_key, path_highlights)

    print(f"Generated {f+1} frames successfully.")
    
    # 9. Invoke FFMPEG
    print("Compiling video with ffmpeg...")
    cmd = [
        "ffmpeg", "-y",
        "-r", str(FPS),
        "-i", os.path.join(TEMP_DIR, "frame_%03d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        OUTPUT_VIDEO
    ]
    try:
        subprocess.run(cmd, check=True)
        print(f"Video compiled successfully at: {OUTPUT_VIDEO}")
        # Cleanup temp directory
        shutil.rmtree(TEMP_DIR)
        print("Cleaned up temporary frames directory.")
    except subprocess.CalledProcessError as e:
        print(f"Error compiling video: {e}")
        sys.exit(1)

if __name__ == '__main__':
    build_animation()
