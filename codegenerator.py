#!/usr/bin/env python3
"""
Interactive Rangoli Generator (Corrected Logic)

Encodes 8 bits of data into 8 independent arcs:
- Bits 0-3 control the 4 OUTWARD arcs.
- Bits 4-7 control the 4 INWARD arcs.
(No Header, No Gray Code)
"""

# --- GUI IMPORTS ---
import tkinter as tk
from tkinter import font as tkFont

# --- RANGOLI ENGINE IMPORTS ---
import math
import sys
from typing import List, Tuple
import matplotlib.pyplot as plt

# -----------------------------
# Config (for the generated image)
# -----------------------------
CELL = 80             # cell size (can be non-square!)
MARGIN = 20           # Margin, must be > 0 for scale bars
LINE_W = 2.0          # line width
AXIS_W = 0.5          # Width of the X and Y axis lines
SAVE_PNG = True       # Save the PNG by default
SAVE_PATH = "rangoli_kaleidoscope_data.png" # Output file name
BG = "#ffffff"        # Pure white background
ARC_COLOR = "#000000"   # Pure black lines
AXIS_COLOR = "#aaaaaa"  # Light grey for axes
SCALE_COLOR = "#FF00FF" # Magenta - for the scale bars

# -----------------------------
# RANGOLI ENGINE
# -----------------------------

def text_to_binary(text: str) -> str:
    binary = ''.join(format(byte, '08b') for byte in text.encode('utf-8'))
    return binary

def binary_to_8bit_segments(binary_str: str) -> List[str]:
    if not binary_str:
        return ["00000000"]
    pad_len = ((len(binary_str) + 7) // 8) * 8
    binary_str = binary_str.zfill(pad_len)
    return [binary_str[i:i+8] for i in range(0, len(binary_str), 8)]

def grid_side(s: int) -> int:
    return math.ceil(math.sqrt(s))

def quad_bezier(p0, p1, p2, steps=48):
    pts = []
    for i in range(steps+1):
        t = i/steps
        u = 1.0 - t
        x = u*u*p0[0] + 2*u*t*p1[0] + t*t*p2[0]
        y = u*u*p0[1] + 2*u*t*p1[1] + t*t*p2[1]
        pts.append((x, y))
    return pts

def control_for_arc(a, b, center, curvature: float, arc_scale=0.75):
    ax, ay = a
    bx, by = b
    mx, my = (ax+bx)/2.0, (ay+by)/2.0
    vx, vy = (bx-ax), (by-ay)
    nx, ny = -vy, vx
    nv = math.hypot(nx, ny) or 1.0
    nx, ny = nx/nv, ny/nv
    cx, cy = center
    to_cx, to_cy = cx - mx, cy - my
    sgn = 1.0 if (nx*to_cx + ny*to_cy) >= 0 else -1.0
    k = (curvature - 0.5) * 2.0
    base = arc_scale * 0.55 * math.hypot(vx, vy)
    mag = base * (abs(k))
    direction = sgn if k >= 0 else -sgn
    return (mx + nx * direction * mag, my + ny * direction * mag)

def draw_tile_kaleidoscope(ax, x0_base: float, y0_base: float, byte: str):
    x1_base, y1_base = x0_base + CELL, y0_base + CELL
    cx_base, cy_base = (x0_base + x1_base)/2.0, (y0_base + y1_base)/2.0
    N_base, E_base, S_base, W_base = (cx_base, y1_base), (x1_base, cy_base), (cx_base, y0_base), (x0_base, cy_base)
    
    bits = byte.zfill(8)
    b = bits[::-1] # LSB-first. b[0] is Bit 0.
    rim_pairs_base = [(N_base, E_base), (E_base, S_base), (S_base, W_base), (W_base, N_base)]
    
    curves_to_plot = []
    
    # --- NEW CORRECTED LOGIC ---
    # Loop 4 times, one for each quadrant (NE, ES, SW, WN)
    for i in range(4):
        a, d = rim_pairs_base[i]
        
        # Check Bit 0-3 for OUTWARD arc
        if b[i] == "1":
            p1_out = control_for_arc(a, d, (cx_base, cy_base), 0.0, arc_scale=1.0)
            pts_out = quad_bezier(a, p1_out, d, steps=60)
            curves_to_plot.append(pts_out)
            
        # Check Bit 4-7 for INWARD arc
        if b[i+4] == "1":
            p1_in = control_for_arc(a, d, (cx_base, cy_base), 1.0, arc_scale=1.0)
            pts_in = quad_bezier(a, p1_in, d, steps=60)
            curves_to_plot.append(pts_in)
    # --- END CORRECTED LOGIC ---

    for pts_qii in curves_to_plot:
        x_qii = [p[0] for p in pts_qii]
        y_qii = [p[1] for p in pts_qii]
        
        x_qi = [-p[0] for p in pts_qii]
        y_qi = [p[1] for p in pts_qii]
        x_qiii = [p[0] for p in pts_qii]
        y_qiii = [-p[1] for p in pts_qii]
        x_qiv = [-p[0] for p in pts_qii]
        y_qiv = [-p[1] for p in pts_qii]
        
        ax.plot(x_qi, y_qi, lw=LINE_W, color=ARC_COLOR)
        ax.plot(x_qii, y_qii, lw=LINE_W, color=ARC_COLOR)
        ax.plot(x_qiii, y_qiii, lw=LINE_W, color=ARC_COLOR)
        ax.plot(x_qiv, y_qiv, lw=LINE_W, color=ARC_COLOR)

def render_grid(bytes_seq: List[str]):
    s = len(bytes_seq)
    R = math.ceil(math.sqrt(s))
    
    W_quad = R*CELL
    H_quad = R*CELL
    W_total = 2*W_quad + 2*MARGIN
    H_total = 2*H_quad + 2*MARGIN
    
    fig, ax = plt.subplots(figsize=(W_total/90, H_total/90), dpi=90)
    ax.set_facecolor(BG)
    fig.patch.set_facecolor(BG)

    k = 0
    for r in range(R):
        for c in range(R):
            x0_base = -W_quad + c*CELL
            y0_base = H_quad - (r+1)*CELL 
            
            if k < s:
                draw_tile_kaleidoscope(ax, x0_base, y0_base, bytes_seq[k])
            k += 1

    # --- Draw TWO Separate Scale Bars ---
    scale_x_v = -W_quad - (MARGIN / 2)
    scale_y_top = H_quad
    scale_y_bottom = H_quad - CELL
    ax.plot([scale_x_v, scale_x_v], [scale_y_top, scale_y_bottom], 
            color=SCALE_COLOR, lw=LINE_W * 2, solid_capstyle="butt")

    scale_y_h = H_quad + (MARGIN / 2)
    scale_x_left = -W_quad
    scale_x_right = -W_quad + CELL
    ax.plot([scale_x_left, scale_x_right], [scale_y_h, scale_y_h],
            color=SCALE_COLOR, lw=LINE_W * 2, solid_capstyle="butt")

    ax.set_xlim(-W_quad - MARGIN, W_quad + MARGIN)
    ax.set_ylim(-H_quad - MARGIN, H_quad + MARGIN)
    ax.set_aspect('equal', adjustable='box')
    
    ax.axhline(0, color=AXIS_COLOR, lw=AXIS_W, zorder=0)
    ax.axvline(0, color=AXIS_COLOR, lw=AXIS_W, zorder=0)

    ax.axis("off")
    plt.tight_layout(pad=0.1)

    if SAVE_PNG:
        print(f"Saving to {SAVE_PATH}...")
        plt.savefig(SAVE_PATH, dpi=200, bbox_inches="tight", facecolor=BG)
    
    plt.show() 
    plt.close(fig) 

# -----------------------------
# GUI Application Logic
# -----------------------------

def on_generate_click():
    text_input = text_entry.get()
    
    if not text_input:
        status_label.config(text="Please enter some text.", fg="red")
        return

    status_label.config(text="Generating...", fg="blue")
    root.update_idletasks() 

    try:
        binary_str = text_to_binary(text_input)
        final_segments = binary_to_8bit_segments(binary_str)
        
        render_grid(final_segments) 
        
        status_label.config(text=f"Success! ({len(final_segments)}) tiles saved.", fg="green")
    
    except Exception as e:
        status_label.config(text=f"Error: {e}", fg="red")

# -----------------------------
# Main: Create the GUI
# -----------------------------
if __name__ == "__main__":
    
    root = tk.Tk()
    root.title("Interactive Rangoli (No Header)")
    root.geometry("450x240") 

    default_font = tkFont.nametofont("TkDefaultFont")
    default_font.configure(family="Helvetica", size=11)
    
    frame = tk.Frame(root, padx=20, pady=20)
    frame.pack(expand=True, fill="both")

    label_text = tk.Label(frame, text="Enter Your Text:")
    label_text.pack(pady=(0, 5))
    
    text_entry = tk.Entry(frame, width=50, font=("Helvetica", 12))
    text_entry.pack(pady=5, ipady=4)

    generate_button = tk.Button(
        frame, text="Generate Image", font=("Helvetica", 12, "bold"),
        bg="#4CAF50", fg="white", command=on_generate_click
    )
    generate_button.pack(pady=30, ipady=5, ipadx=10)

    status_label = tk.Label(frame, text="Ready.", font=("Helvetica", 10), fg="#333")
    status_label.pack()

    root.mainloop()