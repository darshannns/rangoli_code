#!/usr/bin/env python3
"""
Kaleidoscope Rangoli Decoder (Final Version - Corrected)

1. Finds scale bars using high-accuracy minAreaRect.
2. Uses bar position as the grid ANCHOR.
3. Uses bar size as the exact CELL size.
4. Decodes ALL tiles in the grid as message.
5. Uses a robust BINARY THRESHOLD (lines=0, bg=255).
6. Uses 8 independent sample points for 8 bits.
7. Uses a large 7x7 pixel sampling area.
8. CORRECTED check_pixel_area to use np.min() to find '0' (the line).
"""

import cv2
import numpy as np
import sys
import math
from typing import List, Tuple
import tkinter as tk
from tkinter import font as tkFont

# -----------------------------
# Part 1: Binary/Gray Code Helpers
# -----------------------------

# --- GRAY CODE FUNCTION REMOVED ---

def binary_str_to_text(binary_data: str) -> str:
    byte_list = []
    for i in range(0, len(binary_data), 8):
        byte = binary_data[i:i+8]
        if len(byte) < 8:
            continue
        try:
            byte_list.append(int(byte, 2))
        except ValueError:
            pass
    
    try:
        return bytearray(byte_list).decode('utf-8', errors='replace')
    except Exception as e:
        return f"[Error decoding: {e}]"

# -----------------------------
# Part 2: Image Decoding Logic
# -----------------------------

def check_pixel_area(roi: np.ndarray, p: Tuple[int, int]) -> bool:
    y, x = p
    # Now checks a 7x7 pixel area around the point (y, x)
    y_start, y_end = max(0, y-3), min(roi.shape[0], y+4) # y-3 to y+3 = 7 pixels
    x_start, x_end = max(0, x-3), min(roi.shape[1], x+4) # x-3 to x+3 = 7 pixels
    
    area = roi[y_start:y_end, x_start:x_end]
    
    # We check if the MIN pixel is 0 (a line hit)
    # The thresholded image has lines as 0 and background as 255
    if area.size > 0 and np.min(area) == 0:
        return True
    
    return False

def find_scale_bars_and_grid_anchor(img_color: np.ndarray, debug_img: np.ndarray) -> Tuple[float, float, int, int, int, int]:
    """
    Finds the two separate magenta scale bars in the top-left (Q-II)
    to get CELL width/height AND the grid's top-left (x,y) anchor.
    
    Uses minAreaRect for high-accuracy size.
    
    Returns (cell_w, cell_h, grid_x_start, grid_y_start, center_x, center_y)
    """
    print("Finding scale bars and grid anchor...")
    (h, w) = img_color.shape[:2]
    center_x, center_y = w // 2, h // 2
    
    hsv = cv2.cvtColor(img_color, cv2.COLOR_BGR2HSV)
    lower_magenta = np.array([140, 100, 100])
    upper_magenta = np.array([160, 255, 255])
    mask = cv2.inRange(hsv, lower_magenta, upper_magenta)
    
    # Focus on Quadrant II (top-left)
    mask[0:center_y, center_x:w] = 0    # Zero out Q-I
    mask[center_y:h, 0:w] = 0           # Zero out Q-III and Q-IV
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours or len(contours) < 2:
        print(f"Error: Could not find two scale bars (found {len(contours)}).")
        return 0, 0, 0, 0, center_x, center_y

    v_bar, h_bar = None, None
    v_contour, h_contour = None, None

    for c in contours:
        x, y, w_box, h_box = cv2.boundingRect(c)
        if w_box > h_box: # This is the horizontal bar
            h_bar = (x, y, w_box, h_box)
            h_contour = c
        elif h_box > w_box: # This is the vertical bar
            v_bar = (x, y, w_box, h_box)
            v_contour = c
            
    if v_bar is None or h_bar is None:
        print("Error: Found contours, but could not identify both H and V bars.")
        return 0, 0, 0, 0, center_x, center_y
        
    # --- High Accuracy Measurement ---
    # 1. Get the precise, rotated bounding box
    rect_h = cv2.minAreaRect(h_contour)
    rect_v = cv2.minAreaRect(v_contour)
    
    # 2. The (width, height) of this box are the true lengths
    (w_h, h_h) = rect_h[1] # (width, height) of horizontal bar
    (w_v, h_v) = rect_v[1] # (width, height) of vertical bar
    
    # The cell width is the *long* side of the H-bar
    cell_w = float(max(w_h, h_h))
    # The cell height is the *long* side of the V-bar
    cell_h = float(max(w_v, h_v))
    
    # 3. Get the ANCHOR point from the *upright* bounding box
    # This gives us the top-left most pixel of the grid.
    grid_x_start = h_bar[0] # Left edge of H-bar
    grid_y_start = v_bar[1] # Top edge of V-bar
    # --- End High Accuracy ---
    
    print(f"Found scale bars. Detected CELL size: {cell_w:.2f}w x {cell_h:.2f}h")
    print(f"Grid Anchor (top-left pixel) found at: ({grid_x_start}, {grid_y_start})")
    
    # Draw debug boxes
    cv2.rectangle(debug_img, (h_bar[0], h_bar[1]), (h_bar[0] + h_bar[2], h_bar[1] + h_bar[3]), (0, 255, 255), 2)
    cv2.rectangle(debug_img, (v_bar[0], v_bar[1]), (v_bar[0] + v_bar[2], v_bar[1] + v_bar[3]), (0, 255, 255), 2)
    
    return cell_w, cell_h, grid_x_start, grid_y_start, center_x, center_y


def decode_kaleidoscope_tile(tile_roi: np.ndarray, 
                           debug_img: np.ndarray, 
                           abs_tile_origin: Tuple[int, int]) -> List[int]:
    """
    Checks 8 independent points for 8 bits.
    """
    (ch, cw) = tile_roi.shape[:2]
    if ch < 10 or cw < 10:
        return [0] * 8
        
    bits = [0] * 8
    (abs_x_orig, abs_y_orig) = abs_tile_origin

    # --- NEW 8-POINT LOGIC ---
    # Points 0-3 are for OUTWARD arcs (bits 0-3)
    # Points 4-7 are for INWARD arcs (bits 4-7)
    points = {
        # Outward Points
        0: (int(ch*0.1), int(cw*0.9)), # NE_ON (Outward)
        1: (int(ch*0.9), int(cw*0.9)), # ES_ON (Outward)
        2: (int(ch*0.9), int(cw*0.1)), # SW_ON (Outward)
        3: (int(ch*0.1), int(cw*0.1)), # WN_ON (Outward)
        # Inward Points
        4: (int(ch*0.4), int(cw*0.6)), # NE_DIR (Inward)
        5: (int(ch*0.6), int(cw*0.6)), # ES_DIR (Inward)
        6: (int(ch*0.6), int(cw*0.4)), # SW_DIR (Inward)
        7: (int(ch*0.4), int(cw*0.4))  # WN_DIR (Inward)
    }
    
    # Loop 8 times, once for each bit
    for i in range(8):
        (ry, rx) = points[i]
        
        is_on = check_pixel_area(tile_roi, (ry, rx))
        
        # --- Draw Debug Dots ---
        color = (0, 255, 0) if is_on else (0, 0, 255) # Green if detected, Red if not
        abs_x_dot, abs_y_dot = abs_x_orig + rx, abs_y_orig + ry
        cv2.circle(debug_img, (abs_x_dot, abs_y_dot), 6, color, -1)
        # --- End Debug ---

        # --- Direct 1-to-1 Logic ---
        if is_on:
            bits[i] = 1
            
    return bits

def show_output_window(text_output: str):
    """
    Displays the final decoded text in a new Tkinter window.
    This function blocks until the user closes the window.
    """
    print("Displaying decoded text in a new window...")
    root = tk.Tk()
    root.title("Decoded Text Output")
    
    frame = tk.Frame(root, padx=10, pady=10)
    frame.pack(fill=tk.BOTH, expand=True)

    scrollbar = tk.Scrollbar(frame)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
    
    text_widget = tk.Text(frame, 
                          width=60, 
                          height=15, 
                          font=("Helvetica", 12), 
                          yscrollcommand=scrollbar.set,
                          wrap=tk.WORD)
    text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scrollbar.config(command=text_widget.yview)
    
    text_widget.insert(tk.END, text_output)
    text_widget.config(state="disabled") # Make it read-only
    
    root.mainloop()


def main():
    print("--- Kaleidoscope Rangoli Decoder (No Header) ---")
    image_path = input("Enter path to kaleidoscope image (e.g., rangoli_kaleidoscope_no_header.png): ")
    print(f"\nDecoding {image_path}...")
    
    img_color = cv2.imread(image_path)
    if img_color is None:
        print(f"Error: Could not load image from '{image_path}'")
        sys.exit(1)

    debug_img = img_color.copy() 
    
    # --- 1. Find Scale Bars, CELL size, & Grid Anchor ---
    cell_size_w, cell_size_h, grid_x_start, grid_y_start, center_x, center_y = find_scale_bars_and_grid_anchor(img_color, debug_img)
    if cell_size_w == 0 or cell_size_h == 0:
        sys.exit(1)
        
    # --- 2. Prep for Decoding ---
    gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    
    # --- THIS IS THE FIX ---
    # Use a simple binary threshold.
    # Anything 240 or darker (black/gray lines) becomes 0 (black).
    # Anything lighter than 240 (white bg) becomes 255 (white).
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
    # --- END FIX ---

    # This is the actual grid of data.
    grid_w = center_x - grid_x_start
    grid_h = center_y - grid_y_start
    grid_roi_thresh = thresh[grid_y_start:center_y, grid_x_start:center_x]
    
    cv2.rectangle(debug_img, (grid_x_start, grid_y_start), (center_x, center_y), (0, 255, 0), 2)
    
    # --- 3. Calculate Grid Dimensions ---
    R = int(round(grid_h / cell_size_h))
    C = int(round(grid_w / cell_size_w))
    num_segments_total = R * C
    
    # Use the measured cell size
    cell_w = cell_size_w
    cell_h = cell_size_h
    
    print(f"Calculated grid: {R} rows x {C} cols (Total {num_segments_total} tiles)")
    print(f"Using exact cell size: {cell_w:.2f}w x {cell_h:.2f}h")

    # --- 4. HEADER READING REMOVED ---
    
    # --- 5. Decode ALL Message Tiles ---
    print(f"Decoding all {num_segments_total} tiles...")
    decoded_binary_segments = [] # Changed name
    k = 0 
    
    for r in range(R):
        for c in range(C):
            
            tx0_rel = int(c * cell_w)
            ty0_rel = int(r * cell_h)
            
            # Ensure ROI slicing uses integers and stays in bounds
            y_end_roi = min(ty0_rel + int(cell_h), grid_h)
            x_end_roi = min(tx0_rel + int(cell_w), grid_w)
            tile_roi = grid_roi_thresh[ty0_rel:y_end_roi, tx0_rel:x_end_roi]
            
            abs_x_orig, abs_y_orig = grid_x_start + tx0_rel, grid_y_start + ty0_rel
            abs_x_end, abs_y_end = abs_x_orig + int(cell_w), abs_y_orig + int(cell_h)
            
            # Draw the blue box for the tile being decoded
            cv2.rectangle(debug_img, (abs_x_orig, abs_y_orig), (abs_x_end, abs_y_end), (255, 0, 0), 1)
            # Label it with its message number (0, 1, 2...)
            cv2.putText(debug_img, str(k), (abs_x_orig + 5, abs_y_orig + 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1, cv2.LINE_AA)

            # --- ADDING RED CROSSHAIRS FOR MESSAGE TILES ---
            mid_x = abs_x_orig + int(cell_w / 2)
            mid_y = abs_y_orig + int(cell_h / 2)
            cv2.line(debug_img, (mid_x, abs_y_orig), (mid_x, abs_y_end), (0, 0, 255), 1)
            cv2.line(debug_img, (abs_x_orig, mid_y), (abs_x_end, mid_y), (0, 0, 255), 1)

            # --- GRAY CODE REMOVED ---
            bits_lsb_first = decode_kaleidoscope_tile(tile_roi, debug_img, (abs_x_orig, abs_y_orig))
            binary_str = "".join(map(str, bits_lsb_first[::-1]))
            # --- END REMOVAL ---
            
            decoded_binary_segments.append(binary_str) # Append the raw binary string
            k += 1

    # --- 6. Final Report ---
    print(f"\n--- Decoding Results ({len(decoded_binary_segments)} tiles decoded) ---")
    all_binary_data = ""
    for i, binary_str in enumerate(decoded_binary_segments):
        # --- GRAY CODE REMOVED ---
        # The string is already binary, no conversion needed
        print(f"Tile {i:02d}: Binary='{binary_str}'")
        all_binary_data += binary_str
        # --- END REMOVAL ---
        
    decoded_text = binary_str_to_text(all_binary_data)
    
    print("\n---------------------------------")
    print(f"Decoded Text: {decoded_text}")
    print("---------------------------------")

    # --- 7. Show Debug Window ---
    print("\nShowing visual debug window...")
    cv2.imshow("Decoder Working - Q2 (No Header)", debug_img)
    cv2.imwrite("rangoli_kaleidoscope_decoding_debug.png", debug_img)
    print("Saved decoding debug image to 'rangoli_kaleidoscope_decoding_debug.png'")
    
    # --- 8. Show Final Output in New Window ---
    # This will block until the text window is closed.
    show_output_window(decoded_text)
    
    # Clean up all OpenCV windows after the text window is closed
    cv2.destroyAllWindows()
    print("Text window closed. Exiting.")


if __name__ == "__main__":
    main()