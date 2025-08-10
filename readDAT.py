import numpy as np
import matplotlib.pyplot as plt

# ======================================================================
# USER CONFIGURATION (EDIT THIS SECTION AS NEEDED)
# ======================================================================

# Set global font settings
plt.rcParams['font.family'] = 'calibri'
plt.rcParams['font.size'] = 30
plt.rcParams['axes.titlesize'] = 30
plt.rcParams['axes.labelsize'] = 30
plt.rcParams['xtick.labelsize'] = 30
plt.rcParams['ytick.labelsize'] = 30
plt.rcParams['legend.fontsize'] = 30
plt.grid(False)

# --- Input Files ---
DAT_FILES = [
    r"C:\Users\GOPAL\Downloads\BSF_obj69point7\R1_objectat69point7.dat",  # File 1
    r"C:\Users\GOPAL\Downloads\BPF_obj69point7\r1_30mm_bpf.dat",  # File 2
    r"C:\Users\GOPAL\Downloads\BSF_obj69point7\r1_30mm_bsf.dat"   # File 3
]

# --- Plot Customization ---
PLOT_COLORS = ['black', 'red', 'green']  # Line colors (black, red, green)
PLOT_LABELS = ['Object Profile', 'BPF', 'BSF']  # Legend labels
PLOT_TITLE = "Range Profile"
X_AXIS_LIMIT = (0, 1)  # Range (meters) to display
Y_AXIS_LABEL = "Magnitude (dB)"
GRID_ENABLED = True

# --- Radar Configuration ---
RANGE_RESOLUTION = 0.0436  # meters/bin (from .cfg file)

# ======================================================================
# RADAR DATA PROCESSING (DO NOT MODIFY BELOW UNLESS NECESSARY)
# ======================================================================

# Constants for parsing TI mmWave radar data
MAGIC_WORD = np.array([2, 1, 4, 3, 6, 5, 8, 7], dtype=np.uint8)
WORD_SIZE = np.array([1, 256, 65536, 16777216], dtype=np.uint32)
TLV_TYPE_RANGE_PROFILE = 2  # MMWDEMO_UART_MSG_RANGE_PROFILE

def parse_radar_file(file_path):
    """Reads a .dat file and extracts all range profiles."""
    with open(file_path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)

    # Find packet starts using magic word
    packet_starts = []
    possible_starts = np.where(data == MAGIC_WORD[0])[0]
    for idx in possible_starts:
        if np.array_equal(data[idx:idx+8], MAGIC_WORD):
            packet_starts.append(idx)

    range_profiles = []
    for start in packet_starts:
        idx = start + 8  # Skip magic word

        # Parse header (unused variables are discarded)
        _ = np.dot(data[idx:idx+4], WORD_SIZE); idx += 4  # version
        _ = np.dot(data[idx:idx+4], WORD_SIZE); idx += 4  # total_packet_len
        _ = np.dot(data[idx:idx+4], WORD_SIZE); idx += 4  # platform
        _ = np.dot(data[idx:idx+4], WORD_SIZE); idx += 4  # frame_num
        _ = np.dot(data[idx:idx+4], WORD_SIZE); idx += 4  # time_cpu
        _ = np.dot(data[idx:idx+4], WORD_SIZE); idx += 4  # num_detected_obj
        num_tlvs = np.dot(data[idx:idx+4], WORD_SIZE); idx += 4
        _ = np.dot(data[idx:idx+4], WORD_SIZE); idx += 4  # subframe_num

        # Parse TLVs
        for _ in range(num_tlvs):
            tlv_type = np.dot(data[idx:idx+4], WORD_SIZE); idx += 4
            tlv_length = np.dot(data[idx:idx+4], WORD_SIZE); idx += 4

            if tlv_type == TLV_TYPE_RANGE_PROFILE:
                rp = data[idx:idx+tlv_length].view(np.uint16)
                range_profiles.append(rp)

            idx += tlv_length

    return range_profiles

def average_range_profiles(profiles):
    """Averages range profiles after truncating to the shortest length."""
    if not profiles:
        return None
    min_len = min(len(rp) for rp in profiles)
    truncated = [rp[:min_len] for rp in profiles]
    return np.mean(truncated, axis=0)

def find_peaks_between(x_data, y_data, x_min, x_max):
    """Find peaks within a specific x-axis range"""
    # Get indices within the specified range
    mask = (x_data >= x_min) & (x_data <= x_max)
    x_subset = x_data[mask]
    y_subset = y_data[mask]
    
    # Find local maxima (simple difference method)
    peaks = []
    for i in range(1, len(y_subset)-1):
        if y_subset[i] > y_subset[i-1] and y_subset[i] > y_subset[i+1]:
            peaks.append((x_subset[i], y_subset[i]))
    
    return peaks

# ======================================================================
# ENHANCED PLOTTING WITH IMPROVED PEAK ANNOTATIONS
# ======================================================================

plt.figure(figsize=(12, 10))

# First pass: collect all data for peak analysis
all_data = []
for file_idx, file_path in enumerate(DAT_FILES):
    profiles = parse_radar_file(file_path)
    if profiles:
        avg_profile = average_range_profiles(profiles)
        x_axis = np.arange(len(avg_profile)) * RANGE_RESOLUTION
        y_axis = 20 * np.log10(avg_profile + 1e-6)  # dB scale
        all_data.append((x_axis, y_axis, PLOT_COLORS[file_idx], PLOT_LABELS[file_idx]))
    else:
        print(f"⚠️ No valid range profiles in {file_path}")

# Find peaks in the black line (Object Profile)
peaks = []
if len(all_data) > 0 and all_data[0][2] == 'black':  # First line is black
    x_axis, y_axis, _, _ = all_data[0]
    peaks = find_peaks_between(x_axis, y_axis, 0.5, 1.0)

# Second pass: plot all data and add enhanced annotations
for x_axis, y_axis, color, label in all_data:
    line = plt.plot(x_axis, y_axis, color=color, label=label, linewidth=3)

# Add peak annotations with no text overlap
if peaks:
    # Get plot limits for text positioning
    y_min, y_max = plt.ylim()
    y_range = y_max - y_min
    
    for peak_idx, (x_peak, y_peak) in enumerate(peaks):
        # Draw dotted vertical line at peak position
        plt.axvline(x=x_peak, color='black', linestyle=':', linewidth=2, alpha=0.7)
        
        # Find y-values for all curves at this x_peak
        curve_values = []
        for i, (xd, yd, col, lbl) in enumerate(all_data):
            # Find closest x point
            idx = np.argmin(np.abs(xd - x_peak))
            y_value = yd[idx]
            curve_values.append((y_value, col, lbl, i))
            
            # Plot marker
            plt.plot(x_peak, y_value, 'o', color=col, markersize=8, 
                    markeredgecolor='white', markeredgewidth=1)
        
        # Sort curve values by magnitude for consistent positioning
        curve_values.sort(key=lambda x: x[0], reverse=True)
        
        # Calculate non-overlapping text positions
        text_positions = []
        min_text_spacing = y_range * 0.06  # Minimum spacing between text labels
        
        for j, (y_value, col, lbl, orig_idx) in enumerate(curve_values):
            # Start with the actual y-value position
            proposed_y = y_value
            
            # Check for overlap with previously placed text
            while any(abs(proposed_y - existing_y) < min_text_spacing for existing_y in text_positions):
                if j % 2 == 0:  # Alternate direction for better spread
                    proposed_y += min_text_spacing * 0.7
                else:
                    proposed_y -= min_text_spacing * 0.7
            
            # Keep within plot bounds
            proposed_y = max(y_min + min_text_spacing, min(y_max - min_text_spacing, proposed_y))
            text_positions.append(proposed_y)
            
            # Add power level text without boxes
            plt.text(x_peak + 0.015, proposed_y, f'{y_value:.1f} dB', 
                    ha='left', va='center', color=col, fontsize=30, weight='bold')

# Add plot decorations
plt.title(PLOT_TITLE)
plt.xlabel("Range (m)")
plt.xlim(*X_AXIS_LIMIT)
plt.ylabel(Y_AXIS_LABEL)
plt.grid(False)
plt.legend(loc='lower left')

plt.tight_layout()  # Prevent label clipping
plt.show()