
import json
import matplotlib.pyplot as plt
import os
import sys
from datetime import datetime

def parse_log_file(file_path):
    vehicles = {}  # {vehicle_id: {'timestamps': [], 'speeds': [], 'lons': [], 'lats': [], 'name': str}}
    
    print(f"Reading file: {file_path}")
    count = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            count += 1
            if not line.strip():
                continue
            
            try:
                record = json.loads(line)
                topic = record.get('topic', '')
                
                # We are interested in participant data variables
                if topic not in ['gq_participants_data', 'gq_participants_data_cushion', 'gq_participants_data_merge']:
                    continue
                
                payload = record.get('data', {})
                trajectories = payload.get('participantTrajectories', [])
                
                for traj in trajectories:
                    # We focus on the 'value' list which contains the actual snap shots
                    values = traj.get('value', [])
                    for val in values:
                        v_id = val.get('id')
                        v_name = val.get('name', f"Unknown-{v_id}")
                        
                        # Timestamps are in millis, sometimes string, sometimes int
                        ts = val.get('timestamp') 
                        if not ts: 
                            continue
                        try:
                            ts_val = float(ts) / 1000.0 # convert to seconds
                        except:
                            continue
                            
                        # Physics
                        lon = val.get('longitude')
                        lat = val.get('latitude')
                        speed = val.get('speed')
                        
                        # Initialize if new
                        if v_id not in vehicles:
                            # Translate known Chinese names to English
                            en_name = v_name
                            if "信息物理车" in v_name:
                                try:
                                    num = "".join(filter(str.isdigit, v_name))
                                    en_name = f"Cyber-Physical Vehicle {num}"
                                except:
                                    en_name = v_name.replace("信息物理车", "CPV-")
                            
                            vehicles[v_id] = {
                                'timestamps': [],
                                'speeds': [],
                                'lons': [],
                                'lats': [],
                                'name': en_name,
                                'source': traj.get('source', 'Unknown')
                            }
                        
                        # Append data
                        vehicles[v_id]['timestamps'].append(ts_val)
                        vehicles[v_id]['speeds'].append(speed)
                        vehicles[v_id]['lons'].append(lon)
                        vehicles[v_id]['lats'].append(lat)
                        
            except json.JSONDecodeError:
                continue
            except Exception as e:
                # print(f"Skipping line {count}: {e}")
                continue
                
    print(f"Processed {count} lines. Found {len(vehicles)} unique vehicles.")
    return vehicles

def plot_trajectory(vehicles, output_dir):
    # 1. Plot Combined (for reference)
    plt.figure(figsize=(10, 8))
    for v_id, data in vehicles.items():
        sorted_pairs = sorted(zip(data['timestamps'], data['lons'], data['lats']))
        if not sorted_pairs:
            continue
        _, lons, lats = zip(*sorted_pairs)
        plt.plot(lons, lats, marker='.', markersize=2, label=f"{data['name']} ({v_id})", alpha=0.5)
        plt.plot(lons[0], lats[0], 'g^', markersize=8)
        plt.plot(lons[-1], lats[-1], 'rs', markersize=8)

    plt.title("Vehicle Trajectories (Combined)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.legend()
    plt.grid(True)
    out_path_combined = os.path.join(output_dir, "vehicle_trajectory_map_combined.png")
    plt.savefig(out_path_combined)
    plt.close()
    print(f"Saved combined trajectory map to: {out_path_combined}")

    # 2. Plot Separate
    for v_id, data in vehicles.items():
        plt.figure(figsize=(10, 8))
        sorted_pairs = sorted(zip(data['timestamps'], data['lons'], data['lats']))
        if not sorted_pairs:
            plt.close()
            continue
        
        _, lons, lats = zip(*sorted_pairs)
        
        # Plot path
        plt.plot(lons, lats, marker='.', markersize=4, label=f"{data['name']}", color='blue')
        
        # Mark start and end with annotations
        plt.plot(lons[0], lats[0], 'g^', markersize=10, label='Start')
        plt.plot(lons[-1], lats[-1], 'rs', markersize=10, label='End')
        
        # Add labels to start/end for clarity in separate plots
        plt.text(lons[0], lats[0], 'Start', fontsize=9, verticalalignment='bottom')
        plt.text(lons[-1], lats[-1], 'End', fontsize=9, verticalalignment='bottom')

        plt.title(f"Trajectory: {data['name']} (ID: {v_id})")
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.legend()
        plt.grid(True)
        # Use equal aspect ratio to represent map correctly
        plt.axis('equal') 
        
        safe_name = "".join([c for c in data['name'] if c.isalnum() or c in (' ', '-', '_')]).strip()
        filename = f"vehicle_trajectory_{v_id}_{safe_name}.png"
        out_path = os.path.join(output_dir, filename)
        plt.savefig(out_path)
        print(f"Saved separate trajectory map to: {out_path}")
        plt.close()

def plot_speed(vehicles, output_dir):
    plt.figure(figsize=(12, 6))
    
    for v_id, data in vehicles.items():
        sorted_pairs = sorted(zip(data['timestamps'], data['speeds']))
        if not sorted_pairs:
            continue
            
        ts, speeds = zip(*sorted_pairs)
        # Normalize time to start from 0 for readability
        start_time = min(ts)
        rel_time = [t - start_time for t in ts]
        
        # Determine kilometers per hour or m/s? Log says ~20-25... likely m/s or km/h? 
        # Usually vehicle speed in such logs is km/h or m/s. 20-30 sounds like km/h for city driving, or very fast m/s (70-100km/h).
        # Given "车速引导", likely m/s (approx 70-90km/h) or km/h (slow).
        # Looking at previous logs, speed was ~15-25. Let's assume input is unit-agnostic and just label "Speed".
        
        plt.plot(rel_time, speeds, label=f"{data['name']} ({v_id})")

    plt.title("Vehicle Speed Profiles")
    plt.xlabel("Time (seconds from start)")
    plt.ylabel("Speed")
    plt.legend()
    plt.grid(True)
    
    out_path = os.path.join(output_dir, "vehicle_speed_profile.png")
    plt.savefig(out_path)
    print(f"Saved speed profile to: {out_path}")
    plt.close()

if __name__ == "__main__":
    # File to process
    log_file = r"D:\PycharmProjects\2026.01\车速引导 - 最终\车速引导 - 副本\ivcps_log_20260129_132214.jsonl"
    output_dir = os.path.dirname(log_file)
    
    if not os.path.exists(log_file):
        print(f"File not found: {log_file}")
        sys.exit(1)
        
    data = parse_log_file(log_file)
    
    if not data:
        print("No vehicle data found in log.")
    else:
        plot_trajectory(data, output_dir)
        plot_speed(data, output_dir)
        
        print("\nSummary of Vehicles Found:")
        for v_id, info in data.items():
            print(f" - ID: {v_id}, Name: {info['name']}, Source: {info['source']}, Points: {len(info['timestamps'])}")
