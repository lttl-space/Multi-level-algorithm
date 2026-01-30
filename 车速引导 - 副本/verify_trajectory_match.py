import os
import sys
import math
import json
import optparse
import xml.etree.ElementTree as ET
import statistics

# Check for SUMO_HOME
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    if tools not in sys.path:
        sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci
from sumolib import checkBinary
from trajectory_matcher import get_nearest_traffic_light_info

def get_options():
    opt_parser = optparse.OptionParser()
    opt_parser.add_option("--nogui", action="store_true",
                         default=False, help="run the commandline version of sumo")
    options, args = opt_parser.parse_args()
    return options

def _load_route_edges(route_xml_path: str, route_id: str = "bus_circle_route"):
    if not os.path.exists(route_xml_path):
        raise FileNotFoundError(f"Route file not found: {route_xml_path}")

    tree = ET.parse(route_xml_path)
    root = tree.getroot()

    for route in root.findall("route"):
        if route.get("id") != route_id:
            continue
        edges = route.get("edges", "")
        edge_list = [e for e in edges.split() if e]
        if edge_list:
            return edge_list
            
    # Fallback checking
    for fallback_id in ("circle_route", "bus_route"):
        for route in root.findall("route"):
            if route.get("id") == fallback_id:
                edges = route.get("edges", "")
                edge_list = [e for e in edges.split() if e]
                if edge_list:
                    return edge_list

    raise ValueError(f"Cannot find route '{route_id}' in {route_xml_path}")

def run():
    # Load original route
    project_dir = os.path.dirname(os.path.abspath(__file__))
    scenario_dir = os.path.join(project_dir, "taiheqiao")
    route_xml_path = os.path.join(scenario_dir, "guoqi.rou.xml")
    
    try:
        route_edges = _load_route_edges(route_xml_path)
    except Exception as e:
        print(f"Error loading route: {e}")
        return

    # Remove existing vehicles
    try:
        for v in traci.vehicle.getIDList():
            traci.vehicle.remove(v)
    except Exception:
        pass

    # Use the specific route exactly as requested
    strict_route_edges = [
        "E00", "E01", "E10", "E11", "E11.56", "E12", "E2", "E2.83", 
        "E26", "E3", "E4", "E5", "E6", "E6.70", "E7", "E8", "E9", "E90"
    ]
    
    loop_route_edges = strict_route_edges
    
    try:
        traci.route.add("generated_route", loop_route_edges)
    except traci.TraCIException as e:
        # Ignore if exists
        pass
    
    veh_id = "verify_bus"
    try:
        traci.vehicle.add(veh_id, "generated_route", typeID="bus", depart="0", departPos="0", departLane="best", departSpeed="max")
    except traci.TraCIException as e:
         print(f"Error adding vehicle: {e}")
         return
    
    print("Starting verification simulation...")
    
    start_edge = route_edges[0]
    
    # Statistics
    dist_errors = []
    id_matches = 0
    total_samples = 0
    no_match_count = 0 
    
    step = 0
    max_steps = 10000 
    
    while step < max_steps:
        traci.simulationStep()
        
        if veh_id in traci.vehicle.getIDList():
            # 1. Ground Truth
            x, y = traci.vehicle.getPosition(veh_id)
            lon, lat = traci.simulation.convertGeo(x, y, fromGeo=False)
            
            tls_info = traci.vehicle.getNextTLS(veh_id)
            gt_tl_id = None
            gt_tl_dist = None
            
            if tls_info:
                curr = tls_info[0]
                gt_tl_id = curr[0]
                gt_tl_dist = curr[2]
            
            # 2. Prediction from Trajectory Matching
            pred_dist, pred_tl_id = get_nearest_traffic_light_info(lat, lon, file_path="bus_trajectory_generated.jsonl")
            
            # 3. Compare (only if we have ground truth)
            # We match if both are present or both are None
            if gt_tl_id is not None and pred_tl_id is not None:
                total_samples += 1
                
                # Check ID match
                if gt_tl_id == pred_tl_id:
                    id_matches += 1
                
                # Check Distance Error
                diff = abs(gt_tl_dist - pred_dist)
                dist_errors.append(diff)
                
            elif gt_tl_id is None and pred_tl_id is None:
                # Both agree there is no traffic light ahead (e.g. at end of route)
                # We can count this as a match or ignoring it.
                # Let's count it as a correct "None" match for ID, but distance is undefined.
                # Usually we care about when there IS a traffic light.
                pass 
                
            else:
                # One has it, other doesn't
                total_samples += 1
                no_match_count += 1
                # ID mismatch effectively
            
            # Loop completion check
            curr_edge = traci.vehicle.getRoadID(veh_id)
            dist_travelled = traci.vehicle.getDistance(veh_id)
            if dist_travelled > 2000 and (curr_edge == start_edge or curr_edge == "E00"):
                print(f"Completed loop at step {step}")
                break
        
        step += 1
        
    print("\n--- Verification Results ---")
    print(f"Total Samples (where at least one source had a Traffic Light): {total_samples}")
    if total_samples > 0:
        match_rate = (id_matches / total_samples) * 100
        print(f"Traffic Light ID Match Rate: {match_rate:.2f}%")
        print(f"Mismatches (One had TL, other didn't OR IDs differed): {total_samples - id_matches}")
        
    if dist_errors:
        mean_err = statistics.mean(dist_errors)
        max_err = max(dist_errors)
        print(f"Distance Mean Absolute Error: {mean_err:.4f} meters")
        print(f"Distance Max Error: {max_err:.4f} meters")
    else:
        print("No distance comparisons were possible.")

if __name__ == "__main__":
    options = get_options()
    
    project_dir = os.path.dirname(os.path.abspath(__file__))
    sumocfg = os.path.join(project_dir, "taiheqiao", "guoqi.sumocfg")
    
    if options.nogui:
        sumoBinary = checkBinary('sumo')
    else:
        sumoBinary = checkBinary('sumo-gui')
        
    # use a random port to avoid conflicts? or standard start
    # We use basic traci.start which works fine.
    start_args = [sumoBinary, "-c", sumocfg, "--start", "--quit-on-end", "--step-length", "0.1"]
    
    traci.start(start_args)
    try:
        run()
    finally:
        traci.close()
