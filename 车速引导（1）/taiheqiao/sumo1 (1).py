import os
import sys
import time
import math
import subprocess
import random
import traceback
import xml.etree.ElementTree as ET

# Attempt to import the TraCI library from SUMO_HOME
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
    import traci
else:
    sys.exit("Please declare the environment variable 'SUMO_HOME'")


class SumoSimulation:
    """
    Manages a pure SUMO simulation, handling vehicle spawning, control, and data logging.
    This class is an adaptation of the original CARLA-SUMO logic, refactored for SUMO-only execution.
    """

    def __init__(self, sumocfg_path, step_length=0.1, bus_spawn_edges=['-E80', '-E26', '-E33']):
        self.sumo_process = None
        self.step_length = step_length
        self.bus_spawn_edges = bus_spawn_edges
        self.bus_ids = [f"bus_{i}" for i in range(len(bus_spawn_edges))]

        # Simulation data structures
        self.bus_stops = {}
        self.bus_stop_states = {}
        self.active_bus_routes = {}

        # Start SUMO GUI as a subprocess
        self._start_sumo(sumocfg_path)

        # Initialize simulation elements
        self.main_route_definition = ['E01', 'E10', 'E11', 'E11.56', 'E12', 'E2', 'E2.83', 'E26', 'E3', 'E4', 'E5',
                                      'E6', 'E6.70', 'E7', 'E8', 'E9', 'E00']
        self.initialize_bus_stops("taiheqiao.add.xml")
        self.spawn_background_vehicles(25)
        self.spawn_buses()

        print("\n✅ Pure SUMO Simulation Initialized.")
        print("Buses are controlled by this script.")
        print("Press Ctrl+C in this terminal to stop the simulation.")

    def _start_sumo(self, sumocfg_path):
        """Starts the SUMO GUI subprocess and establishes a TraCI connection."""
        print("🚀 Launching SUMO GUI...")
        sumo_port = random.randint(8800, 8900)  # Use a random port to avoid conflicts
        sumo_cmd = [
            "sumo-gui",
            "-c", sumocfg_path,
            "--step-length", str(self.step_length),
            "--remote-port", str(sumo_port),
            "--num-clients", "1",
            "--start"
        ]
        try:
            self.sumo_process = subprocess.Popen(sumo_cmd)
            time.sleep(5.0)  # Wait for SUMO GUI to initialize
            traci.init(port=sumo_port)
            print(f"✅ Successfully connected to SUMO on port {sumo_port}.")
        except Exception as e:
            print(f"❌ Failed to launch SUMO or connect via TraCI: {e}")
            sys.exit(1)

    def spawn_background_vehicles(self, num_vehicles=20):
        """Spawns random background traffic in SUMO."""
        print(f"🚗 Spawning {num_vehicles} background vehicles...")
        possible_start_edges = ["E11", "-E26", "-E6", "E13", "E17"]
        destination_edge = "-E0.244"
        spawn_count = 0

        # Define a standard vehicle type if it doesn't exist
        if "DEFAULT_VEHTYPE" not in traci.vehicletype.getIDList():
            traci.vehicletype.add("DEFAULT_VEHTYPE", "passenger")

        for i in range(num_vehicles):
            vehicle_id = f"bg_{i}"
            route_id = f"route_{vehicle_id}"
            start_edge = random.choice(possible_start_edges)
            try:
                # Find a valid route
                route_edges = traci.simulation.findRoute(fromEdge=start_edge, toEdge=destination_edge)
                if not route_edges.edges:
                    continue

                # Add route and vehicle
                traci.route.add(route_id, route_edges.edges)
                traci.vehicle.add(vehicle_id, route_id, departSpeed="random", departPos="random_free")
                traci.vehicle.setMaxSpeed(vehicle_id, 15)  # Approx 54 km/h
                spawn_count += 1
            except traci.exceptions.TraCIException:
                # This can happen if a route is not found, which is normal.
                continue
        print(f"   -> Successfully added {spawn_count} background vehicles.")

    def spawn_buses(self):
        """Spawns and configures buses in SUMO."""
        print(f"🚌 Spawning {len(self.bus_ids)} buses...")
        try:
            # Define a bus vehicle type if it doesn't exist
            if "bus_type" not in traci.vehicletype.getIDList():
                traci.vehicletype.add("bus_type", "bus")
                traci.vehicletype.setLength("bus_type", 12.0)
                traci.vehicletype.setColor("bus_type", (255, 0, 0, 255))  # Red

            for bus_id, spawn_edge in zip(self.bus_ids, self.bus_spawn_edges):
                try:
                    # Create a circular route starting from the spawn edge
                    start_index = self.main_route_definition.index(spawn_edge)
                    path_after_spawn = self.main_route_definition[start_index:]
                    path_before_spawn = self.main_route_definition[:start_index]
                    route_edges = path_after_spawn + path_before_spawn

                    route_id = f"route_{bus_id}"
                    self.active_bus_routes[bus_id] = route_edges
                    traci.route.add(route_id, route_edges)

                    # Add the bus to the simulation
                    traci.vehicle.add(bus_id, route_id, typeID="bus_type")

                    # Disable SUMO's default lane changing and speed control for buses
                    traci.vehicle.setSpeedMode(bus_id, 0)
                    traci.vehicle.setLaneChangeMode(bus_id, 0)

                    print(f"   -> Spawned bus '{bus_id}' on edge '{spawn_edge}'.")

                except (ValueError, traci.exceptions.TraCIException) as e:
                    print(f"   -> ⚠️  Could not spawn bus '{bus_id}' on edge '{spawn_edge}': {e}")
        except Exception as e:
            print(f"   -> ❌ An error occurred while spawning buses: {e}")

    def initialize_bus_stops(self, add_xml_path):
        """Loads bus stop locations from a SUMO additional file."""
        print(f"🅿️  Loading bus stop information from '{add_xml_path}'...")
        if not os.path.exists(add_xml_path):
            print(f"   -> ⚠️  Warning: Bus stop file not found: {add_xml_path}. Bus stop logic will be disabled.")
            return

        try:
            tree = ET.parse(add_xml_path)
            root = tree.getroot()
            for bus_stop in root.findall('busStop'):
                stop_id = bus_stop.get('id')
                lane_id = bus_stop.get('lane')
                start_pos = float(bus_stop.get('startPos'))
                end_pos = float(bus_stop.get('endPos'))
                center_pos_on_lane = (start_pos + end_pos) / 2.0

                # Get the world coordinates of the bus stop
                shape = traci.lane.getShape(lane_id)
                if len(shape) < 2: continue

                # Find position along the lane shape
                lane_len = traci.lane.getLength(lane_id)
                abs_pos = traci.simulation.convert2D(lane_id, center_pos_on_lane, 0)

                self.bus_stops[stop_id] = {
                    'lane': lane_id,
                    'centerPos': center_pos_on_lane,
                    'sumo_coords': abs_pos
                }
            print(f"   -> Successfully loaded {len(self.bus_stops)} bus stops.")
        except Exception as e:
            print(f"   -> ❌ Error parsing bus stop file: {e}")
            traceback.print_exc()

    def get_all_vehicle_info_from_sumo(self):
        """Gathers detailed information for all active vehicles directly from SUMO."""
        vehicle_infos = {}
        all_sumo_vehicles = traci.vehicle.getIDList()

        for veh_id in all_sumo_vehicles:
            try:
                pos = traci.vehicle.getPosition(veh_id)
                speed = traci.vehicle.getSpeed(veh_id)
                road_id = traci.vehicle.getRoadID(veh_id)

                info = {
                    'id': veh_id,
                    'position': {'x': pos[0], 'y': pos[1]},
                    'velocity': {'magnitude': speed},
                    'road_id': road_id,
                    'is_bus': veh_id.startswith('bus_')
                }

                # Get traffic light info
                tl_data = traci.vehicle.getNextTLS(veh_id)
                if tl_data:
                    tl_id, tl_state, tl_dist, _ = tl_data[0]
                    info['traffic_light'] = {
                        'id': tl_id,
                        'state': tl_state,
                        'distance': tl_dist
                    }
                else:
                    info['traffic_light'] = {'id': None, 'state': 'g', 'distance': float('inf')}

                # Get front vehicle info
                leader_data = traci.vehicle.getLeader(veh_id, dist=0.0)
                if leader_data:
                    leader_id, leader_dist = leader_data
                    info['front_vehicle'] = {
                        'id': leader_id,
                        'distance': leader_dist,
                        'speed': traci.vehicle.getSpeed(leader_id)
                    }
                else:
                    info['front_vehicle'] = {'id': None, 'distance': float('inf'), 'speed': 0}

                vehicle_infos[veh_id] = info
            except traci.exceptions.TraCIException:
                # Vehicle might have just been removed from the simulation
                continue
        return vehicle_infos

    def check_bus_stop_logic(self, bus_id, bus_info):
        """
        Checks if a bus is near a stop and manages its state (approaching, waiting, leaving).
        Returns a target speed (in m/s) if special control is needed, otherwise returns None.
        """
        bus_pos = (bus_info['position']['x'], bus_info['position']['y'])
        current_time = traci.simulation.getTime()

        if bus_id not in self.bus_stop_states:
            self.bus_stop_states[bus_id] = {'state': 'normal', 'last_stop_time': 0}

        bus_state = self.bus_stop_states[bus_id]

        # Find the closest bus stop
        closest_stop_id, min_dist = None, float('inf')
        for stop_id, stop_info in self.bus_stops.items():
            dist = math.sqrt(
                (bus_pos[0] - stop_info['sumo_coords'][0]) ** 2 + (bus_pos[1] - stop_info['sumo_coords'][1]) ** 2)
            if dist < min_dist:
                min_dist = dist
                closest_stop_id = stop_id

        # State machine for bus stop behavior
        state = bus_state['state']

        if state == 'normal':
            # Check if we should start approaching a stop
            if closest_stop_id and min_dist < 15.0 and (current_time - bus_state.get('last_stop_time', 0) > 30.0):
                bus_state['state'] = 'approaching'
                bus_state['target_stop'] = closest_stop_id
                print(f"🚌 Bus {bus_id} approaching stop {closest_stop_id} (dist: {min_dist:.1f}m)")

        elif state == 'approaching':
            if closest_stop_id == bus_state['target_stop']:
                if min_dist < 2.0:
                    bus_state['state'] = 'waiting'
                    bus_state['wait_start_time'] = current_time
                    print(f"🛑 Bus {bus_id} arrived at stop. Waiting for 10s.")
                    return 0.0  # Hard stop
                elif min_dist < 8.0:
                    return 2.78  # Slow down to 10 km/h
            else:  # Bus passed the stop or target is lost
                bus_state['state'] = 'normal'

        elif state == 'waiting':
            if current_time - bus_state['wait_start_time'] >= 10.0:
                bus_state['state'] = 'leaving'
                bus_state['last_stop_time'] = current_time
                print(f"🟢 Bus {bus_id} leaving stop {bus_state['target_stop']}.")
            else:
                return 0.0  # Continue waiting

        elif state == 'leaving':
            if not closest_stop_id or min_dist > 5.0:
                bus_state['state'] = 'normal'
                bus_state['target_stop'] = None

        return None  # No special speed control needed

    def simplified_speed_guidance(self, current_speed, dist_to_light, light_state, fv_dist, fv_speed):
        """A simplified speed guidance logic to replace the external interface."""
        # Safety stop for red light
        if 'r' in light_state.lower() and dist_to_light < 30.0:
            # Simple braking logic: target speed should decrease as we get closer
            target_speed = max(0, (dist_to_light - 5) / 25 * 13.89)  # 13.89 m/s = 50 km/h
            return target_speed

        # Safety distance from front vehicle (simple version of ACC)
        if fv_dist < 20.0:
            # Try to match front vehicle's speed, but keep a safe buffer
            safe_dist = 5 + current_speed * 1.0  # 1.0 second headway + 5m buffer
            if fv_dist < safe_dist:
                return max(0, current_speed - 2.0)  # Decelerate

        return 13.89  # Default target speed: 50 km/h (13.89 m/s)

    def step(self):
        """
        Executes a single step of the simulation, including TraCI step,
        data retrieval, and vehicle control logic.
        """
        traci.simulationStep()

        all_vehicles = self.get_all_vehicle_info_from_sumo()

        for bus_id in self.bus_ids:
            if bus_id not in all_vehicles:
                continue

            bus_info = all_vehicles[bus_id]

            # --- Control Logic Priority ---
            # 1. Bus Stop Control (Highest Priority)
            stop_speed = self.check_bus_stop_logic(bus_id, bus_info)
            if stop_speed is not None:
                traci.vehicle.setSpeed(bus_id, stop_speed)
                continue

            # 2. General Speed Guidance
            fv = bus_info['front_vehicle']
            tl = bus_info['traffic_light']

            recommended_speed_ms = self.simplified_speed_guidance(
                current_speed=bus_info['velocity']['magnitude'],
                dist_to_light=tl['distance'],
                light_state=tl['state'],
                fv_dist=fv['distance'],
                fv_speed=fv['speed']
            )

            # Apply final speed to the bus in SUMO
            traci.vehicle.setSpeed(bus_id, recommended_speed_ms)

    def close(self):
        """Closes the TraCI connection and terminates the SUMO process."""
        print("\nSimulation ending. Closing SUMO connection...")
        if self.sumo_process:
            try:
                traci.close()
            except traci.exceptions.TraCIException:
                # TraCI might already be closed if SUMO was shut down manually
                pass
            self.sumo_process.terminate()
            print("SUMO process terminated.")


def main():
    """Main function to initialize and run the simulation."""
    # Assume the SUMO configuration file is in the same directory as the script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sumocfg_file = os.path.join(current_dir, "guoqi.sumocfg")

    if not os.path.exists(sumocfg_file):
        print(f"❌ Error: SUMO config file not found at '{sumocfg_file}'")
        print("Please make sure the script is in the same directory as your SUMO project files.")
        return

    sim = None
    frame_count = 0
    try:
        sim = SumoSimulation(sumocfg_path=sumocfg_file)

        # 主循环
        while traci.simulation.getMinExpectedNumber() > 0:
            frame_count += 1

            # --- 新增代码：开始计时 ---
            start_time = time.perf_counter()

            # 执行一帧仿真
            sim.step()

            # --- 新增代码：结束计时并打印耗时 ---
            end_time = time.perf_counter()
            duration_ms = (end_time - start_time) * 1000  # 转换为毫秒

            # 打印当前帧号和处理该帧所花费的真实时间
            print(f"Frame: {frame_count}, Processing Time: {duration_ms:.2f} ms")

            # 原有的延时可以保留，以控制循环频率，也可以移除以全速运行
            # time.sleep(0.05)

    except KeyboardInterrupt:
        print("\n🛑 Simulation interrupted by user.")
    except Exception as e:
        print(f"\n❌ An unexpected error occurred: {e}")
        traceback.print_exc()
    finally:
        if sim:
            sim.close()
        print("Simulation closed.")


if __name__ == '__main__':
    main()