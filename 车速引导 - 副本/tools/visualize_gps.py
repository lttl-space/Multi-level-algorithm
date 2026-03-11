
import os
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Ensure sumolib is available
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    if tools not in sys.path:
        sys.path.append(tools)
    import sumolib
else:
    raise ImportError("SUMO_HOME environment variable is not set.")

def visualize_points(net_file, points):
    net = sumolib.net.readNet(net_file)
    
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Plot edges
    print("Plotting network edges...")
    for edge in net.getEdges():
        shape = edge.getShape()
        x_coords = [p[0] for p in shape]
        y_coords = [p[1] for p in shape]
        ax.plot(x_coords, y_coords, color='gray', linewidth=0.5, alpha=0.7)
        
    # Plot Junctions
    for node in net.getNodes():
        x, y = node.getCoord()
        ax.scatter(x, y, color='blue', s=2, alpha=0.5)

    # Plot specific points
    print("Plotting GPS points...")
    colors = ['red', 'green', 'orange', 'purple', 'cyan']
    
    for i, (lat, lon) in enumerate(points):
        x, y = net.convertLonLat2XY(lon, lat)
        
        # Mark the point
        color = colors[i % len(colors)]
        ax.scatter(x, y, color=color, s=100, label=f'P{i+1}: ({lat}, {lon})', zorder=5)
        ax.text(x + 5, y + 5, f'P{i+1}', color='black', fontsize=12, fontweight='bold', zorder=6)
        
        # Find nearest edge
        edges = net.getNeighboringEdges(x, y, 20.0)
        if edges:
            best_edge, dist = edges[0]
            print(f"Point P{i+1} ({lat}, {lon}) -> Map ({x:.2f}, {y:.2f}) -> Edge: {best_edge.getID()} (Dist: {dist:.2f}m)")
        else:
            print(f"Point P{i+1} ({lat}, {lon}) -> Map ({x:.2f}, {y:.2f}) -> No nearby edge found")

    ax.set_aspect('equal')
    ax.legend()
    ax.set_title("GPS Points on SUMO Network (Taiheqiao)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    
    output_file = "gps_visualization.png"
    plt.savefig(output_file, dpi=100)
    print(f"Visualization saved to {output_file}")
    # plt.show() # Cannot show in this environment

if __name__ == "__main__":
    # Points from user request (lat, lon)
    gps_points = [
        (39.729864, 116.488859),
        (39.728790, 116.488159),
        (39.728293, 116.488777),
        (39.730760, 116.492121),
        (39.729010, 116.490405)
    ]
    
    net_path = "taiheqiao/guoqi.net.xml"
    if not os.path.exists(net_path):
        print(f"Error: {net_path} not found.")
    else:
        visualize_points(net_path, gps_points)
