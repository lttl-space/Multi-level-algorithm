
import os
import sys

if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
    import sumolib
else:
    print("SUMO_HOME not set")
    sys.exit(1)

net = sumolib.net.readNet('taiheqiao/guoqi.net.xml')
for node in net.getNodes():
    if node.getType() == "traffic_light":
        print(f"Junction: {node.getID()}, Type: {node.getType()}")
