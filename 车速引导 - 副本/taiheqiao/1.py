import os
import sys
import time
import traci
import subprocess
import xml.etree.ElementTree as ET

class SumoConnector:
    def __init__(self, sumo_host='127.0.0.1', sumo_port=8800, 
                 step_length=0.1, sumo_cfg_path=None):
        # 配置参数
        self.sumo_host = sumo_host
        self.sumo_port = sumo_port
        self.step_length = step_length
        self.sumo_cfg_path = sumo_cfg_path
        
        # 检查SUMO_HOME环境变量
        if 'SUMO_HOME' not in os.environ:
            sys.exit("请设置SUMO_HOME环境变量")
            
        # 如果未指定配置文件路径，则尝试使用默认路径
        if not self.sumo_cfg_path:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            self.sumo_cfg_path = os.path.join(current_dir, "1.sumocfg")
            
        # 验证配置文件是否存在
        if not os.path.exists(self.sumo_cfg_path):
            sys.exit(f"找不到SUMO配置文件: {self.sumo_cfg_path}")
            
        # 存储SUMO进程
        self.sumo_process = None
            
    def start_sumo(self, gui=True):
        """启动SUMO仿真并建立连接"""
        # 构建启动命令
        sumo_binary = "sumo-gui" if gui else "sumo"
        sumo_cmd = [
            sumo_binary,
            "-c", self.sumo_cfg_path,
            "--step-length", str(self.step_length),
            "--remote-port", str(self.sumo_port),
            "--num-clients", "1",
            "--start"
        ]
        
        # 启动SUMO进程
        try:
            print(f"正在启动SUMO: {' '.join(sumo_cmd)}")
            self.sumo_process = subprocess.Popen(sumo_cmd)
            print("等待SUMO启动...")
            time.sleep(5.0)  # 等待SUMO完全启动
            
            # 连接到SUMO
            traci.init(host=self.sumo_host, port=self.sumo_port)
            print(f"SUMO连接成功！版本: {traci.getVersion()}")
            return True
        except traci.exceptions.FatalTraCIError as e:
            print(f"无法连接到SUMO: {e}")
            self.stop_sumo()
            return False
        except Exception as e:
            print(f"启动SUMO时发生错误: {e}")
            self.stop_sumo()
            return False
            
    def stop_sumo(self):
        """停止SUMO仿真并关闭连接"""
        try:
            if traci.isConnected():
                traci.close()
                print("已关闭TRACI连接")
        except Exception as e:
            print(f"关闭TRACI连接时出错: {e}")
            
        try:
            if self.sumo_process and self.sumo_process.poll() is None:
                self.sumo_process.terminate()
                self.sumo_process.wait(timeout=5)
                print("已停止SUMO进程")
        except Exception as e:
            print(f"停止SUMO进程时出错: {e}")
            
    def run_simulation_steps(self, num_steps=100):
        """运行指定数量的仿真步骤"""
        if not traci.isConnected():
            print("未连接到SUMO，无法运行仿真步骤")
            return
            
        print(f"开始运行 {num_steps} 个仿真步骤...")
        for step in range(num_steps):
            traci.simulationStep()
            # 可以在这里添加自定义逻辑，例如获取车辆状态或控制交通灯
            if step % 10 == 0:
                print(f"仿真步骤: {step}/{num_steps}")
                
        print("仿真完成")

if __name__ == "__main__":
    # 创建SUMO连接器实例
    sumo_conn = SumoConnector(
        sumo_host='127.0.0.1',
        sumo_port=8800,
        step_length=0.1,
        sumo_cfg_path=None  # 使用默认路径
    )
    
    # 启动SUMO并连接
    if sumo_conn.start_sumo(gui=True):
        # 运行一些仿真步骤
        sumo_conn.run_simulation_steps(num_steps=50)
        
        # 停止仿真
        sumo_conn.stop_sumo()