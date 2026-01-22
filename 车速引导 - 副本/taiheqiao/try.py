import glob
import os
import sys

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla

def load_opendrive_map(xodr_file_path, town_name="OpenDriveMap"):
    """从OpenDRIVE文件加载地图到CARLA模拟器（兼容旧版CARLA）"""
    # 连接到CARLA服务器
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    
    # 读取OpenDRIVE文件内容
    with open(xodr_file_path, 'r', encoding='utf-8') as file:
        xodr_data = file.read()
    
    print(f"正在从 {xodr_file_path} 加载地图...")
    try:
        # 兼容不同版本的CARLA
        try:
            # 尝试使用新版本API (CARLA 0.9.13+)
            params = carla.OpendriveGenerationParameters(
                vertex_distance=1.0,
                max_road_length=500.0,
                wall_height=0.0,
                additional_width=0.6,
                smooth_junctions=True,
                enable_mesh_visibility=True
            )
            # 旧版CARLA会报错，跳转到except分支
        except AttributeError:
            # 旧版本API (CARLA 0.9.12及以下)
            params = carla.MapImportSettings(
                vertex_distance=1.0,
                max_road_length=500.0,
                wall_height=0.0,
                additional_width=0.6,
                smooth_junctions=True,
                enable_mesh_visibility=True
            )
        
        world = client.generate_opendrive_world(xodr_data, params)
        
        # 加载成功后检查地图是否有车道线
        if world:
            # 尝试获取地图信息（仅用于验证）
            map = world.get_map()
            print(f"地图 {town_name} 加载成功!")
            print(f"地图名称: {map.name}")
            print(f"地图生成器: {map.get_generator()}")
            
            # 可选：添加车辆测试地图是否可用
            try:
                blueprint_library = world.get_blueprint_library()
                vehicle_bp = blueprint_library.filter('vehicle.audi.a2')[0]
                spawn_points = map.get_spawn_points()
                if spawn_points:
                    vehicle = world.spawn_actor(vehicle_bp, spawn_points[0])
                    print("已生成测试车辆，请在CARLA客户端查看")
                    # 注意：这里只是测试，实际使用时需要管理车辆生命周期
            except Exception as e:
                print(f"测试车辆生成失败: {e}")
            
            return world
        else:
            print("地图加载失败，但未抛出异常")
            return None
            
    except Exception as e:
        print(f"加载地图失败: {e}")
        return None

if __name__ == "__main__":
    xodr_file = "D:/PycharmProjects/2025.07\异构平台\联合仿真客户端\联合仿真客户端\Demo2\Carla_Sumo/56/64/64/taiheqiao/taiheqiao4.4.xodr"
    load_opendrive_map(xodr_file)
