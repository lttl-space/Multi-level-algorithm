# 算法运行环境与数据存储说明 (MySQL版)

## 1. 运行环境配置
... (硬件部分同上) ...

### 1.2 软件依赖
- **Python 版本**: Python 3.9+
- **核心依赖库**:
    - `kafka-python`: 用于与消息队列交互。
    - `mysql-connector-python`: **(新增)** 用于连接 MySQL 数据库 (需安装: `pip install mysql-connector-python`)。
    - ... (其他依赖不变)
- **外部服务**:
    - **Apache Kafka**: 消息队列服务。
    - **MySQL Server**: **(新增)** 关系型数据库服务 (版本 5.7+ 或 8.0+)。需要创建对应用户并授权。

## 2. 数据存储方案 (MySQL)

### 2.1 数据库集成
系统通过 `DatabaseRecorderMySQL` 模块将数据持久化到 MySQL 服务器。

- **配置参数**:
    - Host: `127.0.0.1` (或远程服务器IP)
    - Port: `3306`
    - User/Password: 需在代码 `run_kafka_global_control.py` 中配置或通过环境变量传入。
    - Database Name: `custom_bus_algo` (默认)
- **数据表结构 (`kafka_logs`)**:

| 字段名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `id` | INT AUTO_INCREMENT | 主键 |
| `timestamp` | DOUBLE | Unix 时间戳 |
| `topic` | VARCHAR(255) | 主题 |
| `data` | LONGTEXT | JSON 数据 (MySQL 可用 JSON 类型但此处为了兼容性使用文本) |
| `local_time` | VARCHAR(64) | 本地时间 |

### 2.2 修改程序代码
若要启用 MySQL，需修改 `run_kafka_global_control.py` 的初始化部分：

```python
# 引入新模块
from hierarchical_controller.database_mysql_example import DatabaseRecorderMySQL

# ... 在 main 函数中 ...
# 替换原本的 SQLite 初始化代码
recorder = DatabaseRecorderMySQL(
    host="localhost",
    user="root",
    password="your_password",
    database="custom_bus_algo"
)
```
