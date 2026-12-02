# AegisVision 算法算子仓库 (`aegis-operators`)

本仓库用于独立开发、测试、打包与版本管理 **AegisVision** 平台的视觉算法算子（`base_ai` / `task_ai`）与多源逻辑融合算子（`logic`）。

算法工程师无需拉取平台 Go/Vue 后端与前端代码，也无需启动数据库或 RabbitMQ，只需安装 `aegis-op` SDK 即可在本地完成全部开发、自测与打包交付。

---

## 1. 仓库结构

算子按角色分为 `base/`（基础通用模型）、`task/`（专项行为/属性模型）、`logic/`（多源融合逻辑）三层目录：

```text
aegis-operators/
├── operators/
│   ├── base/                       # [base_ai] 基础通用模型（多路共享显存）
│   │   ├── person_det/             # 人体检测 + 目标跟踪参考算子
│   │   └── vehicle_det/            # 叉车/车辆检测参考算子
│   ├── task/                       # [task_ai] 专项属性/行为模型（消费上游检测框）
│   │   ├── helmet_cls/             # 安全帽佩戴识别参考算子
│   │   └── smoking_cls/            # 抽烟行为识别参考算子
│   └── logic/                      # [logic]   纯逻辑/多源融合算子（按摄像头独立状态）
│       └── person_vehicle_dist/    # 人车安全距离逻辑融合参考算子
├── scripts/
│   ├── pack.py                     # 递归校验并打包为 .zip 或 .aegisop.tar.gz（支持 --gen-manifest）
│   └── upload.py                   # 一键上传算子包到 AegisVision 平台
├── Jenkinsfile                     # Jenkins CI/CD 流水线（变更检测 -> 校验 -> 单测 -> Mock -> 打包归档）
├── pyproject.toml                  # pytest 统一配置
├── requirements-dev.txt            # SDK 与本地开发依赖
└── .gitattributes                  # Git LFS 权重文件规则 (*.onnx / *.pt / *.engine)
```

单个算子目录统一规范：

```text
operators/<base|task|logic>/<operator_key>/
├── op.py               # 唯一真源：@operator_spec + 强类型 Params + 推理逻辑
├── operator.yaml       # 由 `aegis-op gen-manifest` 从 op.py 自动生成
├── weights/            # 放置 .onnx / .engine / .pt 权重文件（Git LFS 管理）
└── tests/
    └── test_op.py      # 算子单元测试（CI 自动执行，打包时自动排除）
```

---

## 2. 5 分钟快速上手

### 2.1 安装本地开发环境（Python >= 3.11）

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements-dev.txt
```

### 2.2 一键生成新算子脚手架

```bash
# 1) 基础检测算子 (base_ai)
aegis-op init fire_smoke_det --role base_ai --name "烟火检测" --out operators/base

# 2) 二级属性/行为算子 (task_ai)
aegis-op init vest_cls --role task_ai --name "反光衣识别" --out operators/task

# 3) 多源融合逻辑算子 (logic)
aegis-op init crowd_count --role logic --name "区域聚众统计" --out operators/logic
```

### 2.3 Code-First 算子开发与清单生成

推荐在 `op.py` 中使用 `@operator_spec` + `@dataclass` 参数类声明端口和参数，避免手写维护两份配置：

```python
@dataclass
class HelmetClsParams:
    conf_threshold: float = param(0.55, label="未戴安全帽置信度", min=0.1, max=0.95, step=0.05)

@operator_spec(
    operator_key="helmet_cls",
    version="v1.0.0",
    role="task_ai",
    name="安全帽佩戴识别",
    inputs=[ImagePort("frame"), DetectionsPort("persons", labels=["person"])],
    outputs=[DetectionsPort("detections", labels=["helmet", "no_helmet"])],
    params_model=HelmetClsParams,
)
class HelmetClassifier(BaseAIOperator):
    def infer(self, ctx, inputs, node_cfg):
        params = node_cfg.bind_params(HelmetClsParams)
        ...
```

修改完端口或参数后，一行命令同步生成 `operator.yaml`：

```bash
aegis-op gen-manifest operators/task/helmet_cls
```

### 2.4 本地校验、单测与 Mock 冒烟

```bash
# 1) 静态校验 operator.yaml 与目录结构
aegis-op validate operators/base/person_det

# 2) 运行全部或单个算子单元测试
pytest -v
pytest operators/task/helmet_cls/tests -v

# 3) 本地运行单个算子（支持 --mock 合成帧 或 --image test.jpg）
aegis-op run operators/base/person_det --mock
aegis-op run operators/task/helmet_cls --mock
aegis-op run operators/logic/person_vehicle_dist --mock
```

### 2.5 打包并交付给平台

```bash
# 一键校验并打包全部算子到 dist/（可加 --gen-manifest 自动先同步 YAML）
python scripts/pack.py --gen-manifest

# 只打包指定算子（支持直接传 operator_key 或相对路径）
python scripts/pack.py person_det helmet_cls --format zip
python scripts/pack.py task/helmet_cls --format tar.gz
```

交付方式二选一：
1. **Web 页面上传**：登录 AegisVision 管理端 →「算子库与模板」→ 点击「上传算子包」，选择 `.zip` 或 `.aegisop.tar.gz`。
2. **命令行上传**：
   ```bash
   python scripts/upload.py dist/helmet_cls_v1.0.0.zip \
     --api http://<platform-host>:8080 \
     --username admin \
     --password <your-password>
   ```

---

## 3. 算子开发核心规范（必读）

1. **坐标系统一为 `[0.0, 1.0]` 归一化坐标**：
   - 支持 `geometry_type`: `bbox` / `polygon` / `obb` / `keypoints`；若模型输出像素坐标，调用 `Detection.from_xyxy_pixels(...)` 自动归一化。
2. **无状态共享 vs 单路有状态**：
   - `BaseAIOperator`（`base/`、`task/`）在单台算力机上只加载 **1 份权重实例**，多路摄像头共享显存；**严禁在 `self` 上保存单路摄像头的业务状态**，每路摄像头的参数请通过 `node_cfg.bind_params(ParamsCls)` 读取。
   - `BaseLogicOperator`（`logic/`）按 `(camera_id, node_id)` 独立实例化，可在 `self` 中安全保存该路摄像头的短时序缓存。
3. **权重文件与 Git LFS**：
   - 超过 10MB 的 `.onnx` / `.pt` / `.engine` 模型权重已通过 `.gitattributes` 配置 Git LFS，提交权重前请先执行 `git lfs install`。
