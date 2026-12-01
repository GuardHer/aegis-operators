# AegisVision 算法算子仓库 (`aegis-operators`)

本仓库用于独立开发、测试、打包与版本管理 **AegisVision** 平台的视觉算法算子（`base_ai` / `task_ai`）与多源逻辑融合算子（`logic`）。

算法工程师无需拉取平台 Go/Vue 后端与前端代码，也无需启动数据库或 RabbitMQ，只需安装 `aegis-op` SDK 即可在本地完成全部开发、自测与打包交付。

---

## 1. 仓库结构

```text
aegis-operators/
├── operators/
│   ├── person_det/           # [base_ai] 人体检测 + 目标跟踪参考算子
│   ├── vehicle_det/          # [base_ai] 叉车/车辆检测参考算子
│   ├── helmet_cls/           # [task_ai] 安全帽佩戴识别参考算子
│   ├── smoking_cls/          # [task_ai] 抽烟行为识别参考算子
│   └── person_vehicle_dist/  # [logic]   人车安全距离逻辑融合参考算子
├── scripts/
│   ├── pack.py               # 批量校验并打包为 .zip 或 .aegisop.tar.gz
│   └── upload.py             # 一键上传算子包到 AegisVision 平台
├── requirements-dev.txt      # SDK 与本地开发依赖
└── .gitattributes            # Git LFS 权重文件规则 (*.onnx / *.pt / *.engine)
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

安装完成后即可直接使用 `aegis-op` 命令行工具：

```bash
aegis-op --help
```

### 2.2 一键生成新算子脚手架

```bash
# 1) 基础检测算子 (base_ai)
aegis-op init fire_smoke_det --role base_ai --name "烟火检测" --out operators

# 2) 二级属性/行为算子 (task_ai)
aegis-op init vest_cls --role task_ai --name "反光衣识别" --out operators

# 3) 多源融合逻辑算子 (logic)
aegis-op init crowd_count --role logic --name "区域聚众统计" --out operators
```

生成的目录结构：

```text
operators/<operator_key>/
├── operator.yaml      # 算子清单、端口声明、显存估算与前端自动渲染参数表 (params_schema)
├── op.py              # 算子实现（继承 BaseAIOperator 或 BaseLogicOperator）
├── weights/           # 放置 .onnx / .engine / .pt 权重文件（建议启用 git lfs）
└── tests/test_op.py   # 本地单测（打包时自动排除）
```

### 2.3 本地校验、运行与单测

```bash
# 1) 静态校验 operator.yaml 与目录结构
aegis-op validate operators/person_det

# 2) 本地运行单个算子（支持 --mock 合成帧 或 --image test.jpg）
aegis-op run operators/person_det --mock
aegis-op run operators/helmet_cls --mock
aegis-op run operators/person_vehicle_dist --mock

# 3) 如需传入自定义上游检测框或参数覆盖：
# aegis-op run operators/helmet_cls --image sample.jpg --upstream-json upstream.json --params-json '{"conf_threshold": 0.6}'

# 4) 运行算子自带单元测试
pytest operators/fire_smoke_det/tests -v
```

### 2.4 打包并交付给平台

支持 `.zip`（推荐）与 `.aegisop.tar.gz` 两种格式：

```bash
# 打包单个算子
aegis-op pack operators/fire_smoke_det -o dist/fire_smoke_det_v1.0.0.zip

# 或使用脚本一键校验并打包全部算子到 dist/
python scripts/pack.py
python scripts/pack.py person_det helmet_cls --format zip
```

交付方式二选一：
1. **Web 页面上传**：登录 AegisVision 管理端 →「算子库与模板」→ 点击「上传算子包」，选择 `.zip` 或 `.aegisop.tar.gz`。
2. **命令行上传**：
   ```bash
   python scripts/upload.py dist/fire_smoke_det_v1.0.0.zip \
     --api http://<platform-host>:8080 \
     --username admin \
     --password <your-password>
   ```

---

## 3. 算子开发核心规范（必读）

1. **坐标系统一为 `[0.0, 1.0]` 归一化坐标**：
   - 所有 `Detection.bbox = (x1, y1, x2, y2)` 与 `ROI.points` 均为相对画面宽高的归一化坐标，左上角 `(0, 0)`，右下角 `(1, 1)`。
   - 若模型输出为像素坐标，直接调用 `Detection.from_xyxy_pixels(x1, y1, x2, y2, frame.width, frame.height, ...)` 自动转换与裁剪。
2. **无状态共享 vs 单路有状态**：
   - `BaseAIOperator`（`base_ai` / `task_ai`）在单台算力机上只加载 **1 份权重实例**，多路摄像头共享显存；**严禁在 `self` 上保存单路摄像头的业务状态**，每路摄像头的参数请从 `infer(ctx, inputs, node_cfg)` 的 `node_cfg.get_param(...)` 读取。
   - `BaseLogicOperator`（`logic`）按 `(camera_id, node_id)` 独立实例化，可在 `self` 中安全保存该路摄像头的短时序缓存。
3. **声明 `params_schema` 即自动生成前端配置表单**：
   - 在 `operator.yaml` 中声明的参数（`number` / `integer` / `boolean` / `select` / `string`）会被平台自动渲染为中文表单控件，无需前端改代码。
4. **权重文件与 Git LFS**：
   - 超过 10MB 的 `.onnx` / `.pt` / `.engine` 模型权重已通过 `.gitattributes` 配置 Git LFS，提交权重前请先执行 `git lfs install`。
