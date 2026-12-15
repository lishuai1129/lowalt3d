# DJI_01 多视图结构化重建

这个模块从已配准的航拍照片、稠密点云和带材质的基础网格开始。先重建通鼎实验大楼，再把主楼接入校园，最后细化两翼和连廊。想找“为什么建筑近看像游戏模型”，先看 [主楼构件生成](single_building/construct.py) 和 [楼群几何生成](building_cluster/rebuild.py)。

| 执行顺序与源码 | 主要处理 | 默认结果目录 | 代表文件 |
|---|---|---|---|
| 1 · [single_building](single_building/) | 识别楼名、定位主楼、拟合立面、生成主楼构件 | `outputs/DJI_01_AutoStage1/` | `DJI_01_Auto.glb`、`DJI_01_Auto_RF.glb`、`analysis.json` |
| 2 · [campus](campus/) | 投影路面纹理、提取两翼初始参数、补地面、生成树冠和枝干、融合场景 | `outputs/DJI_01_Campus/` | `DJI_01_Campus.glb`、`DJI_01_Full.glb`、`DJI_01_RF.glb`、`scene.json` |
| 3 · [building_cluster](building_cluster/) | 细化两翼、山墙、连廊、内院和附属建筑，替换旧几何后重新合并 | `outputs/DJI_01_Campus_Structured/` | `DJI_01_Buildings.glb` 及本阶段的校园、全景、RF 三个版本 |

第三阶段的 `DJI_01_Buildings.glb` 只包含主楼、两翼和连接结构。看包含道路和植被的精细版，请选同目录的 `DJI_01_Campus.glb`。需要外围观测时选 `DJI_01_Full.glb`。这三个视觉模型有重叠。RF 版用于材质分类和几何首击检查，未标定电磁参数。

## 从照片和点云到建筑

1. **定位与立面分层**　[identify.py](single_building/identify.py) 用 RapidOCR 读取候选楼名，默认目标为“通鼎实验大楼”。[locate.py](single_building/locate.py) 结合多视图射线和稠密点云定位。[layout.py](single_building/layout.py) 与 [segments.py](single_building/segments.py) 拟合局部坐标、屋顶、墙面和分层边界。
2. **构件识别与参数估计**　[atlas.py](single_building/atlas.py) 按可见范围、拍摄角度和分辨率选择照片，生成正视立面图。[detector.py](common/detector.py) 调用本地 Grounding DINO 检测窗和空调外机。三个阶段分别由 [objects.py](single_building/objects.py)、[classify.py](campus/classify.py) 和 [locate2.py](building_cluster/locate2.py) 使用检测结果。[features.py](single_building/features.py) 和 [measure.py](building_cluster/measure.py) 把图像证据与点云深度峰、重复间距结合。
3. **几何与外观**　参数化程序显式生成格栅、窗框、窗洞、台阶、檐口等几何，按构件设置硬边法线、材质和纹理坐标。实拍纹理保留铭牌、墙面图案等细节。GLB 最终仍用三角形存储，平直轮廓和前后层次来自规则构件。遮挡处有推断，部分尺寸、颜色以及 [附属楼搜索范围](building_cluster/blocks.py) 使用 DJI_01 场景规则。
4. **校园合并与材质**　[ground.py](campus/ground.py) 估计地表并从航拍照片投影路面。[combine.py](campus/combine.py)、[land.py](campus/land.py) 和 [forest.py](campus/forest.py) 处理原网格、地面填补和植被。[integrate.py](building_cluster/integrate.py) 移除被替换的旧结构，[packing.py](common/packing.py) 合并几何和贴图。背景网格继承上游 [DMS 推理](../scripts/infer_dms.py) 与 [材质投票](../scripts/project_dms_materials.py) 的分类。新建窗、格栅等按构件赋材质。整条流程不会重新训练 PGSR 或运行 PG-SAG。
5. **检查**　[single_building/check.py](single_building/check.py)、[common/validation.py](common/validation.py) 与 [test_wings.py](building_cluster/test_wings.py) 检查 GLB、纹理和定向射线，写出 `validation.json` 和楼群的 `wing_tests.json`。Open3D 探针按模型构件布置，用于检查模型内部一致性。UE5 内的碰撞设置、尺度与实测传播误差仍需独立验证。

## 运行

在仓库根目录使用 Python 3.10 环境。本机已用 Python 3.10.21，依赖见 [requirements.txt](requirements.txt)。在新环境里先按设备安装匹配的 PyTorch 和 torchvision，再运行 `python -m pip install -r reconstruction/requirements.txt`。

```powershell
# 只列步骤和目标目录，无需模型、照片或 AI 依赖
python -m reconstruction all --plan
python -m unittest discover -s reconstruction/tests
```

[统一入口](__main__.py) 按阶段顺序逐步启动独立进程。每步日志放在对应结果目录的 `work/<步骤>.log` 和 `work/<步骤>.err`。失败即停。**实际运行会重写对应目录中的同名结果。** 建议复现实验时指定新的结果根目录。

```powershell
# 在新目录依次运行三阶段
$env:LOWALT3D_RESULTS = "$PWD/outputs/replay_DJI_01"
python -m reconstruction all
```

也可以在同一个结果根目录分阶段执行。第一阶段生成的 `work/frame.json`、`work/local.npy`、纹理与主楼 GLB 要保留。第三阶段直接读第二阶段的 `work/panels.json`、`selection.npz`、道路切片和植被缓存。只拷贝 GLB 无法接续建模。

```powershell
python -m reconstruction single_building
python -m reconstruction campus
python -m reconstruction building_cluster

# 只在前置数据已齐全时使用
python -m reconstruction building_cluster --from-step rebuild
python -m reconstruction building_cluster --only test_wings
```

`LOWALT3D_RESULTS` 同时改变三个阶段的写入与相互读取位置，原始照片和上游网格仍按 [paths.py](paths.py) 读取。PowerShell 中执行 `Remove-Item Env:LOWALT3D_RESULTS -ErrorAction SilentlyContinue` 可恢复默认位置。

## 数据和本机依赖

| 输入 | 默认位置或配置 |
|---|---|
| 原照片、去畸变照片和相机内参 | `data/DJI_01/*.JPG`、`data/DJI_01_recon_20261201/images/` 和 `sfm_native/cameras.bin` |
| 稠密点云及相机位姿 | `data/DJI_01_openmvs_20261209/fused.ply` 和 `outputs/DJI_01_openmvs_20261209/{geo_transform,cameras}.json` |
| 校园基础网格 | `outputs/DJI_01_pgsr_geoprior_20261207/sharp_v3_solid_250w/` 下的 `mesh_for_dms.ply`、`model/scene_dms_textured.glb`、`model/dms_model.json` |
| OCR 与目标检测 | RapidOCR 可复用原有的 `outputs/DJI_01_AutoStage1/work/ocrpkgs/`。Grounding DINO 默认读取本机 Hugging Face 缓存中的 `IDEA-Research/grounding-dino-base`，也可用 `GROUNDING_DINO_DIR` 指向含配置、权重和处理器文件的本地快照。检测器只加载本地文件。 |

数据文件、权重、第三方工具、生成的 GLB 和报告不随源码提交。这组代码针对 DJI_01 的相机和点云格式，换场景还需核对楼名、坐标、搜索范围和构件规则。

## 可选预览和实验

- 校园和楼群各自运行 `python -m reconstruction.campus.offline`、`python -m reconstruction.building_cluster.offline`，生成轻量查看器与含完整场景的离线页。加 `--light` 只生成轻量页。楼群再运行 `python -m reconstruction.building_cluster.build_view` 可生成 `楼群独立预览.html`。
- 预览需要 Three.js 包，`THREE_DIR` 可指向包含 `build/`、`examples/jsm/` 与 `LICENSE` 的包根目录，也可使用项目已有的本地资源或 `node_modules/three`。截图辅助脚本另需 Node.js、Playwright 和可用的 Chromium，`EDGE_PATH` 可指定浏览器。
- 单栋对比页单独运行 `python -m reconstruction.single_building.viewer`，需要之前的 `outputs/DJI_01_Tongding_20261214/`。兼容入口 `python reconstruction/single_building/run_stage1.py --compare` 会重跑单栋并生成对比页。
- `python -m reconstruction.campus.probe_compare` 生成校园基础网格与 RF 的射线对照。此命令会覆盖结果目录中 `技术实验方案/DJI_01_203条射线对照.csv`，如已填 UE 实测列请保留原表并使用独立结果目录。

## 从旧版报告找代码

旧报告中的 `outputs/DJI_01_*/xxx.py` 请按顶部表格改查对应源码目录。共用的几何、照片投影、网格打包、验证与预览函数集中在 [common/](common/)。原两套 `glyph.py`、`ribs.py` 已合并，重复的 `classify.py`、`wing.py` 保留在 [campus/](campus/)。实验脚本现位于 [campus/probe_compare.py](campus/probe_compare.py)。
