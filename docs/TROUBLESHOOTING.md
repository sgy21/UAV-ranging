# 故障排除 (Troubleshooting)

## 启动问题

### 启动报错 "DLL load failed" / "vcruntime140.dll not found"
**原因**: 缺少 VC++ 运行时, 或 Anaconda 与 nvidia 库版本冲突。

**解决**:
1. 安装 [Microsoft VC++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
2. 若使用 Anaconda, `launch_gui.py` 顶部已硬编码预加载:
   ```python
   ctypes.CDLL("vcruntime140.dll")
   ctypes.CDLL("msvcp140.dll")
   ```
   若仍报 DLL 冲突, 切换到原生 Python venv (推荐)。

### "ModuleNotFoundError: No module named 'PySide6'"
**原因**: 依赖未装全。

**解决**:
```bash
pip install -e ".[dev]"
# 或: pip install PySide6 opencv-python numpy scipy PyYAML Pillow psutil rapidocr-onnxruntime
```

### "ModuleNotFoundError: No module named 'onnxruntime'"
**原因**: RapidOCR 需要 `onnxruntime` (CPU) 或 `onnxruntime-gpu` (GPU)。

**解决**:
```bash
# CPU:
pip install onnxruntime
# GPU (Windows):
pip install onnxruntime-gpu nvidia-cudnn-cu12 nvidia-cublas-cu12
```

## OSD 提取问题

### OCR 提取姿态失败 (状态栏提示 "OCR 未识别")
**原因**:
- 视频底栏 OSD 字体过小 / 模糊
- 视频分辨率不是 1920×1080 (v2.0.0 前会因硬编码 ROI 失败)
- 摄像头 OSD 字体不被 RapidOCR 模型识别

**解决**:
1. v2.x 后 ROI 已自适应任意分辨率, 重启应用
2. 检查 `OSDExtractor._ocr_texts` 返回值 (用 `python -c "..."` 调试)
3. 在 `_extract_bottom_bar` 增加日志: `logger.info(f"OCR text: {full_text}")`

### "OCR 全部字段为 None" 状态显示
v2.x 后 OSD 失败显式返回 None, 不再静默 0.0。**这是新行为, 不是 bug**。
- 弹窗/状态栏会显示 `_ocr_success: False`
- 不影响程序继续运行, 用户可手动填姿态

## 测距精度问题

### 所有测距返回"无效" / "斜距: 无地面交点"
**原因**:
- 无人机高度 ≤ 0 (AGL 必须为正)
- 相机俯仰角 ≥ 0° (抬头看天, 无地面交点)
- 像素位置超出画面

**解决**:
1. 检查姿态面板 `高度 (m)` 是否 > 0
2. 确认 `俯仰角 (°)` < 0 (下看)
3. 重选画面内像素

### 测距精度差 (>10% 相对误差)
**可能原因**:
- 相机标定不准确 (`config/camera.yaml` 的 `fx/fy/cx/cy`)
- 外参旋转矩阵不匹配实际安装
- 姿态数据未同步或精度低

**v2.x 新增**:
- **A8 多帧一致性自检**: 重算后若 ≥3 个 GPS 关联点平均误差 >30%, 自动弹警告对话框
- 建议同时启用 GCP 标定点进行验证

## 性能问题

### 视频跟踪主线程卡顿 (CPU > 50%)
**v2.0 后**: 跟踪已线程化, 主线程 CPU 应 < 30%。

**若仍卡顿**:
1. 减少跟踪点数 (建议 ≤ 5)
2. 降低视频分辨率 (`cv2.VideoCapture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)`)
3. 禁用实时 OSD 提取 (按需手动触发)

### 暂停视频后 OSD 重复计算
v2.x 中**尚未**实现 OSD 缓存 (D4 推迟)。每帧暂停都会重新 OCR。
临时缓解: 不要在同一帧反复暂停 / 继续。

## GUI 显示问题

### 状态栏字体颜色太浅 / 看不见
**v2.x 修复**: 状态栏文字颜色 `#888` → `#333` (WCAG AA 合规)。

### 选点模式没有视觉提示
v2.x 中: 选点模式激活时按钮变红色 (`btn-danger`), 状态栏 "当前模式: 选点"。
**v2.x 未做**: ImageViewer 红色虚线边框 (B4 推迟)。

## 工程文件 (.json) 问题

### "无法加载 v1.3 工程"
v2.x 保持 v1.3 / v1.4 schema 双向兼容:
- v1.3 字段在顶层
- v1.4 字段在 `input` / `output` 子对象
- 加载时通过 `src/project/compat.py` 的 `get_project_field()` 统一处理

### "加载工程后 GPS 关联丢失"
检查工程文件:
```json
{
  "version": "1.4",
  "input": {...},
  "output": {
    "point_gps": [...]  // 必须有
  }
}
```

## 键盘快捷键

| 快捷键 | 功能 |
|--------|------|
| `Space` | 播放/暂停视频 |
| `V` | 切换选点/浏览模式 |
| `Esc` | 退出选点模式 |
| `Ctrl+Z` | 撤销最后一个测点 |
| `←/→` | 视频帧步进 ±1 |
| `Del` | 删除当前选中的点 (右键结果表) |

## 仍有 Bug?

1. 检查 [CHANGELOG.md](CHANGELOG.md) 是否已记录
2. 复现路径记录:
   - 输入文件 (图片/视频/姿态) 名
   - 相机配置 (camera.yaml 摘要)
   - 报错信息 + 完整堆栈
3. 在 GitHub Issues 提交 (附 `python -V` 和 `pip freeze` 输出)
