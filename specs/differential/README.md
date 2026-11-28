# 差分夹具

Rust 工作区让差分一致性接口保持夹具驱动，从而避免参考 Python 环境成为隐式构建依赖。

仓库内置三个严格图像路径夹具，以及用于生成它们的 Python 导出器：
[`export_ijepa_strict_fixture.py`](./export_ijepa_strict_fixture.py)。

## 预期流程

1. 直接运行内置套件：

```bash
scripts/run_parity_suite.sh
```

2. 或运行单个夹具：

```bash
scripts/run_parity_suite.sh /path/to/ijepa-reference-fixture.json
```

3. 或将运行器指向不同的夹具目录：

```bash
scripts/run_parity_suite.sh /path/to/fixture-directory
```

## 内置夹具矩阵

每个已签入的夹具都捕获同样的严格图像 JEPA 阶段：

- 原始输入张量
- 掩码规格
- 目标位置
- 参考上下文表示
- 参考目标表示
- 参考预测器输出
- 参考能量值

导出器镜像了 `facebookresearch/ijepa` 在图像路径一致性工作中使用的扁平化 token 索引与被掩码 gather 语义。

| 夹具 | 覆盖范围 | 绝对容差 | 相对容差 |
| --- | --- | --- | --- |
| [`ijepa_strict_tiny_fixture.json`](./ijepa_strict_tiny_fixture.json) | 单通道图像，`2x2` 图块网格，1 个编码器层，1 个预测器层 | `1e-5` | `1e-5` |
| [`ijepa_strict_rect_fixture.json`](./ijepa_strict_rect_fixture.json) | 非方形 `3x4` 图块网格，2 个编码器层，2 个预测器层 | `2e-5` | `2e-5` |
| [`ijepa_strict_rgb_patch24_fixture.json`](./ijepa_strict_rgb_patch24_fixture.json) | RGB 输入，非对称 `2x4` 图块，预测器投影 `8 -> 12 -> 8` | `2e-5` | `2e-5` |

## 夹具维护

- `scripts/run_parity_suite.sh` 默认发现此目录中每个 `*_fixture.json` 文件。
- 使用 `python3 specs/differential/export_ijepa_strict_fixture.py` 重新生成已签入的夹具。
- 每当替换夹具时，保持 `metadata.name`、`metadata.reference_note` 与容差字段为最新。
- 仅当复现的数值差异已被理解并记录时，才增大容差；不要将增大容差视为一致性失败的通用修复手段。
