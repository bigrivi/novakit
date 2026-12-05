# 安装

`novakit` 需要 **Python 3.12 或更高版本**（`pyproject.toml` 中的
`requires-python = ">=3.12"`，已在 3.12 和 3.13 上测试）。

## 从 PyPI 安装

```bash
pip install novakit
```

## 使用 uv 安装

```bash
uv add novakit
```

## 可选扩展

在 `pyproject.toml` 的 `[project.optional-dependencies]` 下定义：

| 扩展       | 安装内容                | 启用的功能 |
| -------- | -------------------- | --------------- |
| `images` | `Pillow`             | `novakit.llm` 中的图片处理辅助函数 |
| `mcp`    | （无——`[]`） | `novakit.mcp` 命名空间：客户端、stdio/HTTP 传输、工具名分配。JSON-RPC 实现自带，安装该扩展只是启用命名空间 |

```bash
pip install "novakit[images]"
pip install "novakit[mcp]"
pip install "novakit[images,mcp]"
```

`novakit` 依赖 `tiktoken` 做 OpenAI token 估算。首次使用 `tiktoken`
会下载 BPE 编码文件（之后缓存复用）；无网络时回退为按字符估算。

当前 `pyproject.toml` 中没有 `docs` 扩展；文档工具链（MkDocs、`mkdocstrings`）
属于文档基础设施，由基础设施通道处理，不是运行时依赖。

## 本地开发

```bash
git clone git@github.com:bigrivi/novakit.git
cd novakit
uv sync --extra dev
```

`dev` 扩展提供 `mypy`、`pytest`、`pytest-asyncio`、`pytest-cov` 和
`ruff`。完整预检流程为：

```bash
uv run pytest -q --cov=novakit --cov-report=term-missing
uv run ruff check novakit tests
uv run ruff format novakit tests
uv run mypy
```

测试套件要求 `novakit` 行覆盖率至少 99%，且离线运行；
提供商传输、文件系统访问和外部服务均由测试替身代替。

## 下一步

继续阅读可运行的[快速上手](quickstart.md)。
