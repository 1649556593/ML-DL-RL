# Python 环境管理学习笔记

## 一、Python 开发的基本组成

### 1. Python 解释器（Interpreter）

Python 解释器负责执行 `.py` 文件中的代码。以常见的 CPython 为例，它会先解析和编译代码，再执行生成的字节码。

例如：

```python
print("Hello, world!")
```

运行时，VS Code 会通过选定的 Python 解释器执行这段代码。

### 2. 第三方库（Third-party Libraries）

第三方库是其他开发者编写的、可以重复使用的功能代码，让我们不必从头实现所有功能。

- **NumPy**：数值计算、数组、矩阵和随机数生成。
- **Pandas**：表格数据处理、Excel 和 CSV 文件读写。
- **Matplotlib**：绘制曲线图、散点图、热力图等科研图表。

安装示例：

```powershell
python -m pip install numpy pandas matplotlib
```

注意：这条命令会将库安装到当前 `python` 对应的环境中，前提是该命令指向的解释器正确。

### 3. Python 标准库

标准库随 Python 一起提供，例如：

- `math`：数学运算。
- `os`：操作系统相关功能。
- `json`：JSON 数据处理。

标准库通常不需要另外使用 pip 安装。

### 4. pip

pip 是 Python 的软件包安装与管理工具，主要用于安装、升级和卸载第三方 Python 包。

```powershell
python -m pip install numpy
python -m pip list
python -m pip show numpy
python -m pip uninstall numpy
```

**记忆：解释器负责执行代码，第三方库提供功能，pip 负责管理第三方包。**

---

## 二、什么是 Python 环境？

Python 运行环境可以理解为一套能够运行程序的软件配置，通常涉及：

- Python 解释器及其版本；
- Python 标准库；
- 第三方库及其版本；
- 相关环境配置和依赖。

例如，同一个项目可能需要 Python 3.12 和 NumPy 1.x，而另一个项目需要 Python 3.14 和 NumPy 2.x。

如果两个项目共用一套环境，升级一个库可能影响另一个项目。

因此，我们需要环境管理。

## 三、什么是虚拟环境？

### 1. 虚拟环境的作用

虚拟环境（Virtual Environment）为项目提供相对独立的 Python 环境，最重要的作用是隔离第三方库及其依赖。

例如：

```text
project_A/
├── .venv/
│   └── Lib/site-packages/
│       ├── numpy/
│       └── pandas/
└── main.py

project_B/
├── .venv/
│   └── Lib/site-packages/
│       ├── numpy/
│       └── matplotlib/
└── main.py
```

两个项目可以基于同一个基础 Python 创建各自的虚拟环境，但拥有不同的第三方库目录。

项目 A 升级 NumPy，不会自动升级项目 B 中的 NumPy。

### 2. 使用 Python 自带的 venv 创建环境

进入项目文件夹，在终端执行：

```powershell
python -m venv .venv
```

这条命令使用当前 `python` 对应的解释器创建 `.venv` 虚拟环境。

Windows 下的典型目录结构为：

```text
项目文件夹/
├── .venv/
│   ├── Scripts/
│   │   └── python.exe
│   ├── Lib/
│   │   └── site-packages/
│   └── pyvenv.cfg
└── main.py
```

其中：

- `.venv\Scripts\python.exe`：虚拟环境的解释器入口。
- `.venv\Lib\site-packages`：第三方库通常安装的位置。
- `pyvenv.cfg`：记录虚拟环境的基础 Python 信息和配置。

虚拟环境不一定完整复制一份基础 Python，通常会复用或引用基础安装中的部分文件。

### 3. 安装库到虚拟环境

可以先在 VS Code 中选择 `.venv` 解释器，然后执行：

```powershell
python -m pip install numpy pandas matplotlib
```

也可以明确指定目标解释器：

```powershell
.\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib
```

后一种方式更明确，可以避免误把库安装到其他环境。

### 4. 如何验证环境？

查看当前解释器：

```powershell
python -c "import sys; print(sys.executable)"
```

查看库列表：

```powershell
python -m pip list
```

查看 NumPy 的安装位置：

```powershell
python -m pip show numpy
```

验证库能否正常使用：

```powershell
python -c "import numpy, pandas, matplotlib; print('安装成功')"
```

---

## 四、VS Code 如何选择 Python 解释器？

在 VS Code 中：

1. 按 `Ctrl + Shift + P`。
2. 输入 `Python: Select Interpreter`。
3. 选择当前项目的 `.venv\Scripts\python.exe`。
4. 在终端运行程序。

### 核心原理

**选择解释器，决定使用哪套 Python 环境运行代码。**

例如：

```text
项目 A：
project_A\.venv\Scripts\python.exe
    ↓
project_A\.venv\Lib\site-packages
```

```text
项目 B：
project_B\.venv\Scripts\python.exe
    ↓
project_B\.venv\Lib\site-packages
```

不同虚拟环境拥有各自的默认模块搜索路径。

当代码执行：

```python
import numpy
```

Python 会根据当前环境的模块搜索路径寻找 NumPy。

因此，即使电脑上已经安装了 NumPy，如果当前使用的环境找不到它，也可能出现：

```text
ModuleNotFoundError: No module named 'numpy'
```

这通常说明当前解释器对应的环境中没有可用的 NumPy，或者模块搜索路径配置有问题。

### 一个重要纠正

不是 `.py` 文件存放在哪个项目文件夹，Python 就自动去那个文件夹寻找第三方库。

真正决定默认库搜索位置的是当前解释器及其模块搜索路径。

VS Code 通常会帮助你为工作区选择并记住相应环境，所以看起来像是环境与项目文件夹绑定在一起。

---

## 五、多个项目能否共用同一个 Python？

可以，而且很常见。

例如，电脑上有一套基础 Python 3.14.6。

```text
基础 Python 3.14.6
├── project_A/.venv
│   ├── NumPy 1.x
│   └── Pandas
└── project_B/.venv
    ├── NumPy 2.x
    └── Matplotlib
```

两个项目可以使用同一套基础 Python 创建虚拟环境，但分别管理自己的依赖。

需要区分：

- **基础 Python**：提供创建虚拟环境所依据的 Python 版本。
- **虚拟环境**：隔离项目的依赖，并提供独立的解释器入口和库搜索路径。
- **第三方库**：安装到对应环境中。

如果两个项目需要不同的 Python 版本，例如 Python 3.12 和 Python 3.14，则需要准备相应版本的基础 Python，再分别创建虚拟环境。

---

## 六、uv 是什么？

uv 是一个现代 Python 环境和包管理工具，能整合多项开发工作。

### 1. uv 的主要功能

- 管理 Python 版本；
- 创建虚拟环境；
- 安装和管理第三方库；
- 管理项目依赖；
- 生成依赖锁定文件；
- 根据项目配置准备环境并运行程序。

### 2. uv 管理的 Python 与 `.venv` 的区别

VS Code 解释器列表中可能显示：

```text
Python 3.14.8 (uv)
```

这表示该 Python 安装由 uv 管理，并不意味着它本身就是虚拟环境。

uv 可以管理 Python 安装，也可以用这些 Python 创建项目虚拟环境。

例如：

```powershell
uv python install 3.12
uv venv .venv --python 3.12
```

第一条命令安装 Python 3.12，第二条命令使用指定版本创建 `.venv`。

安装第三方库：

```powershell
uv pip install --python .venv\Scripts\python.exe numpy pandas matplotlib
```

也可以使用 uv 的项目管理工作流：

```powershell
uv init my_project
cd my_project
uv add numpy pandas matplotlib
```

`uv add` 会把依赖记录在项目配置中，并准备或更新相应的项目环境。

### 3. uv 与 venv 的区别

- `venv`：Python 自带的虚拟环境创建工具。
- `pip`：Python 包安装和管理工具。
- `uv`：第三方工具，可以整合环境创建、Python 版本管理和依赖管理等功能。
- `.venv`：实际创建出来的虚拟环境目录。

**uv 和 venv 并不是两种互斥的 Python。它们是不同的环境管理工具。**

一个原本由 `venv` 创建的环境，通常也可以使用 `uv pip` 安装第三方库，不必重新创建。

---

## 七、Python Manager 是什么？

Python Install Manager 主要用于安装和管理 Python 版本。

它与其他工具的分工大致如下：

- Python Manager：管理 Python 安装和版本。
- Python 解释器：执行代码。
- venv：创建虚拟环境。
- pip：安装和管理第三方库。
- uv：可以整合其中多项工作。

它与 uv 的功能存在一定重叠，但两者是不同的工具。

---

## 八、Anaconda 和 Conda 是什么？

Anaconda 是面向科学计算和数据分析的 Python 发行版，包含 Python、常用科学计算工具和其他组件。

Conda 是它所使用的环境与软件包管理工具之一。

### Conda 的主要能力

- 创建独立环境；
- 在环境中指定 Python 版本；
- 安装和管理 Python 软件包；
- 管理部分底层二进制依赖。

创建环境示例：

```powershell
conda create -n research python=3.12 numpy pandas matplotlib
```

激活环境：

```powershell
conda activate research
```

查看环境列表：

```powershell
conda env list
```

查看当前环境中的库：

```powershell
conda list
```

### Conda 与 venv + pip 的区别

`venv` 主要负责创建 Python 虚拟环境，pip 主要管理 Python 包。

Conda 则把环境管理、Python 版本选择以及更广泛的软件包依赖管理整合起来。

Anaconda 的 `base` 是一个 Conda 环境，不是所有项目都必须使用的公共环境。通常可以为不同项目单独创建 Conda 环境。

---

## 九、Docker 是什么？为什么它比 Python 虚拟环境隔离得更广？

Docker 是容器化技术，用于封装应用程序及其运行所需的软件和配置。

### 1. Docker 容器可以包含什么？

例如：

- 应用代码；
- Python 解释器；
- NumPy、Pandas 等第三方库；
- 用户空间的系统工具；
- 动态链接库；
- 环境配置和其他运行依赖。

Docker 镜像可以将这些内容组织在一起，方便在兼容的环境中部署和运行。

### 2. Docker 容器不是完整的独立操作系统

这是一个重要区别。

典型的 Linux 容器会共享其宿主 Linux 内核，利用 namespaces 等机制隔离进程、网络等资源，并通过 cgroups 等机制管理资源使用。

容器包含用户空间环境，但通常不包含一个独立运行的操作系统内核。

因此，可以把它理解为一个隔离的软件运行空间，而不是一台完整的虚拟计算机。

### 3. Docker 与 VMware 虚拟机的区别

- **Docker 容器**：通常共享所在 Linux 系统的内核。
- **VMware 虚拟机**：可以运行拥有独立内核的客户机操作系统，例如 Ubuntu。

在 Windows 上使用 Docker Desktop 运行 Linux 容器时，通常还会有一个 Linux 虚拟机提供 Linux 内核。

### 4. Anaconda 与 Docker 能否一起使用？

可以。

例如，可以在 Docker 镜像中安装 Python，再通过 pip 或 Conda 安装所需依赖，最后将科研程序放入镜像中运行。

两者的职责不同：

- Conda：管理 Python 环境与软件包。
- Docker：封装应用及其运行所需的大量软件环境。

Docker 可以提高部署和复现的一致性，但涉及 GPU、CUDA、驱动和宿主机内核接口时，仍需考虑宿主环境的兼容性。

---

## 十、四种环境管理方式的总结

| 工具             | 主要作用                             | 典型用途                    |
| ---------------- | ------------------------------------ | --------------------------- |
| `venv + pip`     | 创建 Python 虚拟环境，管理第三方库   | 普通 Python 项目            |
| uv               | 管理 Python 版本、虚拟环境、项目依赖 | 快速开发、依赖锁定与同步    |
| Conda / Anaconda | 管理环境、Python 版本和软件包依赖    | 科学计算、数据分析、Jupyter |
| Docker           | 封装应用及其运行所需的软件环境       | 部署、跨环境运行和复现      |

这些工具不是必须同时使用的。对于一般项目，选择一种熟悉的工作流就足够了。

## 十一、怎么做？

目前使用 VS Code 学习 Python，并准备使用 NumPy、Pandas、Matplotlib 进行科研数据处理，可以采用以下流程：

1. 为项目创建一个 `.venv`。
2. 在 VS Code 中选择该虚拟环境的解释器。
3. 使用 `python -m pip` 或 `uv pip` 安装第三方库。
4. 使用 `sys.executable` 确认当前解释器。
5. 使用 `python -m pip list` 检查已安装的库。
6. 对于需要复现的正式项目，记录依赖及其版本。
7. 只有当项目需要更复杂的软件依赖管理或部署时，再考虑 Conda 或 Docker。


- Python 解释器负责执行代码。
- 第三方库提供额外功能。
- pip 负责安装和管理 Python 包。
- venv 为项目提供独立的 Python 依赖环境。
- uv 可以整合 Python 版本、环境和依赖管理。
- Conda 可以管理环境、Python 版本和更广泛的软件包依赖。
- Docker 封装应用及其运行所需的软件环境，隔离范围比单纯的 Python 虚拟环境更广。

**环境管理的核心目标：让每个项目使用合适的 Python 版本和依赖，同时尽可能避免项目之间互相干扰，并让环境能够被重建和复现。**