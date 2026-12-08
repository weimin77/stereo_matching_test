# Python 标准库无损压缩方案调研报告

## 一、背景与范围

本示例面向 Python 应用的无损压缩接口选择，比较当前运行环境中的 `gzip`、`zlib` 和 `lzma` 一次性压缩与解压接口。目标是验证数据可以往返恢复，并观察同一输入的输出长度；未设定目标平台、性能门槛、兼容格式或真实业务负载，因此不作最终产品选型。

## 二、原理与技术链路

本次验证链路为：输入字节串 → 压缩接口 → 压缩字节串 → 对应解压接口 → 与输入逐字节比较。本机 Python 模块文档说明 `gzip` 用于 gzip 文件，`zlib` 使用 zlib 库，`lzma` 接口使用 liblzma 并支持 XZ、旧版 LZMA 容器及原始流 [1]。模块文档还指出 `zlib` 的 `wbits` 影响窗口和容器格式；不能简单将模块名称视为可互换的文件格式 [1]。

![图 1　压缩接口往返验证流程；依据本次实验自行绘制](compression-flow.png)

## 三、候选方案与比较条件

验证使用 Python 3.14.9，输入为 ASCII 字节串 `b"report evidence and traceability\n"` 重复 300 次，共 9,900 字节；使用各接口默认压缩设置，并为 `gzip.compress` 显式指定 `mtime=0`。结果仅针对该合成样本，不含计时、峰值内存、其他样本或目标设备测试。

表 1　同一输入的本地测试结果

| 接口 | 压缩后字节数 | 往返结果 | 设置和边界 |
| --- | ---: | --- | --- |
| gzip | 97 | 一致 | `compresslevel=9`，`mtime=0` |
| zlib | 85 | 一致 | `level=-1`，`wbits=15` |
| lzma | 144 | 一致 | `format=1`，`preset=None` |

来源：本机直接执行下列代码；压缩结果是一次测量，不代表其他版本或其他输入。长度包含各接口默认输出的封装开销，不应据此推断任意数据上的压缩率或吞吐量。

```python
import gzip
import lzma
import zlib

data = b"report evidence and traceability\n" * 300
for name, encoded, decoder in (
    ("gzip", gzip.compress(data, mtime=0), gzip.decompress),
    ("zlib", zlib.compress(data), zlib.decompress),
    ("lzma", lzma.compress(data), lzma.decompress),
):
    print(name, len(encoded), decoder(encoded) == data)
```

## 四、工程可行性与风险

三种接口在本机均能导入并完成该样本的往返测试；这一事实不保证其他 Python 构建、运行环境或目标系统满足相同依赖。压缩结果依赖输入分布、参数与库版本，不能用单一重复文本代表生产数据。解压来自不可信来源的数据时，还应结合业务限制解压后大小与资源占用，具体防护策略待项目安全需求确定。

## 五、选型建议

优先依据外部协议和接收端支持的格式缩小候选范围；如果兼容性与约束尚未确定，目前只能保留三种接口进行验证。此例中 zlib 的输出长度最小，但该观察不构成对业务吞吐、内存或总体成本的结论。

## 六、后续验证计划

选取有代表性的生产数据及不可压缩数据，固定 Python 和底层库版本、接口参数和硬件；分别测量往返正确性、压缩后大小、压缩与解压耗时以及峰值内存，并记录多次运行的分布。协议兼容性、数据规模、安全上限及验收阈值需由项目方确认后才能做正式决策。

## 参考资料

[1] 当前解释器 Python 3.14.9 中 `gzip.__doc__`、`zlib.__doc__`、`lzma.__doc__` 和三个 `compress` 函数的签名；本机读取，2026-12-07。此处未联网核查外部资料，也未声称进行了跨平台测试。